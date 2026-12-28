"""Background Qwen3-TTS Track 3A (Zero-Shot 10-speaker eval) + Track 3B (AstroNews space boost slice)."""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from budget_guard import BudgetGuard  # noqa: E402
from eval_tts_quality import compute_wer_cer, evaluate_directory, load_transcriber  # noqa: E402
from normalize_for_tts import prepare_for_tts  # noqa: E402

DEFAULT_DICT = ROOT / "astro_lexicon" / "astronomy_tr_expanded.json"
DEFAULT_EVAL = ROOT / "astro_lexicon" / "eval_sentences_tr.json"
DEFAULT_ASTRO_TRAIN = ROOT / "astro_lexicon" / "astronews_train_sentences_tr.json"


def _safe_name(spk_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in spk_id)


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_qwen_model(model_id: str):
    from qwen_tts import Qwen3TTSModel

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    try:
        return Qwen3TTSModel.from_pretrained(model_id, device_map=device, dtype=dtype, attn_implementation="sdpa")
    except TypeError:
        return Qwen3TTSModel.from_pretrained(model_id, device_map=device, dtype=dtype)


def _card_kwargs(fn: Any, include_xvec: bool = True, include_non_stream: bool = True) -> dict[str, Any]:
    """Qwen model karti bayraklarini kurulu API imzasi destekliyorsa ekler."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    kw: dict[str, Any] = {}
    if include_xvec and "x_vector_only_mode" in params:
        kw["x_vector_only_mode"] = True
    if include_non_stream and "non_streaming_mode" in params:
        kw["non_streaming_mode"] = True
    return kw


def _build_voice_prompt(model: Any, ref_wav: Path, ref_txt: str) -> Any | None:
    if hasattr(model, "create_voice_clone_prompt"):
        try:
            ckw = _card_kwargs(model.create_voice_clone_prompt, include_xvec=True, include_non_stream=False)
            return model.create_voice_clone_prompt(ref_audio=str(ref_wav), ref_text=ref_txt, **ckw)
        except Exception as exc:
            print(f"WARN create_voice_clone_prompt fallback ({ref_wav.name}): {type(exc).__name__}: {exc}")
    return None


def _to_mono_f32(wav: Any) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=0 if arr.shape[0] < arr.shape[1] else 1)
    return arr


def _synth_one(model: Any, spoken: str, ref_wav: Path, ref_txt: str, prompt: Any | None) -> tuple[np.ndarray, int]:
    wavs = None
    sr = None
    g_fn = model.generate_voice_clone
    ns_kw = _card_kwargs(g_fn, include_xvec=False, include_non_stream=True)
    full_kw = _card_kwargs(g_fn, include_xvec=True, include_non_stream=True)
    if prompt is not None:
        try:
            wavs, sr = g_fn(text=spoken, language="Auto", voice_clone_prompt=prompt, **ns_kw)
        except Exception:
            wavs = None
    if wavs is None:
        wavs, sr = g_fn(text=spoken, language="Auto", ref_audio=str(ref_wav), ref_text=ref_txt, **full_kw)
    return _to_mono_f32(wavs[0]), int(sr)


def _synth_batch(
    model: Any,
    texts: list[str],
    ref_wav: Path,
    ref_txt: str,
    prompt: Any | None,
    batch_size: int = 8,
) -> tuple[list[np.ndarray], int, int]:
    """Synthesize a list of texts using batched generate_voice_clone with OOM halve & serial fallback."""
    if not texts:
        return [], 24000, 1
    bs = max(1, min(batch_size, len(texts)))
    if bs == 1:
        out_arrs = []
        sr_out = 24000
        for t in texts:
            a, sr_out = _synth_one(model, t, ref_wav, ref_txt, prompt)
            out_arrs.append(a)
        return out_arrs, sr_out, 1

    out_arrs: list[np.ndarray] = []
    sr_out = 24000
    used_bs = 1
    idx = 0
    while idx < len(texts):
        cur_bs = min(bs, len(texts) - idx)
        chunk = texts[idx : idx + cur_bs]
        if cur_bs <= 1:
            a, sr_out = _synth_one(model, chunk[0], ref_wav, ref_txt, prompt)
            out_arrs.append(a)
            idx += 1
            continue

        langs = ["Auto"] * len(chunk)
        g_fn = model.generate_voice_clone
        ns_kw = _card_kwargs(g_fn, include_xvec=False, include_non_stream=True)
        full_kw = _card_kwargs(g_fn, include_xvec=True, include_non_stream=True)
        attempts: list[dict[str, Any]] = []
        if prompt is not None:
            p_list = (prompt * len(chunk)) if (isinstance(prompt, list) and len(prompt) == 1) else ([prompt] * len(chunk))
            attempts.append({"text": chunk, "language": langs, "voice_clone_prompt": p_list, **ns_kw})
            attempts.append({"text": chunk, "language": langs, "voice_clone_prompt": prompt, **ns_kw})
        attempts.append({"text": chunk, "language": langs, "ref_audio": [str(ref_wav)] * len(chunk), "ref_text": [ref_txt] * len(chunk), **full_kw})

        batch_wavs = None
        batch_sr = None
        oom_hit = False
        last_err: Exception | None = None
        for kw in attempts:
            try:
                batch_wavs, batch_sr = model.generate_voice_clone(**kw)
                if batch_wavs is not None and len(batch_wavs) == len(chunk):
                    break
                batch_wavs = None
            except Exception as exc:
                last_err = exc
                if "out of memory" in str(exc).lower() or isinstance(exc, torch.cuda.OutOfMemoryError):
                    oom_hit = True
                    _clear_cuda()
                    break

        if oom_hit and bs > 1:
            bs = max(1, cur_bs // 2)
            print(f"  WARN CUDA OOM in batch -> reducing batch_size to {bs}")
            continue

        if batch_wavs is not None:
            sr_out = int(batch_sr)
            used_bs = max(used_bs, cur_bs)
            for w in batch_wavs:
                out_arrs.append(_to_mono_f32(w))
            idx += len(chunk)
        else:
            # Batch API unsupported on this model/call -> fallback to single-item synthesis
            if last_err is not None and idx == 0:
                print(f"  WARN batch voice_clone fallback to serial ({type(last_err).__name__}: {str(last_err)[:120]})")
            bs = 1
            a, sr_out = _synth_one(model, chunk[0], ref_wav, ref_txt, prompt)
            out_arrs.append(a)
            idx += 1

    return out_arrs, sr_out, used_bs


def _ordered_refs(refs_dir: Path, curation_dir: Path) -> list[tuple[str, Path, str]]:
    refs = sorted(refs_dir.glob("*.wav"))
    assert len(refs) == 10, f"Expected 10 ref clips in {refs_dir}, found {len(refs)}"
    by_stem = {r.stem: r for r in refs}

    sel_path = curation_dir / "selected_speakers.json"
    ordered_stems: list[str] = []
    if sel_path.exists():
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        for key in ("pilot_female", "pilot_male"):
            s = _safe_name(sel.get(key, ""))
            if s in by_stem and s not in ordered_stems:
                ordered_stems.append(s)
        for s_raw in sel.get("female", []) + sel.get("male", []):
            s = _safe_name(s_raw)
            if s in by_stem and s not in ordered_stems:
                ordered_stems.append(s)
    for r in refs:
        if r.stem not in ordered_stems:
            ordered_stems.append(r.stem)

    out = []
    for spk in ordered_stems:
        rw = by_stem[spk]
        rt = (refs_dir / f"{spk}.txt").read_text(encoding="utf-8").strip()
        assert rt, f"Empty ref txt for {spk}"
        out.append((spk, rw, rt))
    return out


def _clean_boost_audio(arr: np.ndarray, orig_sr: int, target_sr: int = 22050) -> np.ndarray | None:
    if orig_sr != target_sr:
        arr = librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr)
    trimmed, _ = librosa.effects.trim(arr, top_db=32)
    if len(trimmed) < int(1.0 * target_sr):
        return None
    pad = int(0.08 * target_sr)
    padded = np.pad(trimmed, (pad, pad), mode="constant")
    peak = float(np.max(np.abs(padded)))
    if peak <= 0.02:
        return None
    dur = len(padded) / float(target_sr)
    if not (1.5 <= dur <= 16.0):
        return None
    return (padded / peak * 0.891).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen3-TTS 4A zero-shot benchmark + 4B AstroNews boost")
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--work-root", type=Path, default=Path("/content/work"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--boost-per-speaker", type=int, default=60)
    parser.add_argument("--cer-threshold", type=float, default=0.03)
    parser.add_argument("--run-cu-cap", type=float, default=8.0)
    parser.add_argument("--skip-4a-if-exists", action="store_true")
    parser.add_argument("--clean-boost-dir", action="store_true")
    args = parser.parse_args()

    if not DEFAULT_ASTRO_TRAIN.exists():
        raise FileNotFoundError(
            f"Asama 4B egitim cumleleri bulunamadi: {DEFAULT_ASTRO_TRAIN}. Eval setine fallback yapilmaz."
        )

    storage_root = args.storage_root or (
        Path("/content/drive/MyDrive/astrovoice-train")
        if Path("/content/drive/MyDrive").exists()
        else Path("/content/astrovoice_storage")
    )
    storage_root.mkdir(parents=True, exist_ok=True)
    exports_dir = storage_root / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    guard = BudgetGuard(
        ledger_path=storage_root / "cu_ledger.json",
        run_name="qwen3_4ab_boost",
        run_cu_cap=args.run_cu_cap,
        monthly_hard_cap=160.0,
    )
    guard.start()

    qwen_data = args.work_root / "qwen_data"
    speakers = _ordered_refs(qwen_data / "refs", storage_root / "curation")
    eval_items = json.loads(DEFAULT_EVAL.read_text(encoding="utf-8"))
    print(f"Loaded {len(speakers)} speakers (pilot first: {[s[0] for s in speakers[:2]]}), {len(eval_items)} eval items.")

    # =========================================================================
    # Stage 4A: Zero-Shot Benchmark
    # =========================================================================
    zs_dir = exports_dir / "qwen3_zeroshot"
    zs_dir.mkdir(parents=True, exist_ok=True)
    zs_summaries: dict[str, Any] = {}

    # 4A.1: erkamk/qwen3-0.6b-tr (pilot 2 x 60 + other 8 x 10 = 200 clips)
    m06_id = "erkamk/qwen3-0.6b-tr"
    m06_tag = "qwen3-0.6b-tr"
    wav_out_06 = zs_dir / m06_tag / "wavs"
    meta_path_06 = wav_out_06 / "synth_meta.json"
    existing_06_cnt = len(list(wav_out_06.rglob("*.wav"))) if wav_out_06.exists() else 0
    skip_4a_06 = args.skip_4a_if_exists and meta_path_06.exists() and existing_06_cnt >= 180

    model = _load_qwen_model(m06_id)
    prompts_06 = {spk: _build_voice_prompt(model, rw, rt) for spk, rw, rt in speakers}
    max_eff_bs_06 = args.batch_size if skip_4a_06 else 1
    if skip_4a_06:
        print(f"\n=== [Stage 4A] Skipping 0.6b-tr synthesis ({existing_06_cnt} WAVs already exist) ===")
    else:
        print(f"\n=== [Stage 4A] erkamk/qwen3-0.6b-tr Zero-Shot Synthesis (batch_size={args.batch_size}) ===")
        prev_meta_06 = json.loads(meta_path_06.read_text(encoding="utf-8")) if meta_path_06.exists() else {}
        meta_06: dict[str, Any] = {}
        done_4a = 0
        t_4a_start = time.perf_counter()
        for idx_s, (spk, rw, rt) in enumerate(speakers):
            if guard.should_stop():
                break
            sdir = wav_out_06 / spk
            sdir.mkdir(parents=True, exist_ok=True)
            subset = eval_items if idx_s < 2 else eval_items[::6]
            prompt = prompts_06.get(spk)
            todo_items, todo_texts = [], []
            resumed = 0
            for item in subset:
                spoken = prepare_for_tts(item["raw_text"], dict_path=DEFAULT_DICT, apply_suggest=True)
                out_w = sdir / f"{item['id']}.wav"
                mkey = f"{spk}/{item['id']}.wav"
                if out_w.exists() and out_w.stat().st_size > 1000:
                    meta_06[mkey] = prev_meta_06.get(mkey) or {"spoken_text": spoken, "rtf": None}
                    resumed += 1
                else:
                    todo_items.append((item, spoken, out_w, mkey))
                    todo_texts.append(spoken)

            eff_bs = 1
            for off in range(0, len(todo_texts), args.batch_size):
                if guard.should_stop():
                    break
                c_items = todo_items[off : off + args.batch_size]
                c_texts = todo_texts[off : off + args.batch_size]
                t0 = time.perf_counter()
                arrs, sr, cur_eff = _synth_batch(model, c_texts, rw, rt, prompt, batch_size=args.batch_size)
                batch_infer = time.perf_counter() - t0
                eff_bs = max(eff_bs, cur_eff)
                max_eff_bs_06 = max(max_eff_bs_06, cur_eff)
                tot_aud = sum(len(a) / float(sr) for a in arrs)
                batch_rtf = round(batch_infer / max(0.01, tot_aud), 3)
                for (item, spoken, out_w, mkey), arr in zip(c_items, arrs):
                    sf.write(str(out_w), arr, sr)
                    meta_06[mkey] = {"spoken_text": spoken, "rtf": batch_rtf}
            done_4a += len(subset)
            rate = done_4a / max(0.01, (time.perf_counter() - t_4a_start) / 60.0)
            print(f"  [4A qwen3-0.6b-tr] {spk}: {len(subset)} clips (resumed={resumed}, new={len(todo_texts)}, eff_bs={eff_bs}, {rate:.1f} clips/min)")
        meta_path_06.write_text(json.dumps(meta_06, ensure_ascii=False, indent=2), encoding="utf-8")

    # Stage 4B using already-loaded qwen3-0.6b-tr
    boost_limit = args.boost_per_speaker if max_eff_bs_06 >= 2 else min(args.boost_per_speaker, 25)
    astro_items = json.loads(DEFAULT_ASTRO_TRAIN.read_text(encoding="utf-8"))[:boost_limit]
    boost_dir = storage_root / "astronomy_boost_slice"
    if args.clean_boost_dir and boost_dir.exists():
        shutil.rmtree(boost_dir, ignore_errors=True)
        print("Cleaned old astronomy_boost_slice directory.")
    boost_wavs = boost_dir / "wavs"
    boost_wavs.mkdir(parents=True, exist_ok=True)
    boost_candidates: list[dict[str, str]] = []
    if not guard.should_stop():
        print(f"\n=== [Stage 4B] Synthesizing {len(speakers)} x {len(astro_items)} AstroNews Boost Clips (max_eff_bs={max_eff_bs_06}, boost_limit={boost_limit}) ===")
        t_4b_start = time.perf_counter()
        total_made_4b = 0
        for spk, rw, rt in speakers:
            if guard.should_stop():
                break
            sdir = boost_wavs / spk
            sdir.mkdir(parents=True, exist_ok=True)
            prompt = prompts_06.get(spk)
            made = 0
            todo_4b, texts_4b = [], []
            for i, item in enumerate(astro_items):
                raw = item["raw_text"].strip()
                spoken = (item.get("spoken_text") or prepare_for_tts(raw, dict_path=DEFAULT_DICT, apply_suggest=True)).strip()
                rel = f"{spk}/boost_{i:04d}.wav"
                out_p = boost_wavs / rel
                if out_p.exists() and out_p.stat().st_size > 1000:
                    boost_candidates.append({"rel": rel, "spk": spk, "raw": raw, "spoken": spoken, "path": str(out_p)})
                    made += 1
                else:
                    todo_4b.append((i, raw, spoken, rel, out_p))
                    texts_4b.append(spoken)

            eff_4b = 1
            for off in range(0, len(texts_4b), args.batch_size):
                if guard.should_stop():
                    break
                c_meta = todo_4b[off : off + args.batch_size]
                c_texts = texts_4b[off : off + args.batch_size]
                arrs, sr, cur_eff = _synth_batch(model, c_texts, rw, rt, prompt, batch_size=args.batch_size)
                eff_4b = max(eff_4b, cur_eff)
                for (i, raw, spoken, rel, out_p), arr in zip(c_meta, arrs):
                    cleaned = _clean_boost_audio(arr, sr, 22050)
                    if cleaned is None:
                        continue
                    sf.write(str(out_p), cleaned, 22050)
                    boost_candidates.append({"rel": rel, "spk": spk, "raw": raw, "spoken": spoken, "path": str(out_p)})
                    made += 1
            total_made_4b += made
            rate_4b = total_made_4b / max(0.01, (time.perf_counter() - t_4b_start) / 60.0)
            ck_spk = guard.checkpoint(f"4B_synth_{spk}")
            print(f"  [4B synth] {spk}: {made}/{len(astro_items)} valid wavs (eff_bs={eff_4b}, {rate_4b:.1f} clips/min) | CU={ck_spk['run_cu_used']:.2f}")

    del model, prompts_06
    _clear_cuda()

    # 4A.2: Optional erkamk/qwen3-tts-tiny-tr (pilot 2 x 20 = 40 clips)
    tiny_tag = "qwen3-tts-tiny-tr"
    wav_out_tiny = zs_dir / tiny_tag / "wavs"
    tiny_ok = False
    if not guard.should_stop():
        print("\n=== [Stage 4A] erkamk/qwen3-tts-tiny-tr Zero-Shot Synthesis ===")
        try:
            tiny_model = _load_qwen_model("erkamk/qwen3-tts-tiny-tr")
            meta_tiny: dict[str, Any] = {}
            for spk, rw, rt in speakers[:2]:
                prompt_t = _build_voice_prompt(tiny_model, rw, rt)
                sdir = wav_out_tiny / spk
                sdir.mkdir(parents=True, exist_ok=True)
                subset = eval_items[::3]
                t_items, t_texts = [], []
                for item in subset:
                    spoken = prepare_for_tts(item["raw_text"], dict_path=DEFAULT_DICT, apply_suggest=True)
                    out_w = sdir / f"{item['id']}.wav"
                    mkey = f"{spk}/{item['id']}.wav"
                    if out_w.exists() and out_w.stat().st_size > 1000:
                        meta_tiny[mkey] = {"spoken_text": spoken, "rtf": None}
                    else:
                        t_items.append((item, spoken, out_w, mkey))
                        t_texts.append(spoken)
                eff_t = 1
                for off in range(0, len(t_texts), args.batch_size):
                    c_items = t_items[off : off + args.batch_size]
                    c_texts = t_texts[off : off + args.batch_size]
                    t0 = time.perf_counter()
                    arrs, sr, cur_eff = _synth_batch(tiny_model, c_texts, rw, rt, prompt_t, batch_size=args.batch_size)
                    batch_infer = time.perf_counter() - t0
                    eff_t = max(eff_t, cur_eff)
                    batch_rtf = round(batch_infer / max(0.01, sum(len(a) / float(sr) for a in arrs)), 3)
                    for (item, spoken, out_w, mkey), arr in zip(c_items, arrs):
                        sf.write(str(out_w), arr, sr)
                        meta_tiny[mkey] = {"spoken_text": spoken, "rtf": batch_rtf}
                print(f"  [4A tiny-tr] {spk}: {len(subset)} clips (eff_bs={eff_t})")
            (wav_out_tiny / "synth_meta.json").write_text(json.dumps(meta_tiny, ensure_ascii=False, indent=2), encoding="utf-8")
            tiny_ok = True
            del tiny_model
            _clear_cuda()
        except Exception as exc:
            zs_summaries[tiny_tag] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"WARN tiny-tr skipped due to error: {type(exc).__name__}: {exc}")
            _clear_cuda()

    # Evaluate 4A with Whisper large-v3-turbo
    print("\n=== [Stage 4A Eval] Running faster-whisper large-v3-turbo ===")
    zs_summaries[m06_tag] = evaluate_directory(wav_out_06, DEFAULT_EVAL, zs_dir / f"{m06_tag}_review.html", whisper_model="large-v3-turbo", skip_utmos=True)
    _clear_cuda()
    if tiny_ok:
        zs_summaries[tiny_tag] = evaluate_directory(wav_out_tiny, DEFAULT_EVAL, zs_dir / f"{tiny_tag}_review.html", whisper_model="large-v3-turbo", skip_utmos=True)
        _clear_cuda()
    guard.checkpoint("4A_complete")
    print("4A Summaries:", json.dumps(zs_summaries, ensure_ascii=False))

    # Filter 4B candidates with Whisper large-v3-turbo dual-reference CER
    print(f"\n=== [Stage 4B Filter] Filtering {len(boost_candidates)} clips with CER <= {args.cer_threshold} ===")
    transcribe = load_transcriber("large-v3-turbo", device="cuda")
    assert transcribe is not None, "faster-whisper large-v3-turbo transcriber unavailable!"

    kept_rows: list[str] = []
    boost_manifest: list[dict[str, Any]] = []
    kept_by_spk: Counter[str] = Counter()
    kept_cers: list[float] = []
    dropped = 0
    for idx_c, cand in enumerate(boost_candidates, 1):
        out_p = Path(cand["path"])
        if not out_p.exists():
            continue
        hyp = transcribe(out_p)
        _, cer_s = compute_wer_cer(cand["spoken"], hyp)
        _, cer_r = compute_wer_cer(cand["raw"], hyp)
        best_cer = min(cer_s, cer_r)
        if best_cer <= args.cer_threshold:
            safe_txt = cand["spoken"].replace("|", " ").replace("\n", " ").strip()
            kept_rows.append(f"{cand['rel']}|{cand['spk']}|{safe_txt}")
            kept_by_spk[cand["spk"]] += 1
            kept_cers.append(best_cer)
            boost_manifest.append({
                "rel": cand["rel"],
                "speaker": cand["spk"],
                "raw_text": cand["raw"],
                "spoken_text": safe_txt,
                "asr_transcript": hyp,
                "cer_spoken": cer_s,
                "cer_raw": cer_r,
                "cer_best": best_cer,
                "cer_threshold": args.cer_threshold,
                "synthetic": True,
                "teacher_model": m06_id,
            })
        else:
            dropped += 1
            out_p.unlink(missing_ok=True)
        if idx_c % 100 == 0:
            print(f"  [4B filter] {idx_c}/{len(boost_candidates)} checked (kept={len(kept_rows)}, dropped={dropped})")

    (boost_dir / "metadata.csv").write_text("\n".join(kept_rows) + ("\n" if kept_rows else ""), encoding="utf-8")
    (boost_dir / "boost_manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in boost_manifest),
        encoding="utf-8",
    )
    del transcribe
    _clear_cuda()
    ck_final = guard.checkpoint("4B_complete")

    report = {
        "zeroshot": zs_summaries,
        "boost": {
            "cer_threshold": args.cer_threshold,
            "synthesized": len(boost_candidates),
            "kept": len(kept_rows),
            "dropped": dropped,
            "accept_rate_pct": round((len(kept_rows) / max(1, len(boost_candidates))) * 100.0, 2),
            "avg_kept_cer_pct": round((sum(kept_cers) / max(1, len(kept_cers))) * 100.0, 3) if kept_cers else None,
            "kept_by_speaker": dict(kept_by_spk),
            "boost_dir": str(boost_dir),
        },
        "cu_checkpoint": ck_final,
    }
    (exports_dir / "qwen_4ab_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("QWEN_4AB_DONE")


if __name__ == "__main__":
    main()
