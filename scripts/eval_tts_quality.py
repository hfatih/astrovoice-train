"""TTS ciktilarini RTF, Whisper Turkce WER/CER, opsiyonel UTMOS22 ve HTML inceleme sayfasiyla degerlendirir."""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any


def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def clean_for_metrics(text: str) -> str:
    t = tr_lower(text)
    t = re.sub(r"[^\w\sçğıöşü]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, ca in enumerate(seq_a):
        curr = [i + 1]
        for j, cb in enumerate(seq_b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def compute_wer_cer_details(ref_text: str, hyp_text: str) -> tuple[float, float, int, int, int, int]:
    ref_c = clean_for_metrics(ref_text)
    hyp_c = clean_for_metrics(hyp_text)
    ref_words = ref_c.split()
    hyp_words = hyp_c.split()
    w_dist = _levenshtein(ref_words, hyp_words)
    c_dist = _levenshtein(ref_c, hyp_c)
    w_len = max(1, len(ref_words))
    c_len = max(1, len(ref_c))
    return round(w_dist / w_len, 4), round(c_dist / c_len, 4), w_dist, w_len, c_dist, c_len


def compute_wer_cer(ref_text: str, hyp_text: str) -> tuple[float, float]:
    wer, cer, *_ = compute_wer_cer_details(ref_text, hyp_text)
    return wer, cer


def _inspect_audio_wav(wav_path: Path) -> tuple[float, float, bool]:
    """WAV dosyasinin gercek suresini, peak genligini ve temel ses sagligini kontrol eder."""
    try:
        import numpy as np
        import soundfile as sf

        arr, sr = sf.read(str(wav_path), dtype="float32")
        arr = np.asarray(arr, dtype=np.float32)
        dur = len(arr) / float(max(1, sr))
        peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
        return round(dur, 3), round(peak, 5), (dur >= 0.3 and peak >= 0.005)
    except Exception:
        try:
            import struct
            import wave

            with wave.open(str(wav_path), "rb") as wf:
                frames = wf.getnframes()
                sr = max(1, wf.getframerate())
                sampwidth = wf.getsampwidth()
                raw = wf.readframes(frames)
            dur = frames / float(sr)
            if sampwidth == 2 and len(raw) >= 2:
                vals = struct.unpack(f"<{len(raw) // 2}h", raw[: (len(raw) // 2) * 2])
                peak = max(abs(v) for v in vals) / 32768.0 if vals else 0.0
            else:
                peak = 0.0
            return round(dur, 3), round(peak, 5), (dur >= 0.3 and peak >= 0.005)
        except Exception:
            return 0.0, 0.0, False


def _load_audio_16k_mono(wav_path: Path):
    """Load WAV as 16 kHz mono float32 ndarray (avoids faster-whisper PyAV metadata_errors incompatibility)."""
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        return str(wav_path)

    y, sr = sf.read(str(wav_path), dtype="float32")
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=0 if y.shape[0] < y.shape[1] else 1)
    if int(sr) != 16000 and len(y) > 0:
        try:
            import librosa

            y = librosa.resample(y, orig_sr=int(sr), target_sr=16000)
        except ImportError:
            n_out = max(1, int(round(len(y) * 16000.0 / float(sr))))
            y = np.interp(np.linspace(0.0, len(y) - 1, n_out, dtype=np.float64), np.arange(len(y), dtype=np.float64), y)
    return np.ascontiguousarray(y, dtype=np.float32)


def _resolve_hf_whisper_id(model_name: str) -> str:
    return model_name if "/" in model_name else f"openai/whisper-{model_name}"


def load_transcriber(model_name: str = "large-v3-turbo", device: str = "auto"):
    want_cuda = (device == "cuda") or (device == "auto" and _has_cuda())

    # Path 1: faster-whisper on requested device (with CUDA smoke check for cu12/cu13 compatibility)
    try:
        import numpy as np
        from faster_whisper import WhisperModel

        dev = "cuda" if want_cuda else "cpu"
        compute = "float16" if want_cuda else "int8"
        wm = WhisperModel(model_name, device=dev, compute_type=compute)
        if want_cuda:
            list(wm.transcribe(np.zeros(3200, dtype=np.float32), language="tr")[0])

        def _tx(wav_path: Path) -> str:
            audio = _load_audio_16k_mono(wav_path)
            segments, _ = wm.transcribe(audio, language="tr", beam_size=3)
            return " ".join(seg.text.strip() for seg in segments).strip()

        return _tx
    except Exception as exc:
        if want_cuda:
            print(f"WARN faster-whisper CUDA unavailable ({exc}); falling back to PyTorch transformers Whisper.")
        try:
            del wm  # type: ignore[name-defined]
        except Exception:
            pass

    # Path 2: PyTorch CUDA-native Hugging Face Whisper (CUDA 13 compatible, bfloat16 on A100/G4/L4)
    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        hf_id = _resolve_hf_whisper_id(model_name)
        dev = "cuda:0" if (want_cuda and torch.cuda.is_available()) else "cpu"
        dtype = (
            torch.bfloat16
            if (dev.startswith("cuda") and torch.cuda.is_bf16_supported())
            else (torch.float16 if dev.startswith("cuda") else torch.float32)
        )
        proc = AutoProcessor.from_pretrained(hf_id)
        try:
            hf_model = AutoModelForSpeechSeq2Seq.from_pretrained(hf_id, dtype=dtype, low_cpu_mem_usage=True).to(dev).eval()
        except TypeError:
            hf_model = AutoModelForSpeechSeq2Seq.from_pretrained(hf_id, torch_dtype=dtype, low_cpu_mem_usage=True).to(dev).eval()

        def _tx_hf(wav_path: Path) -> str:
            audio = _load_audio_16k_mono(wav_path)
            if isinstance(audio, str):
                raise RuntimeError("soundfile/numpy gerekli")
            inputs = proc(audio, sampling_rate=16000, return_tensors="pt")
            feats = inputs.input_features.to(device=dev, dtype=dtype)
            with torch.no_grad():
                ids = hf_model.generate(feats, language="tr", task="transcribe", max_new_tokens=256)
            return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()

        return _tx_hf
    except Exception as exc:
        print(f"WARN transformers Whisper fallback failed: {exc}")

    # Path 3: faster-whisper CPU fallback if CUDA paths failed
    if want_cuda:
        try:
            from faster_whisper import WhisperModel

            wm_cpu = WhisperModel(model_name, device="cpu", compute_type="int8")

            def _tx_cpu(wav_path: Path) -> str:
                audio = _load_audio_16k_mono(wav_path)
                segments, _ = wm_cpu.transcribe(audio, language="tr", beam_size=3)
                return " ".join(seg.text.strip() for seg in segments).strip()

            return _tx_cpu
        except Exception:
            pass

    # Path 4: openai-whisper
    try:
        import whisper

        wm_oai = whisper.load_model(model_name)

        def _tx_oai(wav_path: Path) -> str:
            audio = _load_audio_16k_mono(wav_path)
            res = wm_oai.transcribe(audio, language="tr")
            return str(res.get("text", "")).strip()

        return _tx_oai
    except ImportError:
        return None


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def load_utmos():
    try:
        import librosa
        import torch
        from piper_tts.train.vits.mos import MosPredictor

        pred = MosPredictor()

        def _score(wav_path: Path) -> float | None:
            audio, sr = librosa.load(str(wav_path), sr=None, mono=True)
            return round(float(pred.score(torch.from_numpy(audio), sr)), 3)

        return _score
    except Exception:
        return None


def build_review_html(rows: list[dict[str, Any]], summary: dict[str, Any], out_html: Path) -> None:
    speakers = sorted({r["speaker"] for r in rows})
    categories = sorted({r["category"] for r in rows})
    spk_opts = "\n".join(f'<option value="{html.escape(s)}">{html.escape(s)}</option>' for s in speakers)
    cat_opts = "\n".join(f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in categories)

    cards = []
    for r in rows:
        wer_pct = f"{r['wer']*100:.1f}%" if r.get("wer") is not None else "—"
        cer_pct = f"{r['cer']*100:.1f}%" if r.get("cer") is not None else "—"
        mos_str = f"{r['utmos']:.2f}" if r.get("utmos") is not None else "—"
        rtf_str = f"{r['rtf']:.3f}" if r.get("rtf") is not None else "—"
        cards.append(
            f"""<article class="card" data-speaker="{html.escape(r['speaker'])}" data-cat="{html.escape(r['category'])}">
  <div class="meta">
    <strong>{html.escape(r['speaker'])}</strong> · <span>{html.escape(r['id'])}</span> · <span>{html.escape(r['category'])}</span>
    <span class="metrics">WER {wer_pct} | CER {cer_pct} | UTMOS {mos_str} | RTF {rtf_str}</span>
  </div>
  <audio controls preload="none" src="{html.escape(r['audio_rel'])}"></audio>
  <p><b>Ham:</b> {html.escape(r['raw_text'])}</p>
  <p><b>Konuşma:</b> {html.escape(r['spoken_text'])}</p>
  <p><b>Whisper:</b> {html.escape(r.get('transcript') or '(çalıştırılmadı)')}</p>
</article>"""
        )

    doc = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>AstroVoice Değerlendirme Raporu</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #101218; color: #eceef4; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ margin: 0 0 8px; font-size: 22px; }}
  .summary {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0; }}
  .stat {{ background: #191d26; border: 1px solid #2b3140; padding: 10px 14px; border-radius: 8px; font-size: 14px; }}
  .filters {{ display: flex; gap: 12px; margin-bottom: 16px; }}
  select {{ background: #191d26; color: #eceef4; border: 1px solid #2b3140; padding: 8px 10px; border-radius: 6px; }}
  .card {{ background: #171a22; border: 1px solid #262c3a; border-radius: 8px; padding: 14px; margin-bottom: 12px; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 10px; font-size: 13px; color: #aab2c5; margin-bottom: 8px; align-items: center; }}
  .metrics {{ margin-left: auto; color: #f0abc5; }}
  audio {{ width: 100%; height: 36px; margin-bottom: 8px; }}
  p {{ margin: 4px 0; font-size: 14px; line-height: 1.45; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>AstroVoice Dinleme ve Kalite Raporu</h1>
  <div class="summary">
    <div class="stat">Durum: <b>{summary.get('status', 'OK')}</b></div>
    <div class="stat">Örnek: <b>{summary['count']}</b> (Sorunlu: <b>{summary.get('failed_clips', 0)}</b>)</div>
    <div class="stat">Makro WER / CER: <b>{summary.get('avg_wer_pct', '—')} / {summary.get('avg_cer_pct', '—')}</b></div>
    <div class="stat">Mikro WER / CER: <b>{summary.get('micro_wer_pct', '—')} / {summary.get('micro_cer_pct', '—')}</b></div>
    <div class="stat">İpucu Eşleşme: <b>{summary.get('hints_hit_pct', '—')}</b></div>
    <div class="stat">Ort. UTMOS: <b>{summary.get('avg_utmos', '—')}</b></div>
    <div class="stat">Ort. RTF: <b>{summary.get('avg_rtf', '—')}</b></div>
  </div>
  <div class="filters">
    <select id="spk"><option value="">Tüm konuşmacılar</option>{spk_opts}</select>
    <select id="cat"><option value="">Tüm kategoriler</option>{cat_opts}</select>
  </div>
  <div id="list">{"".join(cards)}</div>
</div>
<script>
  const spk = document.getElementById("spk");
  const cat = document.getElementById("cat");
  function applyFilter() {{
    for (const el of document.querySelectorAll(".card")) {{
      const okSpk = !spk.value || el.dataset.speaker === spk.value;
      const okCat = !cat.value || el.dataset.cat === cat.value;
      el.style.display = (okSpk && okCat) ? "" : "none";
    }}
  }}
  spk.onchange = applyFilter;
  cat.onchange = applyFilter;
</script>
</body>
</html>"""
    out_html.write_text(doc, encoding="utf-8")


def evaluate_directory(
    wav_dir: Path,
    eval_path: Path,
    out_html: Path,
    whisper_model: str = "large-v3-turbo",
    skip_whisper: bool = False,
    skip_utmos: bool = False,
) -> dict[str, Any]:
    eval_items = {x["id"]: x for x in json.loads(eval_path.read_text(encoding="utf-8"))}
    meta_file = wav_dir / "synth_meta.json"
    synth_meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}

    transcribe = None if skip_whisper else load_transcriber(whisper_model)
    score_mos = None if skip_utmos else load_utmos()

    wavs = sorted(wav_dir.rglob("*.wav"))
    rows: list[dict[str, Any]] = []
    tot_w_dist = tot_w_len = tot_c_dist = tot_c_len = 0
    hints_hit = hints_total = failed_clips = 0
    for wav in wavs:
        stem = wav.stem
        item = eval_items.get(stem)
        if not item:
            continue
        rel = wav.relative_to(out_html.parent).as_posix() if out_html.parent in wav.parents else wav.name
        speaker = wav.parent.name if wav.parent != wav_dir else "default"
        mkey = wav.relative_to(wav_dir).as_posix()
        meta = synth_meta.get(mkey, {})
        spoken_text = meta.get("spoken_text") or item["raw_text"]
        dur_s, peak, audio_ok = _inspect_audio_wav(wav)
        if not audio_ok:
            failed_clips += 1
        transcript = transcribe(wav) if (transcribe and audio_ok) else None
        if transcript is not None:
            wer, cer, wd, wl, cd, cl = compute_wer_cer_details(spoken_text, transcript)
            tot_w_dist += wd
            tot_w_len += wl
            tot_c_dist += cd
            tot_c_len += cl
        else:
            wer = cer = None
        exp_hints = item.get("expected_spoken_hints") or []
        if transcript is not None and exp_hints:
            hyp_low = tr_lower(transcript)
            for h in exp_hints:
                hints_total += 1
                if tr_lower(str(h)) in hyp_low:
                    hints_hit += 1
        utmos = score_mos(wav) if (score_mos and audio_ok) else None
        rtf = meta.get("rtf")
        rows.append(
            {
                "id": stem,
                "speaker": speaker,
                "category": item["category"],
                "raw_text": item["raw_text"],
                "spoken_text": spoken_text,
                "transcript": transcript,
                "wer": wer,
                "cer": cer,
                "utmos": utmos,
                "rtf": rtf,
                "dur_s": dur_s,
                "peak": peak,
                "audio_ok": audio_ok,
                "audio_rel": rel,
            }
        )

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        ws = [x["wer"] for x in sub if x["wer"] is not None]
        cs = [x["cer"] for x in sub if x["cer"] is not None]
        rs = [x["rtf"] for x in sub if x["rtf"] is not None]
        return {
            "count": len(sub),
            "failed_clips": sum(1 for x in sub if not x["audio_ok"]),
            "avg_wer_pct": f"{(sum(ws)/len(ws))*100:.2f}%" if ws else "—",
            "avg_cer_pct": f"{(sum(cs)/len(cs))*100:.2f}%" if cs else "—",
            "avg_rtf": f"{sum(rs)/len(rs):.3f}" if rs else "—",
        }

    by_speaker = {s: _agg([r for r in rows if r["speaker"] == s]) for s in sorted({r["speaker"] for r in rows})}
    by_category = {c: _agg([r for r in rows if r["category"] == c]) for c in sorted({r["category"] for r in rows})}
    wers = [r["wer"] for r in rows if r["wer"] is not None]
    cers = [r["cer"] for r in rows if r["cer"] is not None]
    moses = [r["utmos"] for r in rows if r["utmos"] is not None]
    rtfs = [r["rtf"] for r in rows if r["rtf"] is not None]
    status = "FAILED_EMPTY" if len(rows) == 0 else ("WARNING_AUDIO_FAILURES" if failed_clips > 0 else "OK")
    summary = {
        "status": status,
        "count": len(rows),
        "failed_clips": failed_clips,
        "avg_wer_pct": f"{(sum(wers)/len(wers))*100:.2f}%" if wers else "—",
        "avg_cer_pct": f"{(sum(cers)/len(cers))*100:.2f}%" if cers else "—",
        "micro_wer_pct": f"{(tot_w_dist/tot_w_len)*100:.2f}%" if tot_w_len else "—",
        "micro_cer_pct": f"{(tot_c_dist/tot_c_len)*100:.2f}%" if tot_c_len else "—",
        "hints_hit_pct": f"{(hints_hit/hints_total)*100:.1f}%" if hints_total else "—",
        "avg_utmos": f"{sum(moses)/len(moses):.3f}" if moses else "—",
        "avg_rtf": f"{sum(rtfs)/len(rtfs):.3f}" if rtfs else "—",
        "by_speaker": by_speaker,
        "by_category": by_category,
    }
    build_review_html(rows, summary, out_html)
    json_out = out_html.with_suffix(".json")
    json_out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    default_eval = Path(__file__).resolve().parents[1] / "astro_lexicon" / "eval_sentences_tr.json"
    parser = argparse.ArgumentParser(description="TTS kalite ve dinleme raporu ureticisi")
    parser.add_argument("--wav-dir", type=Path, required=True)
    parser.add_argument("--eval-json", type=Path, default=default_eval)
    parser.add_argument("--out-html", type=Path, required=True)
    parser.add_argument("--whisper-model", type=str, default="large-v3-turbo")
    parser.add_argument("--skip-whisper", action="store_true")
    parser.add_argument("--skip-utmos", action="store_true")
    args = parser.parse_args()
    summary = evaluate_directory(
        args.wav_dir, args.eval_json, args.out_html, args.whisper_model, args.skip_whisper, args.skip_utmos
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
