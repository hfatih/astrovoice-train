"""Production & smoke training pipeline for Piper VITS (2-speaker pilot & 10-speaker full)."""
from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from budget_guard import BudgetGuard  # noqa: E402
from eval_tts_quality import evaluate_directory  # noqa: E402
from normalize_for_tts import prepare_for_tts  # noqa: E402

DEFAULT_DICT = ROOT / "astro_lexicon" / "astronomy_tr_expanded.json"
DEFAULT_EVAL = ROOT / "astro_lexicon" / "eval_sentences_tr.json"
WARMSTART_URL = "https://huggingface.co/datasets/rhasspy/piper-checkpoints/resolve/main/en/en_US/libritts_r/medium/best.ckpt"


def _detect_piper_module() -> tuple[str, str]:
    mod = next((m for m in ("piper.train", "piper_tts.train") if importlib.util.find_spec(m)), "")
    assert mod, "Piper egitim modulu bulunamadi (piper.train / piper_tts.train)."
    piper_repo = Path("/content/piper1-gpl")
    sha = "unknown"
    if (piper_repo / ".git").exists():
        res = subprocess.run(["git", "-C", str(piper_repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if res.returncode == 0:
            sha = res.stdout.strip()[:12]
    return mod, sha


def _read_csv_rows(csv_path: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="|"):
            if len(row) >= 3 and row[0].strip() and row[1].strip():
                rows.append((row[0].strip(), row[1].strip(), "|".join(row[2:]).strip()))
    return rows


def _prepare_dataset(
    stage: str,
    storage_root: Path,
    work_root: Path,
    allow_boost: bool = True,
) -> tuple[Path, Path, dict[str, Any]]:
    """Prepares dataset directory & validated manifest CSV (train-only; val kept separate)."""
    expected_spks = 2 if stage == "pilot" else 10
    data_dir = work_root / ("pilot_1f1m" if stage == "pilot" else "full_5f5m")
    if not (data_dir / "metadata.csv").exists():
        tgz = storage_root / "datasets" / ("pilot_1f1m.tar.gz" if stage == "pilot" else "full_5f5m.tar.gz")
        assert tgz.exists(), f"Veri arsivi eksik: {tgz}"
        data_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz, "r:gz") as tar:
            tar.extractall(data_dir)

    manifests_dir = work_root / "manifests"
    split_train = manifests_dir / f"{stage}_train.csv"
    source_csv = split_train if split_train.exists() else (data_dir / "metadata.csv")
    base_rows = _read_csv_rows(source_csv)
    assert base_rows, f"Bos manifest: {source_csv}"

    boost_rows: list[tuple[str, str, str]] = []
    boost_dir = storage_root / "astronomy_boost_slice"
    if stage == "full" and allow_boost and (boost_dir / "metadata.csv").exists():
        dst_boost = data_dir / "wavs_boost"
        if dst_boost.exists():
            shutil.rmtree(dst_boost)
        shutil.copytree(boost_dir / "wavs", dst_boost)
        for rel, spk, txt in _read_csv_rows(boost_dir / "metadata.csv"):
            p_check = data_dir / "wavs_boost" / rel
            if p_check.exists():
                boost_rows.append((f"wavs_boost/{rel}", spk, txt))

    combined = base_rows + boost_rows
    spk_counts = Counter(r[1] for r in combined)
    assert len(spk_counts) == expected_spks, (
        f"{stage} icin beklenen konusmaci sayisi {expected_spks}, bulunan {len(spk_counts)}: {sorted(spk_counts)}"
    )

    # Check speaker_map consistency if permanent map exists
    smap_path = storage_root / "manifests" / "speaker_map.json"
    if smap_path.exists() and stage == "full":
        smap = json.loads(smap_path.read_text(encoding="utf-8"))
        assert set(smap) == set(spk_counts), f"speaker_map.json uyumsuz! map={set(smap)} vs csv={set(spk_counts)}"

    out_csv = data_dir / ("train_pilot_merged.csv" if stage == "pilot" else "train_full_merged.csv")
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        for rel, spk, txt in combined:
            fh.write(f"{rel}|{spk}|{txt.replace('|', ' ')}\n")

    durs = [sf.info(str(data_dir / rel)).duration for rel, _, _ in combined[:1500]]
    mean_sec = sum(durs) / max(1, len(durs))
    meta = {
        "stage": stage,
        "source_csv": str(source_csv),
        "train_csv": str(out_csv),
        "expected_num_speakers": expected_spks,
        "speaker_clip_counts": dict(spk_counts),
        "real_clips": len(base_rows),
        "synthetic_boost_clips": len(boost_rows),
        "synthetic_ratio_pct": round(len(boost_rows) / max(1, len(combined)) * 100.0, 2),
        "sampled_mean_dur_sec": round(mean_sec, 3),
    }
    return data_dir, out_csv, meta


def _compute_target_epochs(stage: str, mean_sec: float, smoke_only: bool, override: int | None) -> int:
    if smoke_only:
        return 1
    if override is not None:
        return int(override)
    base_passes = 65.0 if stage == "pilot" else 75.0
    lo, hi = (180, 700) if stage == "pilot" else (250, 900)
    return max(lo, min(hi, int(round(base_passes * mean_sec / 0.37))))


def _detect_num_workers_flag(piper_mod: str, num_workers: int) -> list[str]:
    if num_workers <= 0:
        return []
    try:
        mod = importlib.import_module(f"{piper_mod}.vits.dataset")
        vdm = getattr(mod, "VitsDataModule", None)
        if vdm and "num_workers" in inspect.signature(vdm.__init__).parameters:
            return ["--data.num_workers", str(num_workers)]
    except Exception:
        pass
    return []


def _find_best_mos_ckpt(run_dir: Path) -> Path | None:
    best: tuple[float, float, Path] | None = None
    for p in run_dir.rglob("*val_mos=*.ckpt"):
        m = re.search(r"val_mos=([0-9]+(?:\.[0-9]+)?)", p.stem)
        if not m:
            continue
        item = (float(m.group(1)), p.stat().st_mtime, p)
        if best is None or item > best:
            best = item
    return best[2] if best else None


def _sync_ckpts_to_drive(
    local_run_dir: Path,
    drive_run_dir: Path,
    config_out: Path,
    smoke_only: bool,
) -> tuple[Path | None, Path | None]:
    """Atomically sync newest last.ckpt, config, and best val_mos ckpt from NVMe to Drive."""
    drive_run_dir.mkdir(parents=True, exist_ok=True)
    if config_out.exists():
        tmp_cfg = drive_run_dir / f"{config_out.name}.tmp"
        shutil.copy2(config_out, tmp_cfg)
        os.replace(tmp_cfg, drive_run_dir / config_out.name)

    ckpts = sorted(local_run_dir.rglob("last.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not ckpts:
        ckpts = sorted(local_run_dir.rglob("*last.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    drive_last: Path | None = None
    if ckpts:
        src_last = ckpts[0]
        dst_last = drive_run_dir / "last.ckpt"
        tmp_last = drive_run_dir / "last.ckpt.tmp"
        shutil.copy2(src_last, tmp_last)
        os.replace(tmp_last, dst_last)
        drive_last = dst_last

    best_drive: Path | None = None
    best_mos = _find_best_mos_ckpt(local_run_dir)
    if best_mos and not smoke_only:
        dst_best = drive_run_dir / best_mos.name
        if not (dst_best.exists() and dst_best.stat().st_size == best_mos.stat().st_size):
            tmp_best = drive_run_dir / f"{best_mos.name}.tmp"
            shutil.copy2(best_mos, tmp_best)
            os.replace(tmp_best, dst_best)
        best_drive = dst_best
    return drive_last, best_drive


def _run_piper_cmd(
    cmd: list[str],
    guard: BudgetGuard,
    tick_sec: int = 120,
    note_prefix: str = "piper",
    sync_fn: Any = None,
    sync_every_ticks: int = 7,
) -> int:
    print("Komut:", " ".join(cmd))
    proc = subprocess.Popen(cmd)
    tick_count = 0
    try:
        while proc.poll() is None:
            time.sleep(tick_sec)
            tick = guard.checkpoint(f"{note_prefix}_tick")
            tick_count += 1
            if sync_fn is not None and sync_every_ticks > 0 and tick_count % sync_every_ticks == 0 and not tick["should_stop"]:
                try:
                    sync_fn()
                    print("Synced checkpoints to Drive")
                except Exception as exc:
                    print("WARN periodic Drive sync failed:", exc)
            if tick["should_stop"]:
                print("BudgetGuard limiti -> temiz checkpoint icin SIGINT gonderiliyor...")
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
    finally:
        if proc.poll() is None:
            proc.terminate()
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Piper VITS multi-speaker Turkish+Space TTS")
    parser.add_argument("--stage", choices=("pilot", "full"), required=True)
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--work-root", type=Path, default=Path("/content/work"))
    parser.add_argument("--warmstart-mode", choices=("warmstart", "scratch"), default="warmstart")
    parser.add_argument("--allow-vocoder-fallback", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--val-every-n-epochs", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--run-cu-cap", type=float, default=None)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-whisper", action="store_true")
    args = parser.parse_args()

    storage_root = args.storage_root or (
        Path("/content/drive/MyDrive/astrovoice-train")
        if Path("/content/drive/MyDrive").exists()
        else Path("/content/astrovoice_storage")
    )
    storage_root.mkdir(parents=True, exist_ok=True)
    piper_mod, piper_sha = _detect_piper_module()

    run_name = f"piper_{args.stage}_{'smoke' if args.smoke_only else ('2spk' if args.stage == 'pilot' else '10spk')}"
    default_cap = 3.0 if args.smoke_only else (14.0 if args.stage == "pilot" else 30.0)
    guard = BudgetGuard(
        ledger_path=storage_root / "cu_ledger.json",
        run_name=run_name,
        run_cu_cap=args.run_cu_cap or default_cap,
        monthly_hard_cap=160.0,
    )
    status = guard.start()
    batch_size = args.batch_size or status["piper_batch"]
    precision = status["precision"]

    data_dir, train_csv, data_meta = _prepare_dataset(args.stage, storage_root, args.work_root, allow_boost=not args.smoke_only)
    target_epochs = _compute_target_epochs(args.stage, data_meta["sampled_mean_dur_sec"], args.smoke_only, args.max_epochs)
    expected_spks = data_meta["expected_num_speakers"]
    val_every = (
        args.val_every_n_epochs
        if args.val_every_n_epochs is not None
        else (1 if args.smoke_only else (15 if args.stage == "pilot" else 10))
    )

    run_tag = "smoke_" + args.stage if args.smoke_only else ("piper_pilot_2spk" if args.stage == "pilot" else "piper_full_10spk")
    local_run_dir = args.work_root / "runs" / run_tag
    drive_run_dir = storage_root / "runs" / run_tag
    if args.smoke_only:
        if local_run_dir.exists():
            shutil.rmtree(local_run_dir)
        if drive_run_dir.exists():
            shutil.rmtree(drive_run_dir)
    local_run_dir.mkdir(parents=True, exist_ok=True)
    drive_run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.work_root / f"cache_{run_tag}"
    config_out = local_run_dir / f"{args.stage}_config.json"

    # Cross-session resume support from synced Drive checkpoint
    if not args.smoke_only and not list(local_run_dir.rglob("*last.ckpt")) and (drive_run_dir / "last.ckpt").exists():
        shutil.copy2(drive_run_dir / "last.ckpt", local_run_dir / "resumed_last.ckpt")
        if (drive_run_dir / config_out.name).exists() and not config_out.exists():
            shutil.copy2(drive_run_dir / config_out.name, config_out)
        print("Drive last.ckpt yerel NVMe uzerine kopyalandi -> resume edilecek.")

    warmstart_ckpt = args.work_root / "warmstart" / "libritts_r_medium.ckpt"
    if args.warmstart_mode == "warmstart" and not warmstart_ckpt.exists():
        warmstart_ckpt.parent.mkdir(parents=True, exist_ok=True)
        print("CC-BY 4.0 LibriTTS-R medium warmstart checkpoint indiriliyor...")
        urllib.request.urlretrieve(WARMSTART_URL, warmstart_ckpt)

    dm_extra = _detect_num_workers_flag(piper_mod, args.num_workers)
    existing_ckpts = sorted(local_run_dir.rglob("*last.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    cmd_base = [
        sys.executable, "-m", piper_mod, "fit",
        "--data.voice_name", f"tr_TR-astronews-{run_tag}-medium",
        "--data.csv_path", str(train_csv),
        "--data.audio_dir", str(data_dir),
        "--model.sample_rate", "22050",
        "--model.num_speakers", str(expected_spks),
        "--data.espeak_voice", "tr",
        "--data.cache_dir", str(cache_dir),
        "--data.config_path", str(config_out),
        "--data.batch_size", str(batch_size),
        "--data.length_bucketing", "true",
        *dm_extra,
        "--trainer.precision", str(precision),
        "--trainer.check_val_every_n_epoch", str(val_every),
        "--trainer.max_epochs", str(target_epochs),
        "--trainer.max_time", guard.max_time_lightning(),
        "--trainer.default_root_dir", str(local_run_dir),
    ]

    sync_fn = None if args.smoke_only else (lambda: _sync_ckpts_to_drive(local_run_dir, drive_run_dir, config_out, False))
    actual_mode = args.warmstart_mode
    if existing_ckpts:
        # Validate existing config speaker count before resuming!
        if config_out.exists():
            prev_cfg = json.loads(config_out.read_text(encoding="utf-8"))
            prev_spks = prev_cfg.get("num_speakers") or len(prev_cfg.get("speaker_id_map") or {})
            assert int(prev_spks) == expected_spks, f"Eski checkpoint konusmaci sayisi uyumsuz: {prev_spks} != {expected_spks}"
        actual_mode = f"resume_from:{existing_ckpts[0].name}"
        rc = _run_piper_cmd(cmd_base + ["--ckpt_path", str(existing_ckpts[0])], guard, note_prefix=args.stage, sync_fn=sync_fn)
    elif args.warmstart_mode == "scratch":
        actual_mode = "scratch_random_init"
        rc = _run_piper_cmd(cmd_base, guard, note_prefix=args.stage, sync_fn=sync_fn)
    else:
        actual_mode = "warmstart_libritts_r_cc_by"
        rc = _run_piper_cmd(cmd_base + ["--model.warmstart_ckpt", str(warmstart_ckpt)], guard, note_prefix=args.stage, sync_fn=sync_fn)
        if rc != 0 and not list(local_run_dir.rglob("last.ckpt")) and not guard.should_stop():
            if args.allow_vocoder_fallback:
                print("Tam warmstart yuklenemedi -> acik vocoder_warmstart_ckpt yedegine geciliyor...")
                actual_mode = "warmstart_vocoder_only_fallback"
                rc = _run_piper_cmd(cmd_base + ["--model.vocoder_warmstart_ckpt", str(warmstart_ckpt)], guard, note_prefix=args.stage, sync_fn=sync_fn)
            else:
                raise RuntimeError(f"Piper warmstart egitimi basarisiz oldu (rc={rc}). Detay icin ciktiya bakin.")

    ckpts = sorted(local_run_dir.rglob("*last.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    assert ckpts, f"Egitim sonunda last.ckpt bulunamadi ({local_run_dir})!"
    last_ckpt = ckpts[0]

    # Smoke-only resume verification: run 1 more epoch from saved last.ckpt!
    resume_verified = False
    if args.smoke_only:
        print("\n=== [Smoke] Yeni surecte --ckpt_path resume dogrulaniyor (epoch -> 2) ===")
        cmd_res = [c for c in cmd_base]
        ep_i = cmd_res.index("--trainer.max_epochs")
        cmd_res[ep_i + 1] = "2"
        rc_res = _run_piper_cmd(cmd_res + ["--ckpt_path", str(last_ckpt)], guard, tick_sec=30, note_prefix=f"{args.stage}_resume")
        assert rc_res == 0, f"Smoke resume basarisiz (rc={rc_res})"
        ckpts = sorted(local_run_dir.rglob("*last.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        last_ckpt = ckpts[0]
        resume_verified = True

    # Sync final last.ckpt, config, and best val_mos checkpoint atomically to persistent Drive
    drive_last_ckpt, best_mos_drive = _sync_ckpts_to_drive(local_run_dir, drive_run_dir, config_out, args.smoke_only)
    assert drive_last_ckpt is not None, f"Drive senkronu sonrasi last.ckpt bulunamadi ({drive_run_dir})!"
    best_mos_ckpt = _find_best_mos_ckpt(local_run_dir)
    export_ckpt = best_mos_ckpt if (best_mos_ckpt and not args.smoke_only) else last_ckpt

    # Export ONNX & verify in clean inference
    export_dir = storage_root / "exports" / run_tag
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_out = export_dir / f"tr_TR-astronews-{run_tag}-medium.onnx"
    json_out = export_dir / f"tr_TR-astronews-{run_tag}-medium.onnx.json"

    subprocess.check_call([
        sys.executable, "-m", f"{piper_mod}.export_onnx",
        "--checkpoint", str(export_ckpt),
        "--output-file", str(onnx_out),
    ])
    shutil.copy2(config_out, json_out)

    cfg = json.loads(json_out.read_text(encoding="utf-8"))
    speaker_map = cfg.get("speaker_id_map") or {}
    assert len(speaker_map) == expected_spks, f"Export JSON speaker_id_map beklenen {expected_spks}, bulunan {len(speaker_map)}: {speaker_map}"

    if not args.smoke_only:
        subprocess.run([
            sys.executable, "-m", f"{piper_mod}.phoneme_counts",
            "--config", str(json_out),
            "--csv", str(train_csv),
            "--cache-dir", str(cache_dir),
        ], check=False)

    # Synthesize & evaluate across ALL speakers on CPU (real target deployment check!)
    from piper import PiperVoice, SynthesisConfig

    voice = PiperVoice.load(str(onnx_out), config_path=str(json_out), use_cuda=False)
    eval_items = json.loads(DEFAULT_EVAL.read_text(encoding="utf-8"))
    if args.smoke_only:
        eval_items = eval_items[:4]
    wav_out = export_dir / "eval_wavs"
    if wav_out.exists():
        shutil.rmtree(wav_out)
    synth_meta: dict[str, Any] = {}

    for spk_name, spk_id in speaker_map.items():
        sdir = wav_out / spk_name
        sdir.mkdir(parents=True, exist_ok=True)
        for item in eval_items:
            spoken = prepare_for_tts(item["raw_text"], dict_path=DEFAULT_DICT, apply_suggest=True)
            out_w = sdir / f"{item['id']}.wav"
            t0 = time.perf_counter()
            with wave.open(str(out_w), "wb") as wf:
                voice.synthesize_wav(spoken, wf, syn_config=SynthesisConfig(speaker_id=int(spk_id)))
            infer_s = time.perf_counter() - t0
            with wave.open(str(out_w), "rb") as wf:
                aud_s = wf.getnframes() / float(max(1, wf.getframerate()))
            synth_meta[f"{spk_name}/{item['id']}.wav"] = {"spoken_text": spoken, "rtf": round(infer_s / max(0.01, aud_s), 3)}

    (wav_out / "synth_meta.json").write_text(json.dumps(synth_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = evaluate_directory(
        wav_out,
        DEFAULT_EVAL,
        export_dir / f"{run_tag}_review.html",
        whisper_model="large-v3-turbo",
        skip_whisper=args.skip_whisper,
        skip_utmos=True,
    )

    # Copy sample wavs into user listening folder
    if not args.smoke_only:
        showcase = storage_root / "ornek_sesler_dinle"
        showcase.mkdir(parents=True, exist_ok=True)
        for spk_name in speaker_map:
            for sample_id in ("ast_01.wav", "tr_01.wav"):
                src_w = wav_out / spk_name / sample_id
                if src_w.exists():
                    shutil.copy2(src_w, showcase / f"piper_{args.stage}_{spk_name}_{sample_id}")

    ck = guard.checkpoint(f"{args.stage}_complete")
    run_manifest = {
        "stage": args.stage,
        "smoke_only": args.smoke_only,
        "piper_module": piper_mod,
        "piper_git_sha": piper_sha,
        "training_mode": actual_mode,
        "warmstart_ckpt": str(warmstart_ckpt) if args.warmstart_mode == "warmstart" else None,
        "resume_verified": resume_verified,
        "precision": precision,
        "batch_size": batch_size,
        "target_epochs": target_epochs,
        "val_every_n_epochs": val_every,
        "num_workers": args.num_workers if dm_extra else 0,
        "last_ckpt": str(drive_last_ckpt),
        "best_mos_ckpt": str(best_mos_drive) if best_mos_drive else None,
        "exported_ckpt": str(export_ckpt),
        "onnx_out": str(onnx_out),
        "json_out": str(json_out),
        "speaker_id_map": speaker_map,
        "dataset": data_meta,
        "eval_summary": summary,
        "cu_checkpoint": ck,
    }
    (export_dir / "run_manifest.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(run_manifest, ensure_ascii=False, indent=2))
    print("PIPER_DONE")


if __name__ == "__main__":
    main()
