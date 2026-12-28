"""Environment inventory, audio integrity audit, and deterministic train/val splits for AstroVoice."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata as importlib_meta
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tarfile
import unicodedata
import wave
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _pkg_version(*candidates: str) -> str | None:
    for name in candidates:
        try:
            return importlib_meta.version(name)
        except importlib_meta.PackageNotFoundError:
            continue
    return None


def _read_ram_gb() -> float | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round(kb / (1024 * 1024), 2)
    return None


def collect_env_inventory(repo_root: Path = ROOT, work_root: Path | None = None) -> dict[str, Any]:
    """Collect GPU, disk, system, package, espeak-ng, and repo commit telemetry."""
    disk_target = work_root if (work_root and work_root.exists()) else repo_root
    disk_free_gb = round(shutil.disk_usage(disk_target).free / 1e9, 2)

    cuda_info: dict[str, Any] = {"available": False, "gpu_name": None, "vram_gb": None, "bf16_supported": False}
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cuda_info = {
                "available": True,
                "gpu_name": props.name,
                "vram_gb": round(props.total_memory / 1e9, 2),
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
    except Exception:
        pass

    espeak_ver = "missing"
    if shutil.which("espeak-ng"):
        res = subprocess.run(["espeak-ng", "--version"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            espeak_ver = res.stdout.strip().splitlines()[0]

    git_sha = "unknown"
    if (repo_root / ".git").exists():
        res = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            git_sha = res.stdout.strip()

    pkg_map = {
        "torch": ("torch",),
        "torchaudio": ("torchaudio",),
        "torchvision": ("torchvision",),
        "piper": ("piper-tts", "piper", "piper_tts"),
        "qwen_tts": ("qwen-tts", "qwen_tts"),
        "peft": ("peft",),
        "transformers": ("transformers",),
        "faster_whisper": ("faster-whisper", "faster_whisper"),
        "librosa": ("librosa",),
        "soundfile": ("soundfile",),
        "onnxruntime": ("onnxruntime", "onnxruntime-gpu"),
    }
    packages = {k: _pkg_version(*cands) for k, cands in pkg_map.items()}

    return {
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _read_ram_gb(),
        "disk_free_gb": disk_free_gb,
        "cuda": cuda_info,
        "packages": packages,
        "espeak_ng": espeak_ver,
        "git_sha": git_sha,
    }


def _inspect_audio(path: Path) -> tuple[int, int, float]:
    """Return (sample_rate, channels, duration_sec) using soundfile or stdlib wave."""
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return int(info.samplerate), int(info.channels), float(info.duration)
    except ImportError:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            dur = wf.getnframes() / float(sr)
            return int(sr), int(ch), float(dur)


def _ensure_extracted(data_dir: Path, marker_rel: str, tgz_path: Path) -> None:
    if (data_dir / marker_rel).exists():
        return
    if not tgz_path.exists():
        raise FileNotFoundError(f"Veri klasoru ve arsivi bulunamadi: {data_dir / marker_rel} / {tgz_path}")
    data_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(data_dir)


def _split_rows(rows: list[Any], spk_fn: Any, seed: int, val_ratio: float) -> tuple[list[Any], list[Any]]:
    by_spk: dict[str, list[Any]] = {}
    for row in rows:
        by_spk.setdefault(spk_fn(row), []).append(row)
    rng = random.Random(seed)
    train_rows, val_rows = [], []
    for spk in sorted(by_spk):
        bucket = list(by_spk[spk])
        rng.shuffle(bucket)
        if len(bucket) >= 6:
            n_val = max(2, min(25, round(len(bucket) * val_ratio)))
        elif len(bucket) >= 2:
            n_val = 1
        else:
            n_val = 0
        val_rows.extend(bucket[:n_val])
        train_rows.extend(bucket[n_val:])
    return train_rows, val_rows


def _speaker_stats(rows: list[tuple[str, float, int]], train_spks: list[str], val_spks: list[str]) -> dict[str, Any]:
    by_spk: dict[str, list[float]] = {}
    sr_set: set[int] = set()
    for spk, dur, sr in rows:
        by_spk.setdefault(spk, []).append(dur)
        sr_set.add(sr)
    per_spk: dict[str, Any] = {}
    for spk in sorted(by_spk):
        durs = by_spk[spk]
        per_spk[spk] = {
            "clips": len(durs),
            "train_clips": sum(1 for s in train_spks if s == spk),
            "val_clips": sum(1 for s in val_spks if s == spk),
            "total_min": round(sum(durs) / 60.0, 2),
            "min_dur": round(min(durs), 3),
            "median_dur": round(statistics.median(durs), 3),
            "max_dur": round(max(durs), 3),
        }
    return {
        "speaker_count": len(per_spk),
        "valid_clips": len(rows),
        "train_clips": len(train_spks),
        "val_clips": len(val_spks),
        "total_min": round(sum(d for _, d, _ in rows) / 60.0, 2),
        "sample_rates": sorted(sr_set),
        "speakers": per_spk,
    }


def _audit_piper_stage(
    stage: str,
    data_dir: Path,
    tgz_path: Path,
    work_manifests: Path,
    storage_manifests: Path,
    seed: int,
    val_ratio: float,
) -> dict[str, Any]:
    _ensure_extracted(data_dir, "metadata.csv", tgz_path)
    raw_rows: list[tuple[str, str, str]] = []
    with (data_dir / "metadata.csv").open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="|"):
            if len(row) >= 3 and row[0].strip() and row[1].strip():
                txt = unicodedata.normalize("NFC", "|".join(row[2:]).strip()).replace("|", " ")
                raw_rows.append((row[0].strip(), row[1].strip(), txt))

    valid: list[tuple[str, str, str, float, int]] = []
    dropped: list[dict[str, Any]] = []
    raw_spks = {spk for _, spk, _ in raw_rows}
    for rel, spk, txt in raw_rows:
        wav_p = data_dir / rel
        if not wav_p.exists():
            dropped.append({"rel": rel, "speaker": spk, "reason": "missing"})
            continue
        try:
            sr, ch, dur = _inspect_audio(wav_p)
        except Exception as exc:
            dropped.append({"rel": rel, "speaker": spk, "reason": f"corrupt:{exc}"})
            continue
        if sr != 22050 or ch != 1 or dur < 0.5 or not txt:
            dropped.append({"rel": rel, "speaker": spk, "reason": f"invalid:sr={sr},ch={ch},dur={dur:.2f}"})
            continue
        valid.append((rel, spk, txt, dur, sr))

    if len(dropped) > len(raw_rows) * 0.05:
        raise RuntimeError(f"{stage}: %5'ten fazla klip elendi ({len(dropped)}/{len(raw_rows)})")
    if {r[1] for r in valid} != raw_spks or not valid:
        raise RuntimeError(f"{stage}: gecerli klibi kalmayan konusmaci var.")

    train_r, val_r = _split_rows(valid, lambda r: r[1], seed, val_ratio)
    train_paths = {r[0] for r in train_r}
    val_paths = {r[0] for r in val_r}
    assert not (train_paths & val_paths), f"{stage}: train/val kesisimi tespit edildi!"

    for name, subset in ((f"{stage}_train.csv", train_r), (f"{stage}_val.csv", val_r)):
        content = "\n".join(f"{rel}|{spk}|{txt}" for rel, spk, txt, _, _ in subset) + ("\n" if subset else "")
        (work_manifests / name).write_text(content, encoding="utf-8")
        (storage_manifests / name).write_text(content, encoding="utf-8")

    summary = _speaker_stats(
        [(r[1], r[3], r[4]) for r in valid],
        [r[1] for r in train_r],
        [r[1] for r in val_r],
    )
    summary["dropped_count"] = len(dropped)
    summary["dropped"] = dropped[:20]
    return summary


def _audit_qwen(
    qwen_dir: Path,
    tgz_path: Path,
    work_manifests: Path,
    storage_manifests: Path,
    seed: int,
    val_ratio: float,
) -> dict[str, Any]:
    _ensure_extracted(qwen_dir, "qwen3_train_raw.jsonl", tgz_path)
    raw_lines = [
        json.loads(line)
        for line in (qwen_dir / "qwen3_train_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    valid: list[tuple[dict[str, Any], float, int]] = []
    dropped: list[dict[str, Any]] = []
    raw_spks = {r["speaker"] for r in raw_lines}

    for rec in raw_lines:
        spk = rec["speaker"]
        aud = Path(rec["audio"])
        aud_abs = aud if aud.is_absolute() else (qwen_dir / aud)
        ref = Path(rec["ref_audio"])
        ref_abs = ref if ref.is_absolute() else (qwen_dir / ref)
        if not aud_abs.exists() or not ref_abs.exists():
            dropped.append({"audio": rec["audio"], "speaker": spk, "reason": "missing_audio_or_ref"})
            continue
        try:
            sr, ch, dur = _inspect_audio(aud_abs)
            ref_sr, ref_ch, ref_dur = _inspect_audio(ref_abs)
        except Exception as exc:
            dropped.append({"audio": rec["audio"], "speaker": spk, "reason": f"corrupt:{exc}"})
            continue
        if sr != 24000 or ch != 1 or dur < 0.5 or ref_sr != 24000 or ref_ch != 1 or ref_dur < 0.5:
            dropped.append({"audio": rec["audio"], "speaker": spk, "reason": f"invalid:sr={sr}/{ref_sr},ch={ch},dur={dur:.2f}"})
            continue
        clean_rec = dict(rec)
        clean_rec["text"] = unicodedata.normalize("NFC", str(rec["text"]).strip())
        valid.append((clean_rec, dur, sr))

    if len(dropped) > len(raw_lines) * 0.05:
        raise RuntimeError(f"qwen: %5'ten fazla klip elendi ({len(dropped)}/{len(raw_lines)})")
    if {r[0]["speaker"] for r in valid} != raw_spks or not valid:
        raise RuntimeError("qwen: gecerli klibi kalmayan konusmaci var.")

    train_r, val_r = _split_rows(valid, lambda r: r[0]["speaker"], seed, val_ratio)
    train_paths = {str((qwen_dir / r[0]["audio"]).resolve()) for r in train_r}
    val_paths = {str((qwen_dir / r[0]["audio"]).resolve()) for r in val_r}
    assert not (train_paths & val_paths), "qwen: train/val kesisimi tespit edildi!"

    for name, subset in (("qwen_train.jsonl", train_r), ("qwen_val.jsonl", val_r)):
        payload = "\n".join(json.dumps(r[0], ensure_ascii=False) for r in subset) + ("\n" if subset else "")
        (work_manifests / name).write_text(payload, encoding="utf-8")
        (storage_manifests / name).write_text(payload, encoding="utf-8")

    summary = _speaker_stats(
        [(r[0]["speaker"], r[1], r[2]) for r in valid],
        [r[0]["speaker"] for r in train_r],
        [r[0]["speaker"] for r in val_r],
    )
    summary["dropped_count"] = len(dropped)
    summary["dropped"] = dropped[:20]
    return summary


def build_splits_and_audit(
    storage_root: Path,
    work_root: Path,
    seed: int = 42,
    val_ratio: float = 0.05,
) -> dict[str, Any]:
    """Verify all Piper & Qwen clips, emit disjoint train/val splits, and lock speaker_map.json."""
    work_manifests = work_root / "manifests"
    storage_manifests = storage_root / "manifests"
    work_manifests.mkdir(parents=True, exist_ok=True)
    storage_manifests.mkdir(parents=True, exist_ok=True)

    datasets = storage_root / "datasets"
    pilot_sum = _audit_piper_stage(
        "pilot", work_root / "pilot_1f1m", datasets / "pilot_1f1m.tar.gz", work_manifests, storage_manifests, seed, val_ratio
    )
    full_sum = _audit_piper_stage(
        "full", work_root / "full_5f5m", datasets / "full_5f5m.tar.gz", work_manifests, storage_manifests, seed, val_ratio
    )
    qwen_sum = _audit_qwen(
        work_root / "qwen_data", datasets / "refs_and_qwen.tar.gz", work_manifests, storage_manifests, seed, val_ratio
    )

    speaker_map = {spk: idx for idx, spk in enumerate(sorted(full_sum["speakers"]))}
    smap_txt = json.dumps(speaker_map, ensure_ascii=False, indent=2)
    (work_manifests / "speaker_map.json").write_text(smap_txt, encoding="utf-8")
    (storage_manifests / "speaker_map.json").write_text(smap_txt, encoding="utf-8")

    report = {
        "seed": seed,
        "val_ratio": val_ratio,
        "speaker_map": speaker_map,
        "pilot": pilot_sum,
        "full": full_sum,
        "qwen": qwen_sum,
    }
    rep_txt = json.dumps(report, ensure_ascii=False, indent=2)
    (work_manifests / "dataset_audit_report.json").write_text(rep_txt, encoding="utf-8")
    (storage_manifests / "dataset_audit_report.json").write_text(rep_txt, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="AstroVoice env inventory + dataset integrity + stratified splits")
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--work-root", type=Path, default=Path("/content/work"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    args = parser.parse_args()

    storage_root = args.storage_root or (
        Path("/content/drive/MyDrive/astrovoice-train")
        if Path("/content/drive/MyDrive").exists()
        else Path("/content/astrovoice_storage")
    )
    storage_root.mkdir(parents=True, exist_ok=True)
    args.work_root.mkdir(parents=True, exist_ok=True)

    env_inv = collect_env_inventory(ROOT, args.work_root)
    env_txt = json.dumps(env_inv, ensure_ascii=False, indent=2)
    (args.work_root / "manifests").mkdir(parents=True, exist_ok=True)
    (storage_root / "manifests").mkdir(parents=True, exist_ok=True)
    (args.work_root / "manifests" / "env_inventory.json").write_text(env_txt, encoding="utf-8")
    (storage_root / "manifests" / "env_inventory.json").write_text(env_txt, encoding="utf-8")

    audit_rep = build_splits_and_audit(storage_root, args.work_root, seed=args.seed, val_ratio=args.val_ratio)
    compact = {
        "env": env_inv,
        "pilot": {k: v for k, v in audit_rep["pilot"].items() if k != "dropped"},
        "full": {k: v for k, v in audit_rep["full"].items() if k != "dropped"},
        "qwen": {k: v for k, v in audit_rep["qwen"].items() if k != "dropped"},
        "speaker_map": audit_rep["speaker_map"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    print("AUDIT_SPLITS_DONE")


if __name__ == "__main__":
    main()
