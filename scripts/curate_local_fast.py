"""Fast parallel local-Parquet curator for 5F+5M Turkish + Space TTS datasets."""
from __future__ import annotations

import argparse
import html as html_lib
import io
import json
import os
import shutil
import sys
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from budget_guard import BudgetGuard  # noqa: E402
from normalize_for_tts import prepare_for_tts  # noqa: E402

DEFAULT_DICT = ROOT / "astro_lexicon" / "astronomy_tr_expanded.json"
ANTALIA_REPO = "cloud0day3/antalia-voice-corpus"
TSC94_REPO = "KaanAydinli/tsc-tr-filtered-94h-clean"
ALANIA_REPO = "cloud0day3/alania-synthetic-speech-tr"

_WORKER_DICT_PATH: str = str(DEFAULT_DICT)


def _worker_init(dict_path: str) -> None:
    global _WORKER_DICT_PATH
    _WORKER_DICT_PATH = dict_path


def _decode_audio_cell(aud: Any) -> tuple[np.ndarray, int] | tuple[None, None]:
    if isinstance(aud, dict):
        if aud.get("bytes"):
            arr, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32")
        elif aud.get("path") and Path(aud["path"]).exists():
            arr, sr = sf.read(aud["path"], dtype="float32")
        else:
            return None, None
    elif isinstance(aud, (bytes, bytearray)):
        arr, sr = sf.read(io.BytesIO(aud), dtype="float32")
    else:
        return None, None
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=0 if arr.shape[0] < arr.shape[1] else 1)
    return arr, int(sr)


def _clean_audio(arr: np.ndarray, orig_sr: int, target_sr: int, min_sec: float = 1.2) -> np.ndarray | None:
    if arr.ndim > 1:
        arr = arr.mean(axis=0 if arr.shape[0] < arr.shape[1] else 1)
    trimmed, _ = librosa.effects.trim(arr, top_db=32)
    if len(trimmed) < int(min_sec * orig_sr):
        return None
    pad = min(int(0.1 * orig_sr), len(arr))
    trimmed = np.pad(trimmed, (pad, pad), mode="constant")
    peak = float(np.max(np.abs(trimmed)))
    if peak < 1e-4:
        return None
    norm = trimmed / peak * 0.891
    if orig_sr != target_sr:
        norm = librosa.resample(norm, orig_sr=orig_sr, target_sr=target_sr)
    return norm


def _clip_metrics(arr: np.ndarray, sr: int) -> tuple[float, float, float]:
    dur = len(arr) / float(sr)
    frame_len = max(1, int(sr * 0.025))
    n_frames = len(arr) // frame_len
    if n_frames < 10:
        return dur, 0.0, 0.0
    rms = np.sqrt(np.mean(arr[: n_frames * frame_len].reshape(n_frames, frame_len) ** 2, axis=1) + 1e-12)
    snr_db = float(20.0 * np.log10((np.percentile(rms, 90) + 1e-7) / (np.percentile(rms, 10) + 1e-7)))
    f0 = librosa.yin(arr, fmin=65, fmax=330, sr=sr)
    voiced = f0[(f0 > 70) & (f0 < 310)]
    f0_med = float(np.median(voiced)) if len(voiced) >= 5 else 0.0
    return dur, snr_db, f0_med


def _score_speaker_worker(args: tuple[str, int, list[Any]]) -> dict | None:
    spk, total_clips, raw_audios = args
    durs, snrs, f0s = [], [], []
    for aud in raw_audios:
        arr, sr = _decode_audio_cell(aud)
        if arr is None or sr is None or len(arr) < int(1.2 * sr):
            continue
        dur, snr, f0_med = _clip_metrics(arr, sr)
        durs.append(dur)
        snrs.append(snr)
        if f0_med > 0:
            f0s.append(f0_med)
    if len(f0s) < 5 or not durs:
        return None
    med_f0 = float(np.median(f0s))
    avg_dur = float(np.mean(durs))
    avg_snr = float(np.mean(snrs))
    est_min = round((total_clips * avg_dur) / 60.0, 2)
    if 170.0 <= med_f0 <= 265.0:
        gender = "female"
    elif 85.0 <= med_f0 <= 150.0:
        gender = "male"
    else:
        gender = "unknown"
    return {
        "speaker_id": f"tsc94__{spk}",
        "raw_spk": spk,
        "source": "tsc94",
        "total_clips": total_clips,
        "avg_dur_s": round(avg_dur, 2),
        "est_total_min": est_min,
        "median_f0_hz": round(med_f0, 1),
        "avg_snr_db": round(avg_snr, 1),
        "gender": gender,
    }


def _export_clip_worker(task: tuple[Any, str, str, int, float, str, bool, str, str]) -> dict | None:
    aud_obj, raw_txt, safe_spk, utt_idx, max_dur_sec, full_dir_s, is_pilot, pilot_dir_s, qwen_dir_s = task
    raw_txt = (raw_txt or "").strip()
    if not raw_txt:
        return None
    norm_txt = prepare_for_tts(raw_txt, dict_path=_WORKER_DICT_PATH, apply_suggest=True)
    if len(norm_txt) < 8:
        return None
    arr, sr = _decode_audio_cell(aud_obj)
    if arr is None or sr is None:
        return None
    y22 = _clean_audio(arr, sr, 22050)
    if y22 is None:
        return None
    dur = len(y22) / 22050.0
    if not (1.5 <= dur <= max_dur_sec):
        return None
    rel_wav = f"wavs/{safe_spk}/utt_{utt_idx:06d}.wav"
    sf.write(str(Path(full_dir_s) / rel_wav), y22, 22050)
    if is_pilot:
        sf.write(str(Path(pilot_dir_s) / rel_wav), y22, 22050)
    y24 = _clean_audio(arr, sr, 24000)
    has_qwen = False
    if y24 is not None:
        sf.write(str(Path(qwen_dir_s) / rel_wav), y24, 24000)
        has_qwen = True
    return {
        "rel_wav": rel_wav,
        "safe_spk": safe_spk,
        "norm_txt": norm_txt,
        "dur": dur,
        "is_pilot": is_pilot,
        "has_qwen": has_qwen,
    }


def _safe_name(spk_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in spk_id)


def _rank_tsc(candidates: list[dict], gender: str) -> list[dict]:
    pool = [c for c in candidates if c["gender"] == gender]
    pool.sort(
        key=lambda c: (
            c["avg_snr_db"] >= 18.0,
            c["est_total_min"] >= 18.0,
            round(c["est_total_min"], 1),
            c["avg_snr_db"],
        ),
        reverse=True,
    )
    return pool


def _fetch_alania_backup(
    raw_cache: Path, needed_f: int, needed_m: int, exclude_ids: set[str]
) -> tuple[list[dict], list[dict], list[Path]]:
    if needed_f <= 0 and needed_m <= 0:
        return [], [], []
    api = HfApi()
    files = [
        f
        for f in api.list_repo_files(ALANIA_REPO, repo_type="dataset")
        if f.startswith("cc-by/") and f.endswith(".parquet")
    ]
    files = sorted(files)[:6]
    ala_dir = raw_cache / "alania_ccby"
    ala_dir.mkdir(parents=True, exist_ok=True)
    local_parquets: list[Path] = []
    for rf in files:
        local_parquets.append(
            Path(hf_hub_download(ALANIA_REPO, rf, repo_type="dataset", local_dir=str(ala_dir)))
        )

    stats: dict[str, dict] = defaultdict(lambda: {"clips": 0, "sec": 0.0, "utmos": 0.0, "f0s": [], "gender": ""})
    for pf in local_parquets:
        tbl = pq.read_table(
            pf,
            columns=["voice_id", "gender", "channel_preset", "render_mode", "qc_cer", "qc_utmos", "qc_f0_median", "duration"],
        )
        cols = tbl.to_pydict()
        for i in range(tbl.num_rows):
            if cols["channel_preset"][i] != "clean" or cols["render_mode"][i] != "reference":
                continue
            cer = float(cols["qc_cer"][i] if cols["qc_cer"][i] is not None else 1.0)
            utmos = float(cols["qc_utmos"][i] if cols["qc_utmos"][i] is not None else 0.0)
            dur = float(cols["duration"][i] or 0.0)
            if cer <= 0.015 and utmos >= 3.5 and 1.5 <= dur <= 15.0:
                vid = str(cols["voice_id"][i] or "")
                g = str(cols["gender"][i] or "")
                if vid and g in ("female", "male"):
                    s = stats[vid]
                    s["gender"] = g
                    s["clips"] += 1
                    s["sec"] += dur
                    s["utmos"] += utmos
                    if cols["qc_f0_median"][i] is not None:
                        s["f0s"].append(float(cols["qc_f0_median"][i]))

    f_pool, m_pool = [], []
    for vid, s in stats.items():
        sid = f"alania__{vid}"
        if sid in exclude_ids:
            continue
        rec = {
            "speaker_id": sid,
            "raw_spk": vid,
            "source": "alania_ccby",
            "total_clips": s["clips"],
            "est_total_min": round(s["sec"] / 60.0, 2),
            "median_f0_hz": round(float(np.median(s["f0s"])), 1) if s["f0s"] else 0.0,
            "avg_snr_db": round(25.0 + s["utmos"] / max(1, s["clips"]), 1),
            "avg_utmos": round(s["utmos"] / max(1, s["clips"]), 3),
            "gender": s["gender"],
        }
        (f_pool if s["gender"] == "female" else m_pool).append(rec)
    f_pool.sort(key=lambda r: (r["est_total_min"], r["avg_utmos"]), reverse=True)
    m_pool.sort(key=lambda r: (r["est_total_min"], r["avg_utmos"]), reverse=True)
    return f_pool[: max(0, needed_f)], m_pool[: max(0, needed_m)], local_parquets


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast parallel local-Parquet curator (5F+5M)")
    parser.add_argument("--storage-root", type=Path, default=None)
    parser.add_argument("--work-root", type=Path, default=Path("/content/work"))
    parser.add_argument("--raw-cache", type=Path, default=Path("/content/hf_raw"))
    parser.add_argument("--target-sec", type=float, default=2700.0)
    parser.add_argument("--min-sec-per-speaker", type=float, default=900.0)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    storage_root = args.storage_root or (
        Path("/content/drive/MyDrive/astrovoice-train")
        if Path("/content/drive/MyDrive").exists()
        else Path("/content/astrovoice_storage")
    )
    storage_root.mkdir(parents=True, exist_ok=True)
    curation_dir = storage_root / "curation"
    datasets_dir = storage_root / "datasets"
    curation_dir.mkdir(parents=True, exist_ok=True)
    datasets_dir.mkdir(parents=True, exist_ok=True)

    guard = BudgetGuard(
        ledger_path=storage_root / "cu_ledger.json",
        run_name="curation_l4_fast",
        run_cu_cap=5.0,
        monthly_hard_cap=160.0,
    )
    guard.start()

    t_start = time.perf_counter()
    print("[1/5] Downloading Antalia metadata/WAVs & TSC94 Parquet shards in parallel...")
    ant_raw = args.raw_cache / "antalia"
    tsc_raw = args.raw_cache / "tsc94"
    ant_raw.mkdir(parents=True, exist_ok=True)
    ant_meta_path = Path(hf_hub_download(ANTALIA_REPO, "metadata.jsonl", repo_type="dataset", local_dir=str(ant_raw)))
    ant_p1, ant_p2 = [], []
    for line in ant_meta_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = float(r.get("duration_seconds") or 0.0)
        qa = str(r.get("audio_qa_status") or "")
        if 1.5 <= d <= 15.0 and qa == "passed":
            ant_p1.append((0 if qa == "passed" else 1, d, r))
        elif 1.5 <= d <= 18.0:
            ant_p2.append((0 if qa == "passed" else 1, d, r))
    ant_p2.sort(key=lambda x: (x[0], x[1]))
    ant_selected_rows: list[dict] = []
    ant_sel_sec = 0.0
    for _, d, r in ant_p1 + ant_p2:
        ant_selected_rows.append(r)
        ant_sel_sec += d
        if ant_sel_sec >= args.target_sec * 1.2:
            break
    snapshot_download(
        ANTALIA_REPO,
        repo_type="dataset",
        allow_patterns=[r["file_name"] for r in ant_selected_rows],
        local_dir=str(ant_raw),
        max_workers=4,
    )
    if tsc_raw.exists():
        for inc in tsc_raw.rglob("*.incomplete"):
            inc.unlink(missing_ok=True)
    try:
        snapshot_download(
            TSC94_REPO,
            repo_type="dataset",
            allow_patterns=["*.parquet", "**/*.parquet"],
            local_dir=str(tsc_raw),
            max_workers=2,
        )
    except Exception as exc:
        cached_cnt = len(list(tsc_raw.rglob("*.parquet"))) if tsc_raw.exists() else 0
        if cached_cnt >= 30:
            print(f"WARN: tsc94 snapshot_download partial/timeout ({type(exc).__name__}: {exc}); continuing with {cached_cnt} cached shards.")
        else:
            raise
    guard.checkpoint("parquet_downloaded")

    tsc_files = sorted(tsc_raw.rglob("*.parquet"))
    assert ant_selected_rows and tsc_files, f"Missing data: ant={len(ant_selected_rows)}, tsc={len(tsc_files)}"
    print(f"Downloaded: antalia_wavs={len(ant_selected_rows)} ({ant_sel_sec/60:.1f}m), tsc94_shards={len(tsc_files)} ({time.perf_counter() - t_start:.1f}s)")

    # 2) Full TSC94 speaker count scan (metadata only)
    print("[2/5] Scanning all TSC94 shards for speaker clip counts...")
    tsc_counts: Counter[str] = Counter()
    for pf in tsc_files:
        tbl = pq.read_table(pf, columns=["source"])
        for val in tbl["source"].to_pylist():
            tsc_counts[str(val or "spk0")] += 1

    top40_spks = [s for s, _ in tsc_counts.most_common(40)]
    top40_set = set(top40_spks)
    samples_by_spk: dict[str, list[Any]] = defaultdict(list)
    for pf in tsc_files:
        if all(len(samples_by_spk[s]) >= 15 for s in top40_spks):
            break
        tbl = pq.read_table(pf, columns=["source", "audio"])
        srcs = tbl["source"].to_pylist()
        auds = tbl["audio"]
        for i, raw_s in enumerate(srcs):
            s = str(raw_s or "spk0")
            if s in top40_set and len(samples_by_spk[s]) < 15:
                samples_by_spk[s].append(auds[i].as_py())

    scored_tsc: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(s, tsc_counts[s], samples_by_spk[s]) for s in top40_spks]
        for res in pool.map(_score_speaker_worker, jobs):
            if res is not None:
                scored_tsc.append(res)

    tsc_f_ranked = _rank_tsc(scored_tsc, "female")
    tsc_m_ranked = _rank_tsc(scored_tsc, "male")
    print(f"TSC94 top female candidates: {tsc_f_ranked[:6]}")
    print(f"TSC94 top male candidates:   {tsc_m_ranked[:7]}")

    # 3) Select 5F + 5M (F1=Antalia human studio, F2..F5 & M1..M5=TSC94 >=18m >=18dB, backup Alania)
    ant_f1 = {
        "speaker_id": "antalia__vd-speaker-e4440f86f3f6808056e3",
        "raw_spk": "vd-speaker-e4440f86f3f6808056e3",
        "source": "antalia",
        "total_clips": 1073,
        "est_total_min": 46.01,
        "median_f0_hz": 205.0,
        "avg_snr_db": 35.0,
        "gender": "female",
    }
    qualified_f = [c for c in tsc_f_ranked if c["est_total_min"] >= 18.0 and c["avg_snr_db"] >= 18.0]
    qualified_m = [c for c in tsc_m_ranked if c["est_total_min"] >= 18.0 and c["avg_snr_db"] >= 18.0]
    # Fallback to relaxed SNR>=15.5 within tsc94 before synthetic if still plenty of duration
    if len(qualified_f) < 4:
        seen = {c["speaker_id"] for c in qualified_f}
        qualified_f += [c for c in tsc_f_ranked if c["speaker_id"] not in seen and c["est_total_min"] >= 18.0 and c["avg_snr_db"] >= 15.5]
    if len(qualified_m) < 5:
        seen = {c["speaker_id"] for c in qualified_m}
        qualified_m += [c for c in tsc_m_ranked if c["speaker_id"] not in seen and c["est_total_min"] >= 18.0 and c["avg_snr_db"] >= 15.5]

    sel_f_meta = [ant_f1] + qualified_f[:4]
    sel_m_meta = sorted(qualified_m, key=lambda c: (c["est_total_min"] >= 25.0, c["avg_snr_db"]), reverse=True)[:5]

    need_f = max(0, 5 - len(sel_f_meta))
    need_m = max(0, 5 - len(sel_m_meta))
    alania_parquets: list[Path] = []
    if need_f > 0 or need_m > 0:
        print(f"[3/5] Fetching Alania CC-BY backup shards (need F={need_f}, M={need_m})...")
        ala_f, ala_m, alania_parquets = _fetch_alania_backup(
            args.raw_cache, need_f, need_m, {c["speaker_id"] for c in sel_f_meta + sel_m_meta}
        )
        sel_f_meta += ala_f
        sel_m_meta += ala_m

    assert len(sel_f_meta) == 5 and len(sel_m_meta) == 5, f"Could not reach 5F+5M: F={len(sel_f_meta)}, M={len(sel_m_meta)}"
    pilot_f = sel_f_meta[0]["speaker_id"]
    pilot_m = sel_m_meta[0]["speaker_id"]
    selected_map = {c["speaker_id"]: c for c in sel_f_meta + sel_m_meta}
    wanted_set = set(selected_map)
    pilot_set = {pilot_f, pilot_m}
    print("Selected 5F:", [c["speaker_id"] for c in sel_f_meta])
    print("Selected 5M:", [c["speaker_id"] for c in sel_m_meta], "| Pilot:", pilot_f, "&", pilot_m)

    # 4) Parallel WAV normalization & export
    print("[4/5] Exporting 22.05k Piper + 24k Qwen3 WAVs in parallel...")
    full_dir = args.work_root / "full_5f5m"
    pilot_dir = args.work_root / "pilot_1f1m"
    qwen_dir = args.work_root / "qwen_data"
    for base in (full_dir, pilot_dir, qwen_dir):
        if base.exists():
            shutil.rmtree(base)
    for d in (full_dir / "wavs", pilot_dir / "wavs", qwen_dir / "wavs", qwen_dir / "refs"):
        d.mkdir(parents=True, exist_ok=True)
    for sid in wanted_set:
        safe = _safe_name(sid)
        (full_dir / "wavs" / safe).mkdir(parents=True, exist_ok=True)
        (qwen_dir / "wavs" / safe).mkdir(parents=True, exist_ok=True)
        if sid in pilot_set:
            (pilot_dir / "wavs" / safe).mkdir(parents=True, exist_ok=True)

    dur_by_safe: dict[str, float] = {_safe_name(s): 0.0 for s in wanted_set}
    clips_by_safe: dict[str, int] = {_safe_name(s): 0 for s in wanted_set}
    rows_full, rows_pilot, rows_qwen = [], [], []
    best_ref: dict[str, dict] = {}
    sample_wavs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    utt_counter = 0

    def process_batch(tasks: list[tuple], pool: ProcessPoolExecutor) -> None:
        if not tasks:
            return
        for res in pool.map(_export_clip_worker, tasks, chunksize=8):
            if res is None:
                continue
            safe = res["safe_spk"]
            if dur_by_safe[safe] >= args.target_sec:
                # clean unused wav if overshoot large? keep slight overshoot for cleanliness
                pass
            dur_by_safe[safe] += res["dur"]
            clips_by_safe[safe] += 1
            rows_full.append((res["rel_wav"], safe, res["norm_txt"]))
            if res["is_pilot"]:
                rows_pilot.append((res["rel_wav"], safe, res["norm_txt"]))
            if res["has_qwen"]:
                rows_qwen.append({"audio": res["rel_wav"], "speaker": safe, "text": res["norm_txt"]})
                d = res["dur"]
                is_ideal = 6.0 <= d <= 9.0
                if is_ideal or (4.0 <= d <= 11.0):
                    dist = abs(d - 7.5)
                    prev = best_ref.get(safe)
                    if prev is None or (is_ideal and not prev["ideal"]) or (is_ideal == prev["ideal"] and dist < prev["dist"]):
                        best_ref[safe] = {"rel_wav": res["rel_wav"], "txt": res["norm_txt"], "dur": round(d, 2), "ideal": is_ideal, "dist": dist}
            if len(sample_wavs[safe]) < 3:
                sample_wavs[safe].append((res["rel_wav"], res["norm_txt"]))

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init, initargs=(str(DEFAULT_DICT),)) as pool:
        # 4A) Antalia export (selected passed <=15s + <=18s fallback WAVs)
        ant_safe = _safe_name(ant_f1["speaker_id"])
        ant_tasks = []
        for r in ant_selected_rows:
            d = float(r.get("duration_seconds") or 0.0)
            txt = str(r.get("normalized_transcript") or r.get("transcript") or "").strip()
            mdur = 15.0 if d <= 15.0 else 18.0
            wav_p = ant_raw / r["file_name"]
            utt_counter += 1
            ant_tasks.append(({"path": str(wav_p)}, txt, ant_safe, utt_counter, mdur, str(full_dir), True, str(pilot_dir), str(qwen_dir)))
        for off in range(0, len(ant_tasks), 40):
            if dur_by_safe[ant_safe] >= args.target_sec:
                break
            process_batch(ant_tasks[off : off + 40], pool)

        # 4B) TSC94 export shard-by-shard
        tsc_wanted_raw = {c["raw_spk"]: c["speaker_id"] for c in sel_f_meta + sel_m_meta if c["source"] == "tsc94"}
        for pf in tsc_files:
            if all(dur_by_safe[_safe_name(sid)] >= args.target_sec for sid in tsc_wanted_raw.values()):
                break
            tbl = pq.read_table(pf, columns=["source", "text", "audio"])
            srcs = tbl["source"].to_pylist()
            txts = tbl["text"].to_pylist()
            auds = tbl["audio"]
            shard_tasks = []
            for i, raw_s in enumerate(srcs):
                raw_s = str(raw_s or "")
                sid = tsc_wanted_raw.get(raw_s)
                if not sid:
                    continue
                safe = _safe_name(sid)
                if dur_by_safe[safe] >= args.target_sec:
                    continue
                utt_counter += 1
                shard_tasks.append((auds[i].as_py(), str(txts[i] or ""), safe, utt_counter, 15.0, str(full_dir), sid in pilot_set, str(pilot_dir), str(qwen_dir)))
            process_batch(shard_tasks, pool)

        # 4C) Optional Alania CC-BY backup export
        ala_wanted_raw = {c["raw_spk"]: c["speaker_id"] for c in sel_f_meta + sel_m_meta if c["source"] == "alania_ccby"}
        for pf in alania_parquets:
            if not ala_wanted_raw or all(dur_by_safe[_safe_name(sid)] >= args.target_sec for sid in ala_wanted_raw.values()):
                break
            tbl = pq.read_table(pf, columns=["voice_id", "text_spoken", "text", "audio", "channel_preset", "render_mode", "qc_cer"])
            vids = tbl["voice_id"].to_pylist()
            tsp = tbl["text_spoken"].to_pylist()
            traw = tbl["text"].to_pylist()
            chp = tbl["channel_preset"].to_pylist()
            rm = tbl["render_mode"].to_pylist()
            cer_col = tbl["qc_cer"].to_pylist()
            auds = tbl["audio"]
            shard_tasks = []
            for i, vid in enumerate(vids):
                sid = ala_wanted_raw.get(str(vid or ""))
                if not sid:
                    continue
                if chp[i] != "clean" or rm[i] != "reference" or (cer_col[i] is not None and float(cer_col[i]) > 0.015):
                    continue
                safe = _safe_name(sid)
                if dur_by_safe[safe] >= args.target_sec:
                    continue
                utt_counter += 1
                shard_tasks.append((auds[i].as_py(), str(tsp[i] or traw[i] or ""), safe, utt_counter, 15.0, str(full_dir), sid in pilot_set, str(pilot_dir), str(qwen_dir)))
            process_batch(shard_tasks, pool)

    # Copy selected ref clips into qwen_data/refs/
    for sid in wanted_set:
        safe = _safe_name(sid)
        assert safe in best_ref, f"No 4-11s reference clip found for {sid}"
        ref_info = best_ref[safe]
        shutil.copy2(qwen_dir / ref_info["rel_wav"], qwen_dir / "refs" / f"{safe}.wav")
        (qwen_dir / "refs" / f"{safe}.txt").write_text(ref_info["txt"], encoding="utf-8")

    def _write_csv(path: Path, rows: list[tuple[str, str, str]]) -> None:
        with open(path, "w", encoding="utf-8", newline="") as f:
            for rel, spk, txt in rows:
                f.write(f"{rel}|{spk}|{txt.replace('|', ' ')}\n")

    _write_csv(full_dir / "metadata.csv", rows_full)
    _write_csv(pilot_dir / "metadata.csv", rows_pilot)
    with open(qwen_dir / "qwen3_train_raw.jsonl", "w", encoding="utf-8") as f:
        for r in rows_qwen:
            f.write(json.dumps({**r, "ref_audio": f"refs/{r['speaker']}.wav"}, ensure_ascii=False) + "\n")

    # Save curation HTML + JSON metadata
    samples_dir = curation_dir / "samples"
    cards = []
    for c in sel_f_meta + sel_m_meta:
        safe = _safe_name(c["speaker_id"])
        sdir = samples_dir / safe
        sdir.mkdir(parents=True, exist_ok=True)
        tags = []
        for idx_s, (rel_w, txt_s) in enumerate(sample_wavs[safe], 1):
            wname = f"sample_{idx_s}.wav"
            shutil.copy2(full_dir / rel_w, sdir / wname)
            tags.append(f'<div><small>{html_lib.escape(txt_s[:140])}</small><br><audio controls preload="none" src="samples/{safe}/{wname}"></audio></div>')
        c["exported_clips"] = clips_by_safe[safe]
        c["exported_min"] = round(dur_by_safe[safe] / 60.0, 2)
        c["ref_dur_s"] = best_ref[safe]["dur"]
        cards.append(f'<div class="card"><h3>{html_lib.escape(c["speaker_id"])} ({c["gender"]} · {c["exported_min"]} dk · F0={c["median_f0_hz"]} Hz · SNR={c["avg_snr_db"]} dB)</h3>{"".join(tags)}</div>')

    (curation_dir / "speaker_candidates.html").write_text(
        "<!doctype html><html lang='tr'><head><meta charset='utf-8'><title>Secilen 5F+5M Sesler</title>"
        "<style>body{font-family:sans-serif;background:#111;color:#eee;padding:20px}.card{background:#1b1e26;padding:12px;margin:10px 0;border-radius:8px}audio{width:100%;height:34px}</style>"
        "</head><body><h1>5 Kiz + 5 Erkek Secilen Sesler</h1>" + "".join(cards) + "</body></html>",
        encoding="utf-8",
    )
    selected_json = {
        "female": [c["speaker_id"] for c in sel_f_meta],
        "male": [c["speaker_id"] for c in sel_m_meta],
        "pilot_female": pilot_f,
        "pilot_male": pilot_m,
    }
    (curation_dir / "selected_speakers.json").write_text(json.dumps(selected_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5) Archive tar.gz backups & cleanup raw cache
    print("[5/5] Archiving datasets & validating assertions...")
    archive_sizes_mb = {}
    for folder, tgz_name in [(pilot_dir, "pilot_1f1m.tar.gz"), (full_dir, "full_5f5m.tar.gz"), (qwen_dir, "refs_and_qwen.tar.gz")]:
        out_tgz = datasets_dir / tgz_name
        with tarfile.open(out_tgz, "w:gz") as tar:
            tar.add(folder, arcname=".")
        archive_sizes_mb[tgz_name] = round(out_tgz.stat().st_size / (1024 * 1024), 2)

    shutil.rmtree(args.raw_cache, ignore_errors=True)

    # Strict assertions
    assert len(sel_f_meta) == 5 and len(sel_m_meta) == 5
    pilot_spks = {r[1] for r in rows_pilot}
    full_spks = {r[1] for r in rows_full}
    assert len(pilot_spks) == 2, f"Expected 2 pilot speakers, got {len(pilot_spks)}"
    assert len(full_spks) == 10, f"Expected 10 full speakers, got {len(full_spks)}"
    for sid in wanted_set:
        safe = _safe_name(sid)
        assert dur_by_safe[safe] >= args.min_sec_per_speaker, f"{sid} below min duration: {dur_by_safe[safe]:.1f}s < {args.min_sec_per_speaker}s"
    ref_wavs = list((qwen_dir / "refs").glob("*.wav"))
    ref_txts = list((qwen_dir / "refs").glob("*.txt"))
    assert len(ref_wavs) == 10 and len(ref_txts) == 10
    for rw in ref_wavs:
        info = sf.info(str(rw))
        assert rw.stat().st_size > 0 and 4.0 <= info.duration <= 11.0, f"Bad ref clip {rw}: {info.duration}s"
    for name, mb in archive_sizes_mb.items():
        assert mb > 0, f"Empty archive: {name}"

    ck = guard.checkpoint("curation_complete")
    report = {
        "storage_root": str(storage_root),
        "work_root": str(args.work_root),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "selected_female": sel_f_meta,
        "selected_male": sel_m_meta,
        "pilot_speakers": [pilot_f, pilot_m],
        "totals": {
            "pilot_clips": len(rows_pilot),
            "full_clips": len(rows_full),
            "qwen_clips": len(rows_qwen),
            "total_hours": round(sum(dur_by_safe.values()) / 3600.0, 2),
        },
        "archive_sizes_mb": archive_sizes_mb,
        "cu_checkpoint": ck,
    }
    (curation_dir / "curation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("CURATE_FAST_DONE")


if __name__ == "__main__":
    main()
