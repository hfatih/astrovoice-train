"""Standalone AstroVoice tests (no dependency on sibling astrovoice-studio, news.json, or MCP config)."""
from __future__ import annotations

import json
import py_compile
import re
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from budget_guard import BudgetGuard  # noqa: E402
from eval_tts_quality import evaluate_directory  # noqa: E402
from normalize_for_tts import ENGINE_NAME, prepare_for_tts, raw_normalize  # noqa: E402


def test_normalizer_v2_audit_cases() -> None:
    assert raw_normalize("1.234,50 TL")["engine"] == ENGINE_NAME
    assert prepare_for_tts("1.234,50 TL") == "bin iki yüz otuz dört lira elli kuruş"
    assert prepare_for_tts("1000000000000000000 yıldız") == "bir kentilyon yıldız"

    inv = raw_normalize("31.02.2026 tarihinde")
    assert "31.02.2026" in inv["spoken"]
    assert any("invalid_date:31.02.2026" in w for w in inv["warnings"])

    assert prepare_for_tts("TOI-561") == prepare_for_tts("TOI 561") == "te o i beş yüz altmış bir"
    assert prepare_for_tts("TIC 00412") == "te i ce sıfır sıfır dört bir iki"
    assert prepare_for_tts("MACS J0454.1-0300") == "MACS je sıfır dört beş dört nokta bir sıfır üç sıfır sıfır"

    assert prepare_for_tts("JWST'nin keşfi", apply_suggest=True) == "Ceyms Veb Uzay Teleskobu'nun keşfi"
    assert prepare_for_tts("14.30 saati") == "on dört otuz saati"
    assert prepare_for_tts("saat 14.30") == "saat on dört otuz"
    assert prepare_for_tts("161.000, 1.000 ve 15.000'i") == "yüz altmış bir bin, bin ve on beş bin'i"
    assert prepare_for_tts("3. görev ve 21. yüzyıl") == "üçüncü görev ve yirmi birinci yüzyıl"
    assert prepare_for_tts("Artemis III ve Voyager II", apply_suggest=True) == "Artemis üç ve Voyıcır iki"
    assert prepare_for_tts("67.4 km/s/Mpc ve 4.5 keV") == (
        "altmış yedi virgül dört kilometre bölü saniye bölü megaparsek ve dört virgül beş kiloelektronvolt"
    )

    # Idempotency & human transcript mode preservation
    for sample in (
        "JWST'nin keşfi",
        "1.234,50 TL",
        "TOI-561 sistemi",
        "MACS J0454.1-0300 kümesi",
        "Artemis III fırlatıldı.",
    ):
        once = prepare_for_tts(sample, apply_suggest=True)
        twice = prepare_for_tts(once, apply_suggest=True)
        assert once == twice, f"Not idempotent: {sample} -> {once} -> {twice}"

    assert prepare_for_tts("JWST 161.000 km uzakta.", mode="transcript") == "JWST 161.000 km uzakta."


def test_astronews_250_sentences_clean() -> None:
    p = ROOT / "astro_lexicon" / "astronews_train_sentences_tr.json"
    assert p.exists()
    items = json.loads(p.read_text(encoding="utf-8"))
    assert len(items) == 250
    for item in items:
        spoken = item["spoken_text"]
        assert spoken and len(spoken) >= 20
        assert not re.search(r"\b[1-9]\d{0,2}(?:\.\d{3})+\b", spoken), item
        if "MACS J0454.1-0300" in item["raw_text"]:
            assert "sıfır dört beş dört" in spoken and "sıfır üç sıfır sıfır" in spoken


def test_budget_guard_live_and_corrupt_ledger(tmp_path: Path) -> None:
    now = [1000.0]
    ledger = tmp_path / "cu_ledger.json"
    guard = BudgetGuard(ledger, "live_test", run_cu_cap=4.8, monthly_hard_cap=50.0, gpu_key="L4", time_fn=lambda: now[0])
    guard.start()
    assert not guard.should_stop()
    # 61 minutes pass without calling checkpoint(): should_stop() must still detect live burn!
    now[0] += 3660.0
    assert guard.should_stop()

    bad = tmp_path / "bad_ledger.json"
    bad.write_text("{corrupt json", encoding="utf-8")
    g_bad = BudgetGuard(bad, "corrupt", run_cu_cap=2.0, gpu_key="L4", time_fn=lambda: 1234.0)
    with pytest.raises(RuntimeError):
        g_bad.start()
    assert (tmp_path / "bad_ledger.json.corrupt.1234").exists()


def test_eval_quality_micro_macro_hints_and_empty_audio(tmp_path: Path) -> None:
    eval_p = ROOT / "astro_lexicon" / "eval_sentences_tr.json"
    wav_dir = tmp_path / "wavs" / "spk_test"
    wav_dir.mkdir(parents=True)
    # 1) Create silent/empty clip (peak 0 -> flagged failed_clips=1)
    with wave.open(str(wav_dir / "tr_01.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(b"\x00\x00" * 2205)

    summary = evaluate_directory(wav_dir.parent, eval_p, tmp_path / "rep.html", skip_whisper=True, skip_utmos=True)
    assert summary["count"] == 1
    assert summary["failed_clips"] == 1
    assert summary["status"] == "WARNING_AUDIO_FAILURES"
    assert "spk_test" in summary["by_speaker"]
    assert "genel_turkce_fonetik" in summary["by_category"]

    empty_summary = evaluate_directory(tmp_path / "missing_dir", eval_p, tmp_path / "empty.html", skip_whisper=True, skip_utmos=True)
    assert empty_summary["count"] == 0
    assert empty_summary["status"] == "FAILED_EMPTY"


def test_notebooks_and_scripts_audit_contracts() -> None:
    nb2 = "".join(
        line
        for cell in json.loads((ROOT / "notebooks" / "02_piper_pilot_1f1m.ipynb").read_text(encoding="utf-8"))["cells"]
        for line in cell.get("source", [])
    )
    nb3 = "".join(
        line
        for cell in json.loads((ROOT / "notebooks" / "03_piper_full_5f5m.ipynb").read_text(encoding="utf-8"))["cells"]
        for line in cell.get("source", [])
    )
    nb4 = "".join(
        line
        for cell in json.loads((ROOT / "notebooks" / "04_qwen3_tts_tr_gpu.ipynb").read_text(encoding="utf-8"))["cells"]
        for line in cell.get("source", [])
    )
    assert '"--model.num_speakers", "2"' in nb2
    assert '"--trainer.precision", str(PRECISION)' in nb2
    assert '"--model.num_speakers", "10"' in nb3
    assert '"--trainer.precision", str(PRECISION)' in nb3
    assert "Eval setine fallback yapilmaz" in nb4

    for rel in (
        "scripts/prepare_splits_and_audit.py",
        "scripts/run_qwen_4ab.py",
        "scripts/train_piper_pipeline.py",
        "scripts/train_qwen_sft.py",
        "scripts/infer_local_gpu.py",
    ):
        py_compile.compile(str(ROOT / rel), doraise=True)


def _write_dummy_wav(path: Path, sr: int, sec: float = 0.8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = int(sr * sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x10" * nframes)


def test_prepare_splits_and_audit_disjoint(tmp_path: Path) -> None:
    from prepare_splits_and_audit import build_splits_and_audit, collect_env_inventory

    storage_root = tmp_path / "storage"
    work_root = tmp_path / "work"

    # Synthetic 22050 Hz Piper datasets (2 speakers pilot, 10 speakers full)
    pilot_rows = []
    for spk in ("spk_f1", "spk_m1"):
        for i in range(8):
            rel = f"wavs/{spk}_{i:02d}.wav"
            _write_dummy_wav(work_root / "pilot_1f1m" / rel, 22050)
            pilot_rows.append(f"{rel}|{spk}|Merhaba uzay {i}")
    (work_root / "pilot_1f1m" / "metadata.csv").write_text("\n".join(pilot_rows) + "\n", encoding="utf-8")

    full_speakers = [f"spk_{i:02d}" for i in range(10)]
    full_rows = []
    qwen_lines = []
    for spk in full_speakers:
        ref_rel = f"refs/{spk}.wav"
        _write_dummy_wav(work_root / "qwen_data" / ref_rel, 24000, sec=1.2)
        for i in range(8):
            rel22 = f"wavs/{spk}_{i:02d}.wav"
            _write_dummy_wav(work_root / "full_5f5m" / rel22, 22050)
            full_rows.append(f"{rel22}|{spk}|Evren testi {i}")

            rel24 = f"wavs/{spk}_{i:02d}.wav"
            _write_dummy_wav(work_root / "qwen_data" / rel24, 24000)
            qwen_lines.append(
                json.dumps({"audio": rel24, "text": f"Uzay testi {i}", "speaker": spk, "ref_audio": ref_rel}, ensure_ascii=False)
            )
    (work_root / "full_5f5m" / "metadata.csv").write_text("\n".join(full_rows) + "\n", encoding="utf-8")
    (work_root / "qwen_data" / "qwen3_train_raw.jsonl").write_text("\n".join(qwen_lines) + "\n", encoding="utf-8")

    env = collect_env_inventory(ROOT, work_root)
    assert env["python_version"] and env["disk_free_gb"] > 0

    rep = build_splits_and_audit(storage_root, work_root, seed=42, val_ratio=0.1)
    assert rep["pilot"]["speaker_count"] == 2
    assert rep["full"]["speaker_count"] == 10
    assert rep["qwen"]["speaker_count"] == 10

    for prefix in ("pilot", "full"):
        t_lines = (work_root / "manifests" / f"{prefix}_train.csv").read_text(encoding="utf-8").splitlines()
        v_lines = (work_root / "manifests" / f"{prefix}_val.csv").read_text(encoding="utf-8").splitlines()
        t_rels = {l.split("|")[0] for l in t_lines if l}
        v_rels = {l.split("|")[0] for l in v_lines if l}
        assert t_rels and v_rels and not (t_rels & v_rels)

    qt = {json.loads(l)["audio"] for l in (work_root / "manifests" / "qwen_train.jsonl").read_text(encoding="utf-8").splitlines() if l}
    qv = {json.loads(l)["audio"] for l in (work_root / "manifests" / "qwen_val.jsonl").read_text(encoding="utf-8").splitlines() if l}
    assert qt and qv and not (qt & qv)

    w_map = work_root / "manifests" / "speaker_map.json"
    s_map = storage_root / "manifests" / "speaker_map.json"
    assert w_map.exists() and s_map.exists()
    assert json.loads(w_map.read_text(encoding="utf-8")) == {spk: i for i, spk in enumerate(sorted(full_speakers))}
    assert w_map.read_text(encoding="utf-8") == s_map.read_text(encoding="utf-8")


def test_load_audio_16k_mono(tmp_path: Path) -> None:
    from eval_tts_quality import _load_audio_16k_mono

    wav_p = tmp_path / "sample_22k.wav"
    _write_dummy_wav(wav_p, 22050, sec=1.0)
    out = _load_audio_16k_mono(wav_p)
    try:
        import numpy as np
        import soundfile  # noqa: F401

        assert isinstance(out, np.ndarray)
        assert out.ndim == 1 and out.dtype == np.float32
        assert 15000 <= len(out) <= 17000
    except ImportError:
        assert isinstance(out, str)


def test_qwen_sft_multi_ref_collate_variable_lengths() -> None:
    import ast
    import numpy as np

    src = (ROOT / "scripts" / "train_qwen_sft.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_multi_ref_collate")
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict[str, object] = {"Any": object}
    exec(compile(mod, str(ROOT / "scripts" / "train_qwen_sft.py"), "exec"), ns)
    collate = ns["_multi_ref_collate"]  # type: ignore[assignment]

    seen_shapes: list[tuple[int, ...]] = []

    def fake_base_collate(items):
        for it in items:
            seen_shapes.append(tuple(it["ref_mel"].shape))
        return {"ref_mels": np.concatenate([it["ref_mel"] for it in items], axis=0), "dummy": len(items)}

    batch = [
        {"ref_mel": np.zeros((1, 703, 128), dtype=np.float32), "id": 0},
        {"ref_mel": np.ones((1, 708, 128), dtype=np.float32), "id": 1},
    ]
    out = collate(batch, base_collate=fake_base_collate)
    assert seen_shapes == [(1, 1, 128), (1, 1, 128)]
    assert isinstance(out["ref_mels"], list)
    assert [tuple(r.shape) for r in out["ref_mels"]] == [(1, 703, 128), (1, 708, 128)]

    single = collate([{"ref_mel": np.zeros((1, 705, 128), dtype=np.float32), "id": 2}], base_collate=fake_base_collate)
    assert isinstance(single["ref_mels"], np.ndarray) and tuple(single["ref_mels"].shape) == (1, 705, 128)
    assert "text_projection" in src and "isinstance(ref_mels_raw, list)" in src


