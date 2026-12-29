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


def test_qwen_sft_single_shift_loss_and_cli_flags() -> None:
    import ast
    from contextlib import nullcontext
    from types import SimpleNamespace
    import numpy as np

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)
        @property
        def shape(self): return self.arr.shape
        @property
        def dtype(self): return self.arr.dtype
        @property
        def device(self): return "cpu"
        def to(self, *args, **kwargs): return self
        def detach(self): return self
        def float(self): return _FakeTensor(self.arr.astype(np.float32))
        def unsqueeze(self, dim: int): return _FakeTensor(np.expand_dims(self.arr, axis=dim))
        def reshape(self, *shape): return _FakeTensor(self.arr.reshape(*shape))
        def item(self) -> float: return float(self.arr)
        def __getitem__(self, idx):
            norm = tuple(i.arr if isinstance(i, _FakeTensor) else i for i in idx) if isinstance(idx, tuple) else (idx.arr if isinstance(idx, _FakeTensor) else idx)
            return _FakeTensor(self.arr[norm])
        def __add__(self, other): return _FakeTensor(self.arr + (other.arr if isinstance(other, _FakeTensor) else other))
        __radd__ = __add__
        def __mul__(self, other): return _FakeTensor(self.arr * (other.arr if isinstance(other, _FakeTensor) else other))
        __rmul__ = __mul__
        def __setitem__(self, idx, val):
            norm = tuple(i.arr if isinstance(i, _FakeTensor) else i for i in idx) if isinstance(idx, tuple) else idx
            self.arr[norm] = val.arr if isinstance(val, _FakeTensor) else val

    def _np_ce(logits_t: _FakeTensor, targets_t: _FakeTensor, ignore_index: int = -100) -> _FakeTensor:
        lg = logits_t.arr.astype(np.float64)
        tg = targets_t.arr.astype(np.int64)
        mask = tg != ignore_index
        lg, tg = lg[mask], tg[mask]
        lg = lg - np.max(lg, axis=-1, keepdims=True)
        logsumexp = np.log(np.sum(np.exp(lg), axis=-1))
        nll = logsumexp - lg[np.arange(len(tg)), tg]
        return _FakeTensor(np.array(np.mean(nll), dtype=np.float32))

    fake_torch = SimpleNamespace(
        float32=np.float32,
        no_grad=nullcontext,
        cat=lambda seq, dim=0: _FakeTensor(np.concatenate([x.arr for x in seq], axis=dim)),
    )
    fake_F = SimpleNamespace(cross_entropy=_np_ce)

    src = (ROOT / "scripts" / "train_qwen_sft.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_compute_step_loss")
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict[str, object] = {"Any": object, "torch": fake_torch, "F": fake_F}
    exec(compile(mod, str(ROOT / "scripts" / "train_qwen_sft.py"), "exec"), ns)
    compute_loss = ns["_compute_step_loss"]  # type: ignore[assignment]

    B, T, V, H = 1, 12, 8, 4
    logits_arr = np.full((B, T, V), -10.0, dtype=np.float32)
    hidden_arr = np.arange(B * T * H, dtype=np.float32).reshape(B, T, H)
    labels_arr = np.full((B, T), -100, dtype=np.int64)
    labels_arr[0, 9] = 3
    labels_arr[0, 10] = 5
    labels_arr[0, 11] = 2  # EOS target predicted from logits[0, 10]
    mask_arr = np.zeros((B, T), dtype=bool)
    mask_arr[0, 9:11] = True

    # Force strong positive logits on exact single-shift targets logits[k] -> labels[k+1]
    logits_arr[0, 8, 3] = 10.0
    logits_arr[0, 9, 5] = 10.0
    logits_arr[0, 10, 2] = 10.0

    codec_arr = np.zeros((B, T, 16), dtype=np.int64)
    codec_arr[0, 9, 1:] = 1
    codec_arr[0, 10, 1:] = 4

    seen_calls: dict[str, object] = {}

    class DummyEmb:
        def __call__(self, x):
            return _FakeTensor(np.zeros((*x.shape, H), dtype=np.float32))

    class DummyTalker:
        def __init__(self):
            self.model = SimpleNamespace(text_embedding=DummyEmb(), codec_embedding=DummyEmb())
            self.code_predictor = SimpleNamespace(get_input_embeddings=lambda: [DummyEmb() for _ in range(15)])
            self.text_projection = lambda x: x

        def __call__(self, inputs_embeds=None, attention_mask=None, labels=None, output_hidden_states=False):
            seen_calls["talker_len"] = inputs_embeds.shape[1]
            seen_calls["labels_passed"] = labels is not None
            return SimpleNamespace(logits=_FakeTensor(logits_arr), hidden_states=((_FakeTensor(hidden_arr),), None))

        def forward_sub_talker_finetune(self, cids, h_sel):
            seen_calls["sub_h"] = h_sel.arr.copy()
            seen_calls["sub_cids"] = cids.arr.copy()
            sub_lg = np.full((cids.shape[0], 15, V), -10.0, dtype=np.float32)
            sub_lg[0, :, 1] = 10.0
            sub_lg[1, :, 4] = 10.0
            return _FakeTensor(sub_lg), _FakeTensor(np.array(999.0))

    talker = DummyTalker()
    qmodel = SimpleNamespace(
        dtype=np.float32,
        speaker_encoder=lambda rm: _FakeTensor(np.zeros((1, H), dtype=np.float32)),
        talker=talker,
        parameters=lambda: iter([_FakeTensor(np.zeros(1))]),
    )
    batch = {
        "input_ids": _FakeTensor(np.zeros((B, T, 2), dtype=np.int64)),
        "codec_ids": _FakeTensor(codec_arr),
        "ref_mels": _FakeTensor(np.zeros((1, 4, 128), dtype=np.float32)),
        "text_embedding_mask": _FakeTensor(np.ones((B, T, 1), dtype=bool)),
        "codec_embedding_mask": _FakeTensor(np.ones((B, T, 1), dtype=bool)),
        "attention_mask": _FakeTensor(np.ones((B, T), dtype=np.int64)),
        "codec_0_labels": _FakeTensor(labels_arr),
        "codec_mask": _FakeTensor(mask_arr),
    }
    loss = compute_loss(qmodel, talker, batch)
    assert seen_calls["talker_len"] == T
    assert seen_calls["labels_passed"] is False
    # Exact past hidden states k-1 = positions 8 and 9
    assert np.array_equal(seen_calls["sub_h"], hidden_arr[0, 8:10, :])
    assert float(loss.item()) < 0.01

    for flag in ("--run-name", "--eval-only", "--lora-dir", "--max-new-tokens", "--icl-mode"):
        assert flag in src
    assert "05_egitilmis_qwen3_lora_5k5e" in src
    assert "merge_and_unload()" in src



