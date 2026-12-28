"""AstroVoice-Train yerel dogrulama paketi (0 CU)."""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import wave
from dataclasses import asdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDIO_ROOT = ROOT.parent / "astrovoice-studio"
NEWS_JSON = Path(
    os.environ.get("ASTRO_NEWS_JSON")
    or (Path.home() / "Desktop" / "Websites" / "astro-news" / "data" / "news.json")
)
MCP_CONFIG = Path.home() / ".gemini" / "config" / "mcp_config.json"

for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "astro_lexicon"), str(STUDIO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from astrovoice_core.profile import ReadingSettings, validate_profile  # noqa: E402
from budget_guard import BudgetGuard, detect_gpu, get_gpu_profile  # noqa: E402
from eval_tts_quality import compute_wer_cer, evaluate_directory  # noqa: E402
from mine_astronews import mine_astronews  # noqa: E402
from normalize_for_tts import load_dictionary, normalize_piper_csv, prepare_for_tts  # noqa: E402


def test_mine_astronews_readonly(tmp_path: Path) -> None:
    assert NEWS_JSON.exists(), f"AstroNews news.json bulunamadi: {NEWS_JSON}"
    before_stat = (NEWS_JSON.stat().st_mtime_ns, NEWS_JSON.stat().st_size)
    report_out = tmp_path / "mined_report.json"
    report = mine_astronews(NEWS_JSON, report_out)
    after_stat = (NEWS_JSON.stat().st_mtime_ns, NEWS_JSON.stat().st_size)
    assert before_stat == after_stat
    assert report["news_count"] >= 1000
    assert report_out.exists()
    top_names = dict(report["top_acronyms"])
    assert top_names.get("NASA", 0) > 100


def test_expanded_dictionary_and_turkish_safety() -> None:
    dict_path = ROOT / "astro_lexicon" / "astronomy_tr_expanded.json"
    entries = load_dictionary(dict_path)
    assert len(entries) >= 120

    # astrovoice_core sema dogrulamasi (1000 siniri ve tekillik dahil)
    validate_profile({"schema_version": 1, "settings": asdict(ReadingSettings()), "dictionary": entries})

    safe_turkish = [
        "güneş",
        "uzay",
        "bir",
        "satır",
        "irade",
        "esasen",
        "atıl",
        "sınır",
        "icat",
        "yüksek plato üzerinde kurulan veri seti",
        "atlas haritası elimde kaldı",
    ]
    for sample in safe_turkish:
        assert prepare_for_tts(sample, dict_path=dict_path, apply_suggest=True) == sample


def test_eval_60_sentences_and_csv(tmp_path: Path) -> None:
    eval_path = ROOT / "astro_lexicon" / "eval_sentences_tr.json"
    dict_path = ROOT / "astro_lexicon" / "astronomy_tr_expanded.json"
    items = json.loads(eval_path.read_text(encoding="utf-8"))
    assert len(items) == 60

    outputs = {}
    for item in items:
        spoken = prepare_for_tts(item["raw_text"], dict_path=dict_path, apply_suggest=True)
        assert spoken and len(spoken) > 5
        outputs[item["id"]] = spoken

    assert "sıfır virgül sıfır üç dört" in outputs["num_01"]
    assert "on iki Ekim iki bin yirmi altı" in outputs["num_02"]
    assert "te i ce dört bir beş sekiz üç beş iki altı sekiz" in outputs["cat_01"]
    assert "te o i beş yüz altmış bir" in outputs["cat_03"]
    assert "Caksa" in outputs["cat_07"]

    csv_in = tmp_path / "in.csv"
    csv_out = tmp_path / "out.csv"
    csv_in.write_text("wavs/s1/u1.wav|spk_01|NASA 0.034 Mpc ölçtü.\n", encoding="utf-8")
    n = normalize_piper_csv(csv_in, csv_out, dict_path=dict_path, apply_suggest=True)
    assert n == 1
    assert csv_out.read_text(encoding="utf-8").strip() == "wavs/s1/u1.wav|spk_01|Nasa sıfır virgül sıfır üç dört megaparsek ölçtü."


def test_budget_guard_profiles_and_caps(tmp_path: Path) -> None:
    assert detect_gpu("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB") == "G4"
    assert detect_gpu("NVIDIA L4, 23034 MiB") == "L4"
    assert detect_gpu("NVIDIA A100-SXM4-40GB, 40960 MiB") == "A100"
    assert detect_gpu("Tesla T4, 15360 MiB") == "T4"
    assert detect_gpu("") == "CPU"

    g4 = get_gpu_profile("G4")
    assert g4["cu_per_hr"] == 10.1
    assert g4["piper_batch"] == 64
    assert g4["precision"] == "bf16-mixed"

    now = [1000.0]
    ledger = tmp_path / "cu_ledger.json"
    guard = BudgetGuard(
        ledger_path=ledger,
        run_name="test_g4_run",
        run_cu_cap=10.1,
        monthly_hard_cap=15.0,
        gpu_key="G4",
        time_fn=lambda: now[0],
        month_key="2026-12",
    )
    guard.start()
    assert re.fullmatch(r"\d{2}:\d{2}:\d{2}:\d{2}", guard.max_time_lightning())

    # 30 dk = ~5.05 CU (devam etmeli)
    now[0] += 1800.0
    tick1 = guard.checkpoint("30m")
    assert tick1["run_cu_used"] == pytest.approx(5.05, abs=0.01)
    assert not tick1["should_stop"]

    # +31 dk daha = ~10.27 CU (run_cu_cap 10.1 asildi -> durdur)
    now[0] += 1860.0
    tick2 = guard.checkpoint("61m")
    assert tick2["should_stop"]
    assert ledger.exists()

    # Ikinci oturum 5 CU yakinca monthly_hard_cap=15.0 asilir, 3. oturum start() engellenir
    guard2 = BudgetGuard(
        ledger_path=ledger,
        run_name="test_g4_run2",
        run_cu_cap=10.0,
        monthly_hard_cap=15.0,
        gpu_key="G4",
        time_fn=lambda: now[0],
        month_key="2026-12",
    )
    guard2.start()
    now[0] += 1800.0
    tick3 = guard2.checkpoint("over_monthly")
    assert tick3["should_stop"]

    guard3 = BudgetGuard(
        ledger_path=ledger,
        run_name="test_g4_blocked",
        run_cu_cap=10.0,
        monthly_hard_cap=15.0,
        gpu_key="G4",
        time_fn=lambda: now[0],
        month_key="2026-12",
    )
    with pytest.raises(RuntimeError):
        guard3.start()


def test_notebooks_valid_json_and_python_ast() -> None:
    expected = [
        "01_data_curation_cpu.ipynb",
        "02_piper_pilot_1f1m.ipynb",
        "03_piper_full_5f5m.ipynb",
        "04_qwen3_tts_tr_gpu.ipynb",
    ]
    for name in expected:
        path = ROOT / "notebooks" / name
        assert path.exists(), f"Notebook eksik: {path}"
        nb = json.loads(path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 5
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                filtered = "\n".join(
                    line for line in src.splitlines() if not line.lstrip().startswith(("!", "%"))
                )
                ast.parse(filtered, filename=f"{name}#cell_{idx}")


def test_mcp_config_and_eval_html(tmp_path: Path) -> None:
    assert MCP_CONFIG.exists()
    cfg = json.loads(MCP_CONFIG.read_text(encoding="utf-8"))
    colab = cfg["mcpServers"]["colab-mcp"]
    assert "uvx" in colab["command"]
    assert "https://github.com/googlecolab/colab-mcp" in " ".join(colab["args"])

    wer, cer = compute_wer_cer("Merhaba Dünya NASA", "merhaba dünya nasa!")
    assert wer == 0.0 and cer == 0.0

    wav_dir = tmp_path / "wavs" / "spk_f1"
    wav_dir.mkdir(parents=True)
    with wave.open(str(wav_dir / "tr_01.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(b"\x00\x00" * 2205)
    out_html = tmp_path / "review.html"
    summary = evaluate_directory(
        tmp_path / "wavs",
        ROOT / "astro_lexicon" / "eval_sentences_tr.json",
        out_html,
        skip_whisper=True,
        skip_utmos=True,
    )
    assert summary["count"] == 1
    assert out_html.exists()
