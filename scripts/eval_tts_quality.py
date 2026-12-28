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


def compute_wer_cer(ref_text: str, hyp_text: str) -> tuple[float, float]:
    ref_c = clean_for_metrics(ref_text)
    hyp_c = clean_for_metrics(hyp_text)
    ref_words = ref_c.split()
    hyp_words = hyp_c.split()
    wer = _levenshtein(ref_words, hyp_words) / max(1, len(ref_words))
    cer = _levenshtein(ref_c, hyp_c) / max(1, len(ref_c))
    return round(wer, 4), round(cer, 4)


def load_transcriber(model_name: str = "large-v3-turbo", device: str = "auto"):
    try:
        from faster_whisper import WhisperModel

        dev = "cuda" if device == "auto" and _has_cuda() else ("cpu" if device == "auto" else device)
        compute = "float16" if dev == "cuda" else "int8"
        wm = WhisperModel(model_name, device=dev, compute_type=compute)

        def _tx(wav_path: Path) -> str:
            segments, _ = wm.transcribe(str(wav_path), language="tr", beam_size=3)
            return " ".join(seg.text.strip() for seg in segments).strip()

        return _tx
    except ImportError:
        pass

    try:
        import whisper

        wm = whisper.load_model(model_name)

        def _tx_oai(wav_path: Path) -> str:
            res = wm.transcribe(str(wav_path), language="tr")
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
    <div class="stat">Örnek: <b>{summary['count']}</b></div>
    <div class="stat">Ort. WER: <b>{summary.get('avg_wer_pct', '—')}</b></div>
    <div class="stat">Ort. CER: <b>{summary.get('avg_cer_pct', '—')}</b></div>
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
        transcript = transcribe(wav) if transcribe else None
        wer, cer = compute_wer_cer(spoken_text, transcript) if transcript is not None else (None, None)
        utmos = score_mos(wav) if score_mos else None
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
                "audio_rel": rel,
            }
        )

    wers = [r["wer"] for r in rows if r["wer"] is not None]
    cers = [r["cer"] for r in rows if r["cer"] is not None]
    moses = [r["utmos"] for r in rows if r["utmos"] is not None]
    rtfs = [r["rtf"] for r in rows if r["rtf"] is not None]
    summary = {
        "count": len(rows),
        "avg_wer_pct": f"{(sum(wers)/len(wers))*100:.2f}%" if wers else "—",
        "avg_cer_pct": f"{(sum(cers)/len(cers))*100:.2f}%" if cers else "—",
        "avg_utmos": f"{sum(moses)/len(moses):.3f}" if moses else "—",
        "avg_rtf": f"{sum(rtfs)/len(rtfs):.3f}" if rtfs else "—",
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
