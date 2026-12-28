"""AstroNews / astrovoice_core uyumlu Turkce + Uzay konusma metni hazirlayicisi.

Ham metin bozulmaz; yalnizca TTS egitim/sentez ciktisi uretilir.
astrovoice-studio mevcutsa dogrudan `astrovoice_core` kullanilir,
Colab gibi bagimsiz ortamlarda ise ayni sozluk/sayi mantigiyla yedek normalizer devreye girer.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

DEFAULT_DICT_PATH = Path(__file__).resolve().parents[1] / "astro_lexicon" / "astronomy_tr_expanded.json"
STUDIO_ROOT = Path(__file__).resolve().parents[2] / "astrovoice-studio"

if STUDIO_ROOT.exists() and str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

try:
    from astrovoice_core.normalization.pipeline import TextNormalizer
    from astrovoice_core.profile import DictionaryEntry, ReadingSettings

    HAS_ASTROVOICE_CORE = True
except ImportError:
    HAS_ASTROVOICE_CORE = False

ONES = "sıfır bir iki üç dört beş altı yedi sekiz dokuz".split()
TENS = "_ on yirmi otuz kırk elli altmış yetmiş seksen doksan".split()
SCALES = ("", "bin", "milyon", "milyar", "trilyon", "katrilyon")
MONTHS = "_ Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık".split()
UNITS = {
    "km/s": "kilometre bölü saniye",
    "m/s": "metre bölü saniye",
    "km": "kilometre",
    "m": "metre",
    "AU": "astronomik birim",
    "Mpc": "megaparsek",
    "kpc": "kiloparsek",
    "pc": "parsek",
    "K": "kelvin",
    "GHz": "gigahertz",
    "MHz": "megahertz",
    "Hz": "hertz",
    "kg": "kilogram",
    "M☉": "Güneş kütlesi",
    "R☉": "Güneş yarıçapı",
}


def _int_tr(value: int | str) -> str:
    n = int(value)
    if n < 0:
        return "eksi " + _int_tr(-n)
    if n == 0:
        return ONES[0]
    parts: list[str] = []
    for idx, scale in enumerate(SCALES):
        group = n % 1000
        n //= 1000
        if not group:
            continue
        words: list[str] = []
        if group >= 100:
            words += ([ONES[group // 100]] if group // 100 != 1 else []) + ["yüz"]
        if group % 100 >= 10:
            words.append(TENS[group % 100 // 10])
        if group % 10:
            words.append(ONES[group % 10])
        if idx == 1 and group == 1:
            words = []
        if scale:
            words.append(scale)
        parts.insert(0, " ".join(words))
    return " ".join(parts)


def _digits_tr(value: str) -> str:
    return " ".join(ONES[int(c)] for c in value if c.isdigit() and c.isascii())


def _num_tr(value: str) -> str:
    value = value.replace("−", "-")
    if value.startswith("-"):
        return "eksi " + _num_tr(value[1:])
    if value.startswith("+"):
        return "artı " + _num_tr(value[1:])
    for sep in (",", "."):
        if sep in value:
            whole, frac = value.split(sep, 1)
            return _int_tr(whole) + " virgül " + _digits_tr(frac)
    return _int_tr(value)


def load_dictionary(dict_path: Path | str = DEFAULT_DICT_PATH) -> list[dict[str, Any]]:
    raw = json.loads(Path(dict_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "dictionary" in raw:
        raw = raw["dictionary"]
    return list(raw)


def _to_entries(raw_dict: list[dict[str, Any]], apply_suggest: bool = False) -> list[Any]:
    entries = []
    for item in raw_dict:
        rec = dict(item)
        if apply_suggest and rec.get("mode") == "suggest":
            alts = rec.get("alternatives") or []
            if rec.get("term") == "JWST" and alts:
                rec["spoken_form"] = alts[0]
            rec["mode"] = "replace"
        if HAS_ASTROVOICE_CORE:
            entries.append(DictionaryEntry(**rec))
        else:
            entries.append(rec)
    return entries


def _fallback_normalize(text: str, entries: list[dict[str, Any]]) -> str:
    """astrovoice_core olmayan ortamlarda (orn. Colab) ayni sozluk/sayi kurallariyla calisir."""
    out = text
    for e in sorted(entries, key=lambda x: -len(x["term"])):
        if not e.get("enabled", True) or e.get("mode") != "replace":
            continue
        term = e["term"]
        if re.match(r"^[A-Z]+$", term) and term in ("TIC", "KIC", "HIP", "HD", "TOI", "NGC", "M"):
            # Katalog ID'si ayrica islenir, yalin gecerse degistir
            pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w|\s+\d)"
        else:
            pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        flags = 0 if e.get("case_sensitive", False) else re.I
        out = re.sub(pattern, e.get("spoken_form") or term, out, flags=flags)

    def _cat(m: re.Match[str]) -> str:
        prefix = next(
            (x["spoken_form"] for x in entries if x["term"].casefold() == m[1].casefold() and x.get("mode") == "replace"),
            m[1],
        )
        return prefix + " " + _digits_tr(m[2])

    out = re.sub(r"\b(TIC|KIC|HIP|HD|TOI|NGC|M)\s*(\d{1,18})(?!\w|\.\d)", _cat, out, flags=re.I)

    def _date(m: re.Match[str]) -> str:
        parts = re.split(r"[.\-]", m[0])
        y, mo, d = map(int, parts if len(parts[0]) == 4 else parts[::-1])
        dt.date(y, mo, d)
        return f"{_int_tr(d)} {MONTHS[mo]} {_int_tr(y)}"

    out = re.sub(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{1,2}\.\d{4})\b", _date, out)

    def _ra(m: re.Match[str]) -> str:
        h, mi, s = int(m[1]), int(m[2]), m[3]
        if h >= 24 or mi >= 60 or float(s.replace(",", ".")) >= 60:
            return m[0]
        return f"sağ açıklık {_int_tr(h)} saat {_int_tr(mi)} dakika {_num_tr(s)} saniye"

    out = re.sub(r"\bRA\s+(\d{1,2}):(\d{1,2}):(\d{1,2}(?:[.,]\d+)?)", _ra, out)
    out = re.sub(r"\bRA\s+(\d{1,2})h\s*(\d{1,2})m\s*(\d{1,2}(?:[.,]\d+)?)s", _ra, out)

    def _time(m: re.Match[str]) -> str:
        parts = list(map(int, re.split(r"[:.]", m[0])))
        res = f"{_int_tr(parts[0])} {_int_tr(parts[1])}"
        if len(parts) == 3:
            res += f" {_int_tr(parts[2])} saniye"
        return res

    out = re.sub(r"\b(?:[0-2]\d:[0-5]\d(?::[0-5]\d)?|0\d\.[0-5]\d)\b", _time, out)
    out = re.sub(
        r"([+\-−]?\d+(?:[.,]\d+)?)\s*[×x]\s*10\s*\^\s*([+\-−]?\d+)",
        lambda m: f"{_num_tr(m[1])} çarpı on üzeri {_num_tr(m[2])}",
        out,
    )
    out = re.sub(
        r"([+\-−]?\d+(?:[.,]\d+)?)\s*°(?:\s*(\d+)\s*[′'])?(?:\s*(\d+)\s*[″\"])?",
        lambda m: _num_tr(m[1]) + " derece" + (f" {_int_tr(m[2])} yay dakikası" if m[2] else "") + (f" {_int_tr(m[3])} yay saniyesi" if m[3] else ""),
        out,
    )
    out = re.sub(
        r"%\s*([+\-−]?\d+(?:[.,]\d+)?)|([+\-−]?\d+(?:[.,]\d+)?)\s*%",
        lambda m: "yüzde " + _num_tr(m[1] or m[2]),
        out,
    )
    out = re.sub(r"(?<!\w)(\d{1,17})[–—](\d{1,17})(?!\w)", lambda m: f"{_int_tr(m[1])} ila {_int_tr(m[2])}", out)
    unit_pat = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
    out = re.sub(
        rf"([+\-−]?\d+(?:[.,]\d+)?)\s*({unit_pat})(?!\w)",
        lambda m: f"{_num_tr(m[1])} {UNITS[m[2]]}",
        out,
    )
    out = re.sub(r"[±≤≥]\s*([+\-−]?\d+(?:[.,]\d+)?)", lambda m: {"±": "artı eksi ", "≤": "küçük eşit ", "≥": "büyük eşit "}[m[0][0]] + _num_tr(m[1]), out)
    out = re.sub(r"(?<![\w./:])([+\-−]?\d+(?:[.,]\d+)?)(?![\w/:]|\.\d)", lambda m: _num_tr(m[1]), out)
    return re.sub(r"\s+", " ", out).strip()


def raw_normalize(
    text: str,
    dict_path: Path | str = DEFAULT_DICT_PATH,
    apply_suggest: bool = False,
) -> dict[str, Any]:
    """astrovoice_core TextNormalizer ciktisini (veya Colab yedegini) dondurur."""
    raw_dict = load_dictionary(dict_path)
    entries = _to_entries(raw_dict, apply_suggest=apply_suggest)
    if HAS_ASTROVOICE_CORE:
        settings = ReadingSettings(warnings=True)
        return TextNormalizer(settings, entries).normalize(text)
    spoken = _fallback_normalize(text, entries)
    return {"original": text, "spoken": spoken, "changes": [], "warnings": []}


def prepare_for_tts(
    text: str,
    dict_path: Path | str = DEFAULT_DICT_PATH,
    apply_suggest: bool = True,
) -> str:
    """Egitim ve sentez icin okunabilir Turkce+Uzay konusma metni uretir."""
    cleaned = re.sub(r"^\s*(?:#{1,6}\s*|>\s*)", "", text, flags=re.M).replace("**", "")
    # Eski slash'li kurum kisaltmalarini tek hamlede temizlemeden once core normalizasyona sok
    res = raw_normalize(cleaned, dict_path=dict_path, apply_suggest=apply_suggest)
    spoken = res["spoken"]
    # "te o i-beş yüz altmış bir" veya "X-elli dokuz" gibi tireli kod birlesimlerini duzelt
    spoken = re.sub(r"(?<=[A-Za-zÇĞİÖŞÜçğıöşü])-(?=[A-Za-zÇĞİÖŞÜçğıöşü])", " ", spoken)
    spoken = re.sub(r"\s+", " ", spoken).strip()
    return spoken


def normalize_piper_csv(
    csv_in: Path,
    csv_out: Path,
    dict_path: Path = DEFAULT_DICT_PATH,
    apply_suggest: bool = True,
) -> int:
    """Piper 2 veya 3 sutunlu `|` CSV dosyasinin metin sutununu normalize eder."""
    rows_out: list[list[str]] = []
    with csv_in.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="|")
        for row in reader:
            if not row:
                continue
            if len(row) >= 3:
                utt, spk, txt = row[0], row[1], "|".join(row[2:])
                norm = prepare_for_tts(txt, dict_path=dict_path, apply_suggest=apply_suggest)
                if norm:
                    rows_out.append([utt, spk, norm])
            elif len(row) == 2:
                utt, txt = row
                norm = prepare_for_tts(txt, dict_path=dict_path, apply_suggest=apply_suggest)
                if norm:
                    rows_out.append([utt, norm])

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="|", lineterminator="\n", quoting=csv.QUOTE_NONE, escapechar="\\")
        for row in rows_out:
            # Pipe karakteri varsa bosluga cevir
            safe = [col.replace("|", " ") for col in row]
            fh.write("|".join(safe) + "\n")
    return len(rows_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="AstroVoice TTS metin normalizer")
    parser.add_argument("--text", type=str, default=None, help="Tek metni normalize et")
    parser.add_argument("--csv-in", type=Path, default=None, help="Girdi Piper CSV (| ayracli)")
    parser.add_argument("--csv-out", type=Path, default=None, help="Cikti Piper CSV")
    parser.add_argument("--dict", type=Path, default=DEFAULT_DICT_PATH)
    parser.add_argument("--apply-suggest", action="store_true", help="suggest ozel ad okunuslarini da uygula")
    args = parser.parse_args()

    if args.text is not None:
        print(prepare_for_tts(args.text, dict_path=args.dict, apply_suggest=args.apply_suggest))
    elif args.csv_in and args.csv_out:
        count = normalize_piper_csv(args.csv_in, args.csv_out, dict_path=args.dict, apply_suggest=args.apply_suggest)
        print(f"Normalized {count} rows -> {args.csv_out}")
    else:
        parser.error("--text veya (--csv-in ve --csv-out) vermelisiniz.")


if __name__ == "__main__":
    main()
