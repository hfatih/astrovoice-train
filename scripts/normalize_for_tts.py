"""AstroVoice birlesik Turkce + Uzay metin normalizer (astrovoice_tr_v2).

Yerel ortam ve Colab ayni deterministik kurali kullanir.
- mode="tts": Sayi, tarih, saat, para, birim, katalog ve sozluk acilimlarini uygular.
- mode="transcript": Gercek insan kayitlari icin yalnizca NFC Unicode + bosluk/markdown temizligi yapar.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

ENGINE_NAME = "astrovoice_tr_v2"
DEFAULT_DICT_PATH = Path(__file__).resolve().parents[1] / "astro_lexicon" / "astronomy_tr_expanded.json"

ONES = "sıfır bir iki üç dört beş altı yedi sekiz dokuz".split()
TENS = "_ on yirmi otuz kırk elli altmış yetmiş seksen doksan".split()
SCALES = ("", "bin", "milyon", "milyar", "trilyon", "katrilyon", "kentilyon", "sekstilyon", "septilyon")
MONTHS = "_ Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık".split()
ROMAN_MAP = {"I": "bir", "II": "iki", "III": "üç", "IV": "dört", "V": "beş", "VI": "altı", "VII": "yedi", "VIII": "sekiz", "IX": "dokuz", "X": "on", "XI": "on bir"}
ORDINAL_TAIL = {
    "sıfır": "sıfırıncı",
    "bir": "birinci",
    "iki": "ikinci",
    "üç": "üçüncü",
    "dört": "dördüncü",
    "beş": "beşinci",
    "altı": "altıncı",
    "yedi": "yedinci",
    "sekiz": "sekizinci",
    "dokuz": "dokuzuncu",
    "on": "onuncu",
    "yirmi": "yirminci",
    "otuz": "otuzuncu",
    "kırk": "kırkıncı",
    "elli": "ellinci",
    "altmış": "altmışıncı",
    "yetmiş": "yetmişinci",
    "seksen": "sekseninci",
    "doksan": "doksanıncı",
    "yüz": "yüzüncü",
    "bin": "bininci",
}
UNITS = {
    "km/s/Mpc": "kilometre bölü saniye bölü megaparsek",
    "km/s": "kilometre bölü saniye",
    "m/s": "metre bölü saniye",
    "km": "kilometre",
    "m": "metre",
    "AU": "astronomik birim",
    "Gpc": "gigaparsek",
    "Mpc": "megaparsek",
    "kpc": "kiloparsek",
    "pc": "parsek",
    "K": "kelvin",
    "GHz": "gigahertz",
    "MHz": "megahertz",
    "Hz": "hertz",
    "TeV": "teraelektronvolt",
    "GeV": "gigaelektronvolt",
    "MeV": "megaelektronvolt",
    "keV": "kiloelektronvolt",
    "nm": "nanometre",
    "kg": "kilogram",
    "M☉": "Güneş kütlesi",
    "R☉": "Güneş yarıçapı",
}
CATALOG_PREFIXES = ("TIC", "KIC", "HIP", "HD", "TOI", "NGC", "M")
ROMAN_MISSION_RE = re.compile(
    r"\b(Artemis|Voyager|Apollo|Pioneer|Mariner|Viking|Venera|Luna|Chandrayaan|Chang'e|Surveyor|Ranger)\s+(XI|IX|VIII|VII|VI|IV|III|II|I|V|X)\b"
)


def _digits_tr(value: str) -> str:
    return " ".join(ONES[int(c)] for c in value if c.isdigit() and c.isascii())


def _int_tr(value: int | str, warnings: list[str] | None = None) -> str:
    raw = str(value).strip()
    n = int(raw)
    if n < 0:
        return "eksi " + _int_tr(-n, warnings)
    if n == 0:
        return ONES[0]
    if n >= 10 ** (3 * len(SCALES)):
        if warnings is not None:
            warnings.append(f"large_int_digits:{raw}")
        return _digits_tr(raw)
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


def _ordinal_tr(n: int) -> str:
    words = _int_tr(n).split()
    words[-1] = ORDINAL_TAIL.get(words[-1], words[-1] + "inci")
    return " ".join(words)


def _num_tr(value: str, warnings: list[str] | None = None) -> str:
    value = value.replace("−", "-")
    if value.startswith("-"):
        return "eksi " + _num_tr(value[1:], warnings)
    if value.startswith("+"):
        return "artı " + _num_tr(value[1:], warnings)
    for sep in (",", "."):
        if sep in value:
            whole, frac = value.split(sep, 1)
            return _int_tr(whole, warnings) + " virgül " + _digits_tr(frac)
    return _int_tr(value, warnings)


def load_dictionary(dict_path: Path | str = DEFAULT_DICT_PATH) -> list[dict[str, Any]]:
    raw = json.loads(Path(dict_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "dictionary" in raw:
        raw = raw["dictionary"]
    return list(raw)


def _to_entries(raw_dict: list[dict[str, Any]], apply_suggest: bool = False) -> list[dict[str, Any]]:
    entries = []
    has_james_webb_tr = any(
        x.get("term") == "James Webb" and "Ceyms Veb" in (x.get("spoken_form") or "")
        for x in raw_dict
    )
    for item in raw_dict:
        rec = dict(item)
        if apply_suggest and rec.get("mode") == "suggest":
            alts = rec.get("alternatives") or []
            if rec.get("term") == "JWST" and alts:
                # Keep phonetic consistency & idempotency with James Webb -> Ceyms Veb
                alt = alts[0]
                rec["spoken_form"] = alt.replace("James Webb", "Ceyms Veb") if has_james_webb_tr else alt
            rec["mode"] = "replace"
        entries.append(rec)
    return entries


def _coord_digits(tok: str) -> str:
    out: list[str] = []
    for ch in tok:
        if ch.isdigit() and ch.isascii():
            out.append(ONES[int(ch)])
        elif ch == ".":
            out.append("nokta")
        elif ch == "+":
            out.append("artı")
    return " ".join(out)


def _normalize_tts(text: str, entries: list[dict[str, Any]]) -> tuple[str, list[str]]:
    warnings: list[str] = []
    out = text

    # 0) Gorev adlarindaki Roma rakamlari (sozlukten once; Artemis III -> Artemis uc, Voyager II -> Voyicir iki)
    out = ROMAN_MISSION_RE.sub(lambda m: f"{m[1]} {ROMAN_MAP[m[2]]}", out)

    # 1) Sozluk terimleri (uzundan kisaya; katalog onekleri ID onekindeyken atlanir)
    for e in sorted(entries, key=lambda x: -len(x["term"])):
        if not e.get("enabled", True) or e.get("mode") != "replace":
            continue
        term = e["term"]
        if term in CATALOG_PREFIXES:
            pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w|[-\s]+\d|\d)"
        else:
            pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        flags = 0 if e.get("case_sensitive", False) else re.I
        out = re.sub(pattern, e.get("spoken_form") or term, out, flags=flags)

    # 2) Acilan Teleskop sonrasindaki 'nin/'ni/'ne/'nde/'nden ek uyumu
    def _tel_suffix(m: re.Match[str]) -> str:
        suf = m.group(1)
        mapping = {"nin": "nun", "ni": "nu", "ne": "na", "nde": "nda", "nden": "ndan", "in": "un", "i": "u", "e": "a", "de": "da", "den": "dan"}
        return "Teleskobu'" + mapping.get(suf, suf)

    out = re.sub(r"Teleskobu['’](nin|ni|ne|nde|nden|in|i|e|de|den)\b", _tel_suffix, out)

    # 3) MACS J0454.1-0300 gibi basinda sifir olan koordinat katalog kimlikleri
    def _coord_cat(m: re.Match[str]) -> str:
        prefix = next(
            (x["spoken_form"] for x in entries if x["term"] == m[1] and x.get("mode") == "replace"),
            m[1],
        )
        return f"{prefix} je {_coord_digits(m[2])} {_coord_digits(m[3])}"

    out = re.sub(r"\b([A-Z]{2,8})\s+J(\d{4}(?:\.\d+)?)[-\u2013]([+]?\d{4})\b", _coord_cat, out)

    # 4) Katalog ID'leri (tireli veya bosluklu tutarli okuma, >=5 hane veya bas sifir -> rakam rakam)
    def _cat(m: re.Match[str]) -> str:
        prefix = next(
            (x["spoken_form"] for x in entries if x["term"] == m[1] and x.get("mode") == "replace"),
            m[1],
        )
        digs = m[2]
        spoken_id = _digits_tr(digs) if (digs.startswith("0") or len(digs) >= 5) else _int_tr(digs, warnings)
        return f"{prefix} {spoken_id}"

    out = re.sub(r"\b(TIC|KIC|HIP|HD|TOI|NGC|M)[-\s]*(0*\d{1,18})(?!\w|\.\d)", _cat, out)

    # 5) RA astronomi koordinatlari
    def _ra(m: re.Match[str]) -> str:
        h, mi, s = int(m[1]), int(m[2]), m[3]
        if h >= 24 or mi >= 60 or float(s.replace(",", ".")) >= 60:
            return m[0]
        return f"sağ açıklık {_int_tr(h)} saat {_int_tr(mi)} dakika {_num_tr(s, warnings)} saniye"

    out = re.sub(r"\bRA\s+(\d{1,2}):(\d{1,2}):(\d{1,2}(?:[.,]\d+)?)", _ra, out)
    out = re.sub(r"\bRA\s+(\d{1,2})h\s*(\d{1,2})m\s*(\d{1,2}(?:[.,]\d+)?)s", _ra, out)

    # 7) Tarihler (gecersiz tarihler placeholder ile korunur)
    protected_tokens: list[str] = []

    def _hold(val: str) -> str:
        idx = len(protected_tokens)
        protected_tokens.append(val)
        return f"__ASTRO_HOLD_{idx}__"

    def _date(m: re.Match[str]) -> str:
        parts = re.split(r"[.\-]", m[0])
        y, mo, d = map(int, parts if len(parts[0]) == 4 else parts[::-1])
        try:
            dt.date(y, mo, d)
        except ValueError:
            warnings.append(f"invalid_date:{m[0]}")
            return _hold(m[0])
        return f"{_int_tr(d)} {MONTHS[mo]} {_int_tr(y)}"

    out = re.sub(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{1,2}\.\d{4})\b", _date, out)

    # 8) Saatler (iki noktali veya saat/TSI baglamindaki noktali saatler)
    def _fmt_hhmm(h: int, mi: int, sec: int | None = None) -> str:
        res = _int_tr(h)
        if mi >= 10:
            res += " " + _int_tr(mi)
        elif mi > 0:
            res += " sıfır " + _int_tr(mi)
        if sec is not None:
            res += f" {_int_tr(sec)} saniye"
        return res

    out = re.sub(
        r"\b(saat|saati|saatinde|saatlerinde)\s+([01]?\d|2[0-3])[.:]([0-5]\d)(?::([0-5]\d))?\b",
        lambda m: f"{m[1]} {_fmt_hhmm(int(m[2]), int(m[3]), int(m[4]) if m[4] else None)}",
        out,
        flags=re.I,
    )
    out = re.sub(
        r"\b([01]?\d|2[0-3])[.:]([0-5]\d)(?::([0-5]\d))?\s+(saat|saati|saatinde|saatlerinde|TSİ)\b",
        lambda m: f"{_fmt_hhmm(int(m[1]), int(m[2]), int(m[3]) if m[3] else None)} {m[4]}",
        out,
        flags=re.I,
    )
    out = re.sub(
        r"\b([0-2]\d):([0-5]\d)(?::([0-5]\d))?\b",
        lambda m: _fmt_hhmm(int(m[1]), int(m[2]), int(m[3]) if m[3] else None),
        out,
    )

    # 9) Para birimleri (1.234,50 TL -> bin iki yuz otuz dort lira elli kurus)
    def _currency(m: re.Match[str]) -> str:
        whole_str = m[1].replace(".", "")
        frac_str = m[2]
        cur = m[3]
        if cur.upper() == "TL" or cur == "₺":
            maj, min_u = "lira", "kuruş"
        elif cur.casefold() == "dolar":
            maj, min_u = "dolar", "sent"
        else:
            maj, min_u = "euro", "sent"
        res = f"{_int_tr(whole_str, warnings)} {maj}"
        if frac_str is not None:
            minor = int(frac_str) * 10 if len(frac_str) == 1 else int(frac_str)
            if minor > 0:
                res += f" {_int_tr(minor)} {min_u}"
        return res

    out = re.sub(r"(?<![\w.,])(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{1,2}))?\s*(TL|₺|dolar|euro)(?!\w)", _currency, out)

    # 10) Bilimsel gosterim, acilar, yuzdeler, araliklar, birimler, isaretler
    out = re.sub(
        r"([+\-−]?\d+(?:[.,]\d+)?)\s*[×x]\s*10\s*\^\s*([+\-−]?\d+)",
        lambda m: f"{_num_tr(m[1], warnings)} çarpı on üzeri {_num_tr(m[2], warnings)}",
        out,
    )
    out = re.sub(
        r"([+\-−]?\d+(?:[.,]\d+)?)\s*°(?:\s*(\d+)\s*[′'])?(?:\s*(\d+)\s*[″\"])?",
        lambda m: _num_tr(m[1], warnings) + " derece" + (f" {_int_tr(m[2])} yay dakikası" if m[2] else "") + (f" {_int_tr(m[3])} yay saniyesi" if m[3] else ""),
        out,
    )
    out = re.sub(
        r"%\s*([+\-−]?\d+(?:[.,]\d+)?)|([+\-−]?\d+(?:[.,]\d+)?)\s*%",
        lambda m: "yüzde " + _num_tr(m[1] or m[2], warnings),
        out,
    )
    out = re.sub(r"(?<!\w)(\d{1,17})[–—](\d{1,17})(?!\w)", lambda m: f"{_int_tr(m[1])} ila {_int_tr(m[2])}", out)
    unit_pat = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
    out = re.sub(
        rf"([+\-−]?\d+(?:[.,]\d+)?)\s*({unit_pat})(?!\w)",
        lambda m: f"{_num_tr(m[1], warnings)} {UNITS[m[2]]}",
        out,
    )
    out = re.sub(r"[±≤≥]\s*([+\-−]?\d+(?:[.,]\d+)?)", lambda m: {"±": "artı eksi ", "≤": "küçük eşit ", "≥": "büyük eşit "}[m[0][0]] + _num_tr(m[1], warnings), out)

    # 11) Turkce binlik ayracli sayilar (161.000, 1.000, 15.000'i; 0.034 haric!)
    def _thousands(m: re.Match[str]) -> str:
        whole = m[1].replace(".", "")
        res = _int_tr(whole, warnings)
        if m[2] is not None:
            res += " virgül " + _digits_tr(m[2])
        return res

    out = re.sub(r"(?<![\w.,])([1-9]\d{0,2}(?:\.\d{3})+)(?:,(\d+))?(?!\.\d)", _thousands, out)

    # 12) Sira sayilari (3. gorev -> ucuncu gorev)
    out = re.sub(r"(?<![\w.,])([1-9]\d{0,2})\.(?=\s+[a-zçğıöşü])", lambda m: _ordinal_tr(int(m[1])), out)

    # 13) Kalan genel tam / ondalik sayilar
    out = re.sub(r"(?<![\w./:])([+\-−]?\d+(?:[.,]\d+)?)(?![\w/:]|\.\d)", lambda m: _num_tr(m[1], warnings), out)

    for idx, val in enumerate(protected_tokens):
        out = out.replace(f"__ASTRO_HOLD_{idx}__", val)

    return re.sub(r"\s+", " ", out).strip(), warnings


def raw_normalize(
    text: str,
    dict_path: Path | str = DEFAULT_DICT_PATH,
    apply_suggest: bool = False,
    mode: str = "tts",
) -> dict[str, Any]:
    """Birlesik Turkce+Uzay metin normalizasyonu ve uyari ciktisi dondurur."""
    if mode not in ("tts", "transcript"):
        raise ValueError(f"Gecersiz normalizer modu: {mode}")
    nfc = unicodedata.normalize("NFC", text)
    if mode == "transcript":
        cleaned = re.sub(r"^\s*(?:#{1,6}\s*|>\s*)", "", nfc, flags=re.M).replace("**", "")
        spoken = re.sub(r"\s+", " ", cleaned).strip()
        return {"engine": ENGINE_NAME, "mode": mode, "original": text, "spoken": spoken, "warnings": []}

    raw_dict = load_dictionary(dict_path)
    entries = _to_entries(raw_dict, apply_suggest=apply_suggest)
    spoken, warnings = _normalize_tts(nfc, entries)
    return {"engine": ENGINE_NAME, "mode": mode, "original": text, "spoken": spoken, "warnings": warnings}


def prepare_for_tts(
    text: str,
    dict_path: Path | str = DEFAULT_DICT_PATH,
    apply_suggest: bool = True,
    mode: str = "tts",
) -> str:
    """Egitim ve sentez icin okunabilir Turkce+Uzay konusma metni (veya transcript modu) uretir."""
    cleaned = re.sub(r"^\s*(?:#{1,6}\s*|>\s*)", "", unicodedata.normalize("NFC", text), flags=re.M).replace("**", "")
    res = raw_normalize(cleaned, dict_path=dict_path, apply_suggest=apply_suggest, mode=mode)
    spoken = res["spoken"]
    if mode == "tts":
        spoken = re.sub(r"(?<=[A-Za-zÇĞİÖŞÜçğıöşü])-(?=[A-Za-zÇĞİÖŞÜçğıöşü])", " ", spoken)
    return re.sub(r"\s+", " ", spoken).strip()


def normalize_piper_csv(
    csv_in: Path,
    csv_out: Path,
    dict_path: Path = DEFAULT_DICT_PATH,
    apply_suggest: bool = True,
    mode: str = "tts",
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
                norm = prepare_for_tts(txt, dict_path=dict_path, apply_suggest=apply_suggest, mode=mode)
                if norm:
                    rows_out.append([utt, spk, norm])
            elif len(row) == 2:
                utt, txt = row
                norm = prepare_for_tts(txt, dict_path=dict_path, apply_suggest=apply_suggest, mode=mode)
                if norm:
                    rows_out.append([utt, norm])

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as fh:
        for row in rows_out:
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
    parser.add_argument("--mode", choices=("tts", "transcript"), default="tts")
    args = parser.parse_args()

    if args.text is not None:
        print(prepare_for_tts(args.text, dict_path=args.dict, apply_suggest=args.apply_suggest, mode=args.mode))
    elif args.csv_in and args.csv_out:
        count = normalize_piper_csv(args.csv_in, args.csv_out, dict_path=args.dict, apply_suggest=args.apply_suggest, mode=args.mode)
        print(f"Normalized {count} rows -> {args.csv_out}")
    else:
        parser.error("--text veya (--csv-in ve --csv-out) vermelisiniz.")


if __name__ == "__main__":
    main()
