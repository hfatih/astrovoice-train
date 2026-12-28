"""AstroNews news.json arsivinden salt-okunur astronomi terimi ve kisaltma madenciligi."""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

DEFAULT_NEWS_PATH = Path(
    os.environ.get("ASTRO_NEWS_JSON")
    or (Path.home() / "Desktop" / "Websites" / "astro-news" / "data" / "news.json")
)
DEFAULT_REPORT_PATH = Path(__file__).resolve().parent / "mined_terms_report.json"

ACRO_RE = re.compile(r"\b[A-ZÇĞİÖŞÜ][A-Za-z0-9\-/]{1,18}[A-Z0-9]\b|\b(?:[A-Z]{2,8}|[a-z]?[A-Z]+[a-z]*[A-Z0-9]+)\b")
CATALOG_RE = re.compile(
    r"\b(?:NGC|IC|HD|HIP|TIC|TOI|KOI|PSR|GJ|LHS|WD|SN|GW|FRB|GRB|AT|M|3I|2I|1I)[-\s/]?(?:[A-Z]+|\d{1,12}[a-z]?)\b"
)
UNIT_RE = re.compile(r"(?:\d|\s)(km/s|m/s|Mpc|kpc|Gpc|pc|AU|GHz|MHz|keV|MeV|GeV|TeV|nm|µm|μm|K)\b")
MIXED_PROPER_RE = re.compile(
    r"\b(?:SpaceX|Starship|Falcon|Starlink|Blue Origin|New Glenn|Rocket Lab|Electron|Neutron|"
    r"Ariane|Soyuz|Long March|Shenzhou|Tiangong|Artemis|Orion|Voyager|Cassini|Juno|Perseverance|"
    r"Curiosity|Ingenuity|Europa Clipper|Dragonfly|Hera|Euclid|Vera Rubin|James Webb|Hubble|Gaia|"
    r"Kepler|Spitzer|Chandra|Fermi|Swift|Parker|Betelgeuse|Sirius|Rigel|Antares|Aldebaran|Polaris|"
    r"Vega|Andromeda|Magellan|Kuiper|Oort|Lagrange|Schwarzschild|Doppler|Hertzsprung|Russell|"
    r"Lomb|Scargle|Scuti|Doradus|Cepheid|Sefeid|Lyrae|TRAPPIST-1[a-h]?|Proxima|Gliese|Borisov|"
    r"Oumuamua|OSIRIS-REx|OSIRIS-APEX|eROSITA|SPHEREx|NOIRLab|STScI|Psyche|Lucy|BepiColombo|"
    r"Hayabusa|Chang'e|Chandrayaan|Aditya|Mangalyaan|Gaganyaan|Starliner|Crew Dragon|Cygnus|"
    r"Progress|Tianhe|Wentian|Mengtian|Hubble'ın|JWST'nin|NASA'nın|ESA'nın|SpaceX'in)\b"
)


def extract_texts(news_items: list[dict]) -> list[str]:
    texts = []
    for item in news_items:
        for field in ("title_tr", "summary_tr", "why_tr"):
            val = item.get(field)
            if isinstance(val, str) and val.strip():
                texts.append(val.strip())
    return texts


def mine_astronews(news_path: Path = DEFAULT_NEWS_PATH, report_path: Path = DEFAULT_REPORT_PATH) -> dict:
    """news.json dosyasini degistirmeden okur ve astronomi terim siklik raporunu uretir."""
    raw = json.loads(news_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else list(raw.values())
    texts = extract_texts(items)

    acronyms: Counter[str] = Counter()
    catalogs: Counter[str] = Counter()
    units: Counter[str] = Counter()
    proper_names: Counter[str] = Counter()
    tags: Counter[str] = Counter()

    for item in items:
        for tag in item.get("tags") or []:
            if isinstance(tag, str) and tag.strip():
                tags[tag.strip()] += 1

    for txt in texts:
        for m in ACRO_RE.finditer(txt):
            tok = m.group(0).strip("-/")
            if len(tok) >= 2 and not tok.isdigit():
                acronyms[tok] += 1
        for m in CATALOG_RE.finditer(txt):
            catalogs[m.group(0).strip()] += 1
        for m in UNIT_RE.finditer(txt):
            units[m.group(1)] += 1
        for m in MIXED_PROPER_RE.finditer(txt):
            base = m.group(0).split("'")[0]
            proper_names[base] += 1

    report = {
        "source_path": str(news_path),
        "news_count": len(items),
        "text_blocks": len(texts),
        "top_acronyms": acronyms.most_common(120),
        "top_catalogs": catalogs.most_common(80),
        "top_units": units.most_common(30),
        "top_proper_names": proper_names.most_common(80),
        "top_tags": tags.most_common(40),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="AstroNews terim madencisi")
    parser.add_argument("--news", type=Path, default=DEFAULT_NEWS_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    report = mine_astronews(args.news, args.out)
    print(
        f"Mined {report['news_count']} news ({report['text_blocks']} text blocks) -> {args.out}\n"
        f"Top 20 acronyms: {report['top_acronyms'][:20]}\n"
        f"Top 15 proper: {report['top_proper_names'][:15]}\n"
        f"Top 10 units: {report['top_units'][:10]}"
    )


if __name__ == "__main__":
    main()
