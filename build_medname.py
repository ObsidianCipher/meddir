"""
Build a large medname.txt from the NIH RxNorm database (free, no API key).

    pip install requests
    python build_medname.py              # ingredients only (recommended)
    python build_medname.py --brands     # also add brand names (bigger, noisier)

Result: medname.txt, one lowercase name per line, merged with any names
already in the file (so your starter list is kept).
"""
import re
import sys

import requests

URL = "https://rxnav.nlm.nih.gov/REST/allconcepts.json"
# IN  = ingredient           (metformin)
# PIN = precise ingredient   (metformin hydrochloride) - labels often say this
# BN  = brand name           (Glucophage)
BASE_TTYS = ["IN", "PIN"]


def fetch(tty):
    r = requests.get(URL, params={"tty": tty}, timeout=120)
    r.raise_for_status()
    concepts = r.json().get("minConceptGroup", {}).get("minConcept", [])
    return [c["name"] for c in concepts]


def clean(name):
    name = name.lower().strip()
    name = re.sub(r"\s+", " ", name)
    # skip entries with digits, slashes or brackets (doses, combos, codes)
    if not name or re.search(r"[\d/\[\]\(\)]", name):
        return None
    if len(name) < 4:  # very short names cause false fuzzy matches
        return None
    return name


def main():
    ttys = BASE_TTYS + (["BN"] if "--brands" in sys.argv else [])
    names = set()

    try:
        with open("medname.txt", encoding="utf-8") as f:
            names.update(l.strip().lower() for l in f if l.strip())
    except FileNotFoundError:
        pass

    for tty in ttys:
        print(f"Fetching {tty} ...")
        got = {n for n in map(clean, fetch(tty)) if n}
        print(f"  {len(got)} names")
        names |= got

    with open("medname.txt", "w", encoding="utf-8") as f:
        for n in sorted(names):
            f.write(n + "\n")
    print(f"Wrote {len(names)} names to medname.txt")


if __name__ == "__main__":
    main()
