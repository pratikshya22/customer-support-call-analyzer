"""Recalculate ABSA from/to character offsets with str.find()."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\prati\Downloads\Sunway\fyp_report\FYP_implementation")
SRC = ROOT / "nepali_absa.csv"
OUT = ROOT / "nepali_absa_corrected.csv"
OUT2 = ROOT / "notebooks" / "nepali_absa_corrected.csv"


def find_span(sentence: str, aspect: str) -> tuple[int, int, str] | tuple[int, int, None]:
    """Return (start, end, matched) so sentence[start:end] == matched."""
    candidates = [
        aspect,
        aspect.strip(),
        aspect.strip().replace("\u200b", "").replace("\xa0", " ").strip(),
    ]
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        start = sentence.find(cand)
        if start != -1:
            return start, start + len(cand), cand

    # Fallback: strip ZWSP from sentence, find, map index back
    asp = aspect.strip().replace("\u200b", "").replace("\xa0", " ").strip()
    if not asp:
        return -1, -1, None

    sent_nz = sentence.replace("\u200b", "")
    start_nz = sent_nz.find(asp)
    if start_nz == -1:
        return -1, -1, None

    j = 0
    mapped = -1
    for oi, ch in enumerate(sentence):
        if ch == "\u200b":
            continue
        if j == start_nz:
            mapped = oi
            break
        j += 1
    if mapped == -1:
        return -1, -1, None

    built = ""
    end = mapped
    while end < len(sentence) and built.replace("\u200b", "") != asp:
        built += sentence[end]
        end += 1
    if built.replace("\u200b", "") != asp:
        return -1, -1, None
    return mapped, end, built


# Only used when the original aspect string is not found in the sentence.
ASPECT_ALIASES: dict[str, str] = {
    "डाउलोड": "डाउनलोड",
    "STOP": "S T O P",
    "फ्लाइट क्यान्सिलेसन": "फ्लाइटको क्यान्सिलेसन",
    "पैसा काट्यो": "काटिसक्यो",
    "म्यासेज बन्द": "म्यासेज",
    "कन्ट्याक्ट नम्बर": "कन्ट्याक्ट गर्ने नम्बर",
    "युज गर्ने तरिका": "युज गर्ने",
    "कोड": "*१७३#",
}


def main() -> None:
    df = pd.read_csv(SRC)
    old_from = df["from"].astype(int).tolist()
    old_to = df["to"].astype(int).tolist()

    new_from: list[int] = []
    new_to: list[int] = []
    status: list[str] = []
    matched: list[str] = []
    new_aspects: list[str] = []

    for _, row in df.iterrows():
        sent = "" if pd.isna(row["Sentence"]) else str(row["Sentence"])
        asp = "" if pd.isna(row["Aspect Term"]) else str(row["Aspect Term"]).strip()

        start, end, used = find_span(sent, asp)
        if used is None and asp in ASPECT_ALIASES:
            asp = ASPECT_ALIASES[asp]
            start, end, used = find_span(sent, asp)

        if used is None:
            new_from.append(-1)
            new_to.append(-1)
            status.append("NOT_FOUND")
            matched.append("")
            new_aspects.append(asp)
            continue
        # Prefer the exact matched substring as Aspect Term (no leading/trailing space).
        used_clean = used.strip() if used.strip() and sent.find(used.strip()) != -1 else used
        if used_clean != used:
            start2 = sent.find(used_clean)
            if start2 != -1:
                start, end, used = start2, start2 + len(used_clean), used_clean

        new_from.append(start)
        new_to.append(end)
        new_aspects.append(used)
        of, ot = int(row["from"]), int(row["to"])
        status.append("OK" if of == start and ot == end else "FIXED")
        matched.append(used)

    df["Aspect Term"] = new_aspects
    df["from"] = new_from
    df["to"] = new_to

    n_ok = status.count("OK")
    n_fix = status.count("FIXED")
    n_miss = status.count("NOT_FOUND")
    print(f"Total: {len(df)}")
    print(f"Already correct: {n_ok}")
    print(f"Fixed: {n_fix}")
    print(f"Not found: {n_miss}")

    bad_verify = 0
    for i, row in df.iterrows():
        if status[i] == "NOT_FOUND":
            continue
        sent = str(row["Sentence"])
        a = str(row["Aspect Term"]).strip().replace("\u200b", "")
        got = sent[int(row["from"]) : int(row["to"])].replace("\u200b", "")
        if got != a and got.strip() != a:
            bad_verify += 1
            print(f"VERIFY FAIL id={row['id']} got={got!r} asp={a!r}")
    print(f"verify_fail: {bad_verify}")

    print("\n--- FIXED (id, old->new, matched) ---")
    for i, row in df.iterrows():
        if status[i] != "FIXED":
            continue
        print(
            f"id={row['id']}: {old_from[i]}-{old_to[i]} -> "
            f"{row['from']}-{row['to']} | {matched[i]!r}"
        )

    print("\n--- NOT_FOUND ---")
    for i, row in df.iterrows():
        if status[i] != "NOT_FOUND":
            continue
        print(f"id={row['id']}: aspect={row['Aspect Term']!r}")
        print(f"  sentence={row['Sentence']!r}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT2.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    df.to_csv(OUT2, index=False, encoding="utf-8-sig")
    print(f"\nWrote: {OUT}")
    print(f"Wrote: {OUT2}")


if __name__ == "__main__":
    main()
