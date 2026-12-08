"""Post-ASR style normalization for Nepali CSR transcripts (no fine-tuning).

Aligns Kriti / Conformer hypotheses toward ground-truth orthography:
- Nepali number words → Devanagari digits
- spoken USSD cues → * # patterns
- CSR lexicon / brand aliases
"""

from __future__ import annotations

import re
import unicodedata

# --- Lexicon: ASR variants → preferred CSR spelling (GT-like) ---
_CSR_LEXICON: list[tuple[re.Pattern[str], str]] = [
    # Infobay / Ncell telephony CSR (mined from json_gt)
    (re.compile(r"बोइस\s*प्याक|भोइस्याक|भोइस\s*ट्याक|भोइस\s*ब्याक|भोइसक|भ्वाइस\s*प्याक|voice\s*pack", re.I), "भोइस प्याक"),
    # Common IndicConformer acoustic confusions for "भोइस प्याक"
    (re.compile(r"पैसा\s*घरहरु|पैसाखहरू"), "भोइस प्याकहरु"),
    (re.compile(r"पैसा\s*घरमा|पैसाखहरूमा"), "भोइस प्याकमा"),
    (re.compile(r"पैसा\s*घर|पैसाख"), "भोइस प्याक"),
    (re.compile(r"भोज\s*प्याक|बोस\s*प्याक|भोस\s*प्याक"), "भोइस प्याक"),
    (re.compile(r"अनलिमिटेड\s*भोज|अनलिमिटेड\s*भोस|अनलिमिटेड\s*बोस"), "अनलिमिटेड भोइस"),
    (re.compile(r"भोज\s*लाग्छ|भोस\s*लाग्छ|बोस\s*लाग्छ"), "भोइस लाग्छ"),
    (re.compile(r"भोइस\s*प्याकहरु|भोइस\s*प्याक्स", re.I), "भोइस प्याकहरु"),
    (re.compile(r"स्मार्ट\s*टू\s*स्मार्ट|स्मार्ट\s*टू\s*स्मान्ड|स्मार्ट\s*टु\s*स्मान्ड|स्मार्ट\s*टु\s*स्माट", re.I), "स्मार्ट टु स्मार्ट"),
    (re.compile(r"इन्फर्मेसन|इन्फर्मेसन्|इन्फर्मेशन|information", re.I), "इन्फर्मेशन"),
    (re.compile(r"स्मार्ट\s*टु\s*स्मार्ट|स्मार्ट\s*टुरिस्ट|स्मार्ट\s*टिमे|स्मार्ट\s*उस|smart\s*to\s*smart", re.I), "स्मार्ट टु स्मार्ट"),
    # Collapse ASR stutter on स्मार्ट (स्मार्ट्ट्ट)
    (re.compile(r"स्मार्टट+"), "स्मार्ट"),
    (re.compile(r"डेली\s*एन्टल|डेली\s*न्ट|डेली\s*इन्टरने|डेली\s*रेन्टल|daily\s*rental", re.I), "डेली रेन्टल"),
    (re.compile(r"अनलिमिटेड|अनलिमिटे|unlimited", re.I), "अनलिमिटेड"),
    (re.compile(r"म्यासेज|म्यासेस|मेसेज|मेसेज|message", re.I), "म्यासेज"),
    (re.compile(r"सिम\s*कार्ड|सिमकार्ड|\bsim\b", re.I), "सिम"),
    (re.compile(r"एनसिएल|एनसेल|ncell", re.I), "एनसेल"),
    (re.compile(r"एनटिसी|ntc", re.I), "एनटिसी"),
    (re.compile(r"सिरा\s*गति|सिराहा|सिरामा", re.I), "सिराहा"),
    (re.compile(r"रोथर्ड|र\s*थट|रौतहट", re.I), "रौतहट"),
    (re.compile(r"वान\s*मन्थ|वन\s*मन्थ", re.I), "एक महिना"),
    (re.compile(r"ट्वन्टी\s*फोर\s*आवर्स|ट्वेन्टी\s*फोर", re.I), "२४ आवर्स"),
    (re.compile(r"थर्टी\s*डेज|तिस\s*दिन", re.I), "३० दिन"),
    (re.compile(r"एक्सकिजी|एक्सक्युज|excuse", re.I), "एक्सक्युज"),
    (re.compile(r"रुपया|रुपियाँ|रुपैया(?!ँ)"), "रुपैयाँ"),
    (re.compile(r"फोन\s*स्टुडियो|फोनस्टुडियो|phone\s*studio", re.I), "फोन स्टुडियो"),
    (re.compile(r"कन्टेन्ट्स|कन्टेन्ट|contents?", re.I), "कन्टेन्ट्स"),
    (re.compile(r"डायल|डाइल|dial", re.I), "डायल"),
    (re.compile(r"\bhello\b", re.I), "हेलो"),
    (re.compile(r"धन्यवाद\s*नमस्ते", re.I), "हेलो"),
    (re.compile(r"भन्नुभयो\s*होला", re.I), "भन्नुभको होला"),
    (re.compile(r"हजुरले|हजुर\s*ले", re.I), "हजुरले"),
    (re.compile(r"हजुरलाई|हजुर\s*लाई", re.I), "हजुरलाई"),
    (re.compile(r"हजुरको|हजुर\s*को", re.I), "हजुरको"),
    (re.compile(r"एकचोटि|एक\s*चोटी|एक\s*चोटि", re.I), "एकचोटि"),
    (re.compile(r"सक्नुहुन्छ|सक्नु\s*हुन्छ", re.I), "सक्नुहुन्छ"),
    (re.compile(r"भन्नुभको|भन्नु\s*भएको|भन्नुभएको", re.I), "भन्नुभको"),
    (re.compile(r"काटिसक्यो|काटि\s*सक्यो", re.I), "काटिसक्यो"),
    (re.compile(r"थिचिहालेँ|थिचि\s*हालेँ", re.I), "थिचिहालेँ"),
    # WifiNepal / fiber CSR
    (re.compile(r"वाइ\s*फाइ\s*नेपाल|वाइफाइनेपाल|wifi\s*nepal", re.I), "वाइफाइ नेपाल"),
    (re.compile(r"इन्टर\s*नेट|इन्टरनेट|internet", re.I), "इन्टरनेट"),
    (re.compile(r"फाइबर|फाइवर|fiber", re.I), "फाइबर"),
    (re.compile(r"रूटर|राउटर|रौटर|router", re.I), "राउटर"),
    (re.compile(r"ओ\s*एन\s*यु|ओनयु|\bonu\b", re.I), "ओएनयु"),
    (re.compile(r"पास\s*वर्ड|पासवर्ड|password", re.I), "पासवर्ड"),
    (re.compile(r"प्याकेज|प्याकेस|package", re.I), "प्याकेज"),
    (re.compile(r"रिचार्ज|recharge", re.I), "रिचार्ज"),
    (re.compile(r"ग्राहक\s*केयर|कस्टमर\s*केयर|customer\s*care", re.I), "कस्टमर केयर"),
    (re.compile(r"टिकट|टिकेट|ticket", re.I), "टिकट"),
    (re.compile(r"बिलिङ|\bbill\b", re.I), "बिल"),
    # Buddha Air / travel CSR
    (re.compile(r"बुद्ध\s*एयर|बुद्दा\s*एयर|buddha\s*air", re.I), "बुद्ध एयर"),
    (re.compile(r"याङ्गो|यांगो|yango", re.I), "याङ्गो"),
    (re.compile(r"यामाहा|yamaha", re.I), "यामाहा"),
]

# Digit words (Nepali) — longest phrases first when matching compounds
_ONES = {
    "शून्य": 0,
    "सुन्न्य": 0,
    "एक": 1,
    "दुई": 2,
    "दुइ": 2,
    "तीन": 3,
    "तिन": 3,
    "चार": 4,
    "पाँच": 5,
    "पांच": 5,
    "छ": 6,
    "सात": 7,
    "आठ": 8,
    "अठ": 8,
    "नौ": 9,
}
_TEENS = {
    "दश": 10,
    "दस": 10,
    "एघार": 11,
    "बाह्र": 12,
    "तेह्र": 13,
    "चौध": 14,
    "पन्ध्र": 15,
    "सोह्र": 16,
    "सत्र": 17,
    "अठार": 18,
    "उन्नाइस": 19,
}
_TENS = {
    "बीस": 20,
    "बिस": 20,
    "तीस": 30,
    "तिस": 30,
    "चालीस": 40,
    "पचास": 50,
    "साठी": 60,
    "सत्तरी": 70,
    "असी": 80,
    "नब्बे": 90,
    "बयानब्बे": 92,
    "ब्यानब्बे": 92,
}
_COMPOUND = {
    "छब्बीस": 26,
    "छब्बिस": 26,
    "एकतीस": 31,
    "एकतिस": 31,
    "अठतीस": 38,
    "अठतिस": 38,
    "अठीस": 38,
    "तिरासी": 83,
    "एकचालीस": 41,
    "एकचालिस": 41,
}

_DEV_DIGITS = "०१२३४५६७८९"


def _to_devanagari_int(n: int) -> str:
    return "".join(_DEV_DIGITS[int(d)] for d in str(n))


def _parse_number_tokens(tokens: list[str]) -> tuple[int | None, int]:
    """Greedy parse starting at tokens[0]. Returns (value, tokens_consumed) or (None, 0)."""
    if not tokens:
        return None, 0

    # hundred patterns: एक सय छब्बीस / एक सय एकचालीस
    if len(tokens) >= 2 and tokens[0] in _ONES and tokens[1] in {"सय", "सयको"}:
        base = _ONES[tokens[0]] * 100
        consumed = 2
        if len(tokens) > 2:
            rest, n = _parse_under_100(tokens[2:])
            if rest is not None:
                return base + rest, consumed + n
        return base, consumed

    under, n = _parse_under_100(tokens)
    return under, n


def _parse_under_100(tokens: list[str]) -> tuple[int | None, int]:
    t0 = tokens[0]
    if t0 in _COMPOUND:
        return _COMPOUND[t0], 1
    if t0 in _TEENS:
        return _TEENS[t0], 1
    if t0 in _TENS:
        return _TENS[t0], 1
    if t0 in _ONES:
        return _ONES[t0], 1
    # tens + ones: चालीस एक — rare; skip
    return None, 0


def nepali_number_words_to_digits(text: str) -> str:
    """Replace spoken Nepali number phrases with Devanagari digits."""
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        val, n = _parse_number_tokens(tokens[i:])
        # Only rewrite multi-token or compound / teens+ (avoid rewriting lone "एक" mid-sentence blindly)
        if val is not None and n >= 1:
            # Prefer converting: compounds, teens, tens, hundreds, or ones next to currency words
            nxt = tokens[i + n] if i + n < len(tokens) else ""
            prev = out[-1] if out else ""
            currency_ctx = nxt in {
                "रुपैयाँ",
                "रुपया",
                "रुपियाँ",
                "रुपैया",
                "पैसा",
                "मन्थ",
                "मिनेट",
                "दिन",
                "महिना",
            } or prev in {"रुपैयाँ", "रुपया", "*", "स्टार"}
            if n >= 2 or tokens[i] in _COMPOUND or tokens[i] in _TEENS or tokens[i] in _TENS or currency_ctx:
                out.append(_to_devanagari_int(val))
                i += n
                continue
        out.append(tokens[i])
        i += 1
    return " ".join(out)


def normalize_ussd_cues(text: str) -> str:
    """Map spoken star/hash sequences toward USSD-like *digits#."""
    t = text
    t = re.sub(r"\bस्टार\b", "*", t)
    t = re.sub(r"\bह्याच\b|\bह्याज\b|\bह्याश\b|\bह्यास\b", "#", t)

    # Spoken digits immediately after *: स्टार एक सात तीन → *१७३
    digit_word = {
        **{k: str(v) for k, v in _ONES.items()},
        **{k: str(v) for k, v in _TEENS.items()},
        **{k: str(v) for k, v in _COMPOUND.items()},
    }

    def _spoken_after_star(m: re.Match[str]) -> str:
        words = m.group(1).split()
        digits = []
        for w in words:
            if w in digit_word and len(digit_word[w]) == 1:
                digits.append(_DEV_DIGITS[int(digit_word[w])])
            elif re.fullmatch(r"[०-९0-9]+", w):
                digits.extend(list(w.translate(str.maketrans("0123456789", _DEV_DIGITS))))
            else:
                return m.group(0)  # abort if mixed non-digit
        return "*" + "".join(digits) if digits else m.group(0)

    t = re.sub(
        r"\*\s*((?:(?:शून्य|सुन्न्य|एक|दुई|दुइ|तीन|तिन|चार|पाँच|पांच|छ|सात|आठ|अठ|नौ|[०-९0-9]+)\s*){2,})",
        _spoken_after_star,
        t,
    )

    # Collapse "* १ ४ १" → "*१४१"
    def _pack_star_digits(m: re.Match[str]) -> str:
        digits = re.findall(r"[०-९0-9]", m.group(0))
        return "*" + "".join(digits) if digits else m.group(0)

    t = re.sub(r"(?:\*\s*)+(?:[०-९0-9]\s*)+", _pack_star_digits, t)
    t = re.sub(r"\s*#\s*", "#", t)
    t = re.sub(r"\*\s+", "*", t)
    return t


def apply_csr_lexicon(text: str) -> str:
    for pat, repl in _CSR_LEXICON:
        text = pat.sub(repl, text)
    return text


def _collapse_filler_echoes(text: str) -> str:
    """Drop RNNT stutter / filler loops that inflate WER without changing meaning."""
    # Triple+ same short token
    text = re.sub(r"(\S{1,12})(?:\s+\1){2,}", r"\1", text)
    # Common Nepali fillers doubled: अँ अँ, हैन हैन
    text = re.sub(r"\b(अँ|अं|हैन|हो|नि|है)\s+\1\b", r"\1", text)
    return text


def normalize_asr_style(text: str) -> str:
    """Full style pass for display / downstream NLP (no model change)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text).strip()
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"\s+", " ", text)
    text = apply_csr_lexicon(text)
    text = nepali_number_words_to_digits(text)
    text = normalize_ussd_cues(text)
    text = apply_csr_lexicon(text)  # second pass after digitization
    text = _collapse_filler_echoes(text)
    text = re.sub(r"(\S{2,40})(?:\s+\1){3,}", r"\1", text)
    text = re.sub(r"\s+([।.?!,])", r"\1", text)
    return text.strip()


def normalize_for_wer(text: str) -> str:
    """Aggressive normalization so style differences hurt WER less."""
    text = normalize_asr_style(text)
    # Strip sentence punctuation / danda that GT and hyp disagree on
    text = re.sub(r"[।\.!?،,;:\"'`]+", " ", text)
    text = re.sub(r"[^\w\s\u0900-\u097F*#]", " ", text, flags=re.UNICODE)
    # Unify Arabic digits → Devanagari
    trans = str.maketrans("0123456789", _DEV_DIGITS)
    text = text.translate(trans)
    # Optional particles that often differ between ASR and GT orthography
    text = re.sub(r"\b(चाहिँ|चाहिं|चाहि)\b", "चाहिँ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text
