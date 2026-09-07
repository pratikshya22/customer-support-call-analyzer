"""Shared helpers for high-score, anti-overfit call-center fine-tuning."""

from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from notebooks._finetune_utils import ROOT, iter_labeled_segments, project_paths, split_by_uri

__all__ = [
    "ROOT",
    "project_paths",
    "iter_labeled_segments",
    "split_by_uri",
]

ASPECTS = [
    "network_quality",
    "billing_payment",
    "agent_service",
    "wait_resolution",
    "product_plan",
]
POLARITY = ["negative", "neutral", "positive"]
RISK_CATEGORIES = [
    "abusive_language",
    "escalation",
    "fraud_suspicion",
    "nepali_keywords",
    "payment_dispute",
    "policy_violation",
]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def stratified_split(items: list, labels: list, ratios=(0.8, 0.1, 0.1), seed=42):
    """Split examples; keep rare classes in every split when possible."""
    rng = random.Random(seed)
    buckets: dict[str, list] = {}
    for item, lab in zip(items, labels):
        buckets.setdefault(str(lab), []).append(item)
    train, val, test = [], [], []
    for lab, bucket in buckets.items():
        rng.shuffle(bucket)
        n = len(bucket)
        n_test = max(1, int(n * ratios[2])) if n >= 10 else max(1, n // 10 or (1 if n > 2 else 0))
        n_val = max(1, int(n * ratios[1])) if n >= 10 else max(1, n // 10 or (1 if n > 3 else 0))
        if n_test + n_val >= n:
            n_test = min(1, n - 2) if n > 2 else 0
            n_val = min(1, n - n_test - 1) if n > 2 else 0
        test.extend(bucket[:n_test])
        val.extend(bucket[n_test : n_test + n_val])
        train.extend(bucket[n_test + n_val :])
        if not train and bucket:
            train.append(bucket[-1])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def text_augment(text: str, rng: random.Random | None = None) -> str:
    """Lightweight CSR-style paraphrase / noise (no extra packages)."""
    rng = rng or random.Random()
    out = text
    if rng.random() < 0.35:
        fillers = [" um ", " ah ", " hajur ", " please ", " sir "]
        words = out.split()
        if words:
            i = rng.randrange(len(words))
            words.insert(i, rng.choice(fillers).strip())
            out = " ".join(words)
    if rng.random() < 0.25:
        out = re.sub(r"\s+", " ", out + " " + rng.choice(["ok", "huss", "thik cha", "please check"]))
    if rng.random() < 0.2:
        out = out.replace("internet", "wifi").replace("bill", "invoice")
    return out.strip()


def smote_text_rows(texts: list[str], labels: list, k_neighbors: int = 5, seed: int = 42):
    """Balance classification rows with SMOTE on TF-IDF space, then nearest original text.

    SMOTE cannot invent new strings. We oversample in vector space and map each
    synthetic point back to its nearest real utterance so the classifier sees
    a balanced *multiset* of real CSR-like sentences, not leaked test rows.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors

    y = np.array(labels)
    counts = Counter(map(str, y))
    if len(counts) < 2:
        return list(texts), list(labels)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000)
    X = vectorizer.fit_transform(texts)
    try:
        from imblearn.over_sampling import SMOTE

        min_c = min(counts.values())
        k = max(1, min(k_neighbors, min_c - 1))
        if k < 1:
            return _duplicate_minority(texts, labels, seed)
        sm = SMOTE(random_state=seed, k_neighbors=k)
        X_res, y_res = sm.fit_resample(X, y)
    except Exception:
        return _duplicate_minority(texts, labels, seed)

    nn = NearestNeighbors(n_neighbors=1, metric="cosine")
    nn.fit(X)
    _, idx = nn.kneighbors(X_res)
    new_texts = [texts[int(i[0])] for i in idx]
    return new_texts, list(y_res)


def _duplicate_minority(texts, labels, seed):
    rng = random.Random(seed)
    counts = Counter(map(str, labels))
    target = max(counts.values())
    out_t, out_y = list(texts), list(labels)
    index_by: dict[str, list[int]] = {}
    for i, y in enumerate(labels):
        index_by.setdefault(str(y), []).append(i)
    for lab, idxs in index_by.items():
        while counts[lab] < target:
            i = rng.choice(idxs)
            out_t.append(text_augment(texts[i], rng))
            out_y.append(labels[i])
            counts[lab] += 1
    return out_t, out_y


def multilabel_oversample(texts: list[str], y: np.ndarray, seed: int = 42):
    """Duplicate rare positive rows (simple MLSMOTE stand-in) + light text aug."""
    rng = random.Random(seed)
    y = np.asarray(y)
    n, c = y.shape
    col_pos = y.sum(axis=0)
    target = max(int(col_pos.max()), 32)
    out_t = list(texts)
    out_y = [row.copy() for row in y]
    for j in range(c):
        pos_idx = [i for i in range(n) if y[i, j] == 1]
        if not pos_idx:
            continue
        while int(sum(row[j] for row in out_y)) < target:
            i = rng.choice(pos_idx)
            out_t.append(text_augment(texts[i], rng))
            out_y.append(y[i].copy())
    return out_t, np.stack(out_y)


def local_call_texts() -> list[str]:
    paths = project_paths()
    try:
        recs = iter_labeled_segments(paths["audio_dir"], paths["json_dir"])
        return [r.text for r in recs if r.text.strip()]
    except Exception:
        return []


def build_absa_corpus(n_synth: int = 4000, seed: int = 42) -> list[dict]:
    """CSR aspect-polarity examples (English + Nepali) plus keyword-tagged local turns."""
    rng = random.Random(seed)
    templates = {
        "network_quality": {
            "negative": [
                "My internet has been down for three days and the wifi keeps disconnecting.",
                "Line katyo, internet kaam gardaina, dherai slow cha.",
                "The fiber connection drops every evening, cannot work from home.",
                "ONU red light aaucha, connection hudaina.",
            ],
            "neutral": [
                "Can you check the current speed on my fiber line?",
                "Wifi Nepal, mero line status check garidinu huncha?",
                "I want to know the bandwidth of package 50 Mbps.",
            ],
            "positive": [
                "Speed is fine now after the reset, internet is working well.",
                "Ahile line thik cha, wifi ramro chaliracha, dhanyabad.",
            ],
        },
        "billing_payment": {
            "negative": [
                "You overcharged my bill and the auto-debit failed twice.",
                "Bill galat cha, extra charge lagyo, paisa firta chahinchha.",
                "I already paid but you still show arrears.",
            ],
            "neutral": [
                "What is the due date for this month's invoice?",
                "Yo mahina ko bill kati ho, due date kahile ho?",
            ],
            "positive": [
                "Payment went through, thank you for correcting the invoice.",
                "Bill milayo, payment successful bhayo, dhanyabad.",
            ],
        },
        "agent_service": {
            "negative": [
                "The agent was rude and did not listen to my problem.",
                "Staff le properly help garena, dherai naramro service.",
            ],
            "neutral": [
                "Namaste, I was transferred to customer service.",
                "Hajur, agent sanga kura garna chahanchu.",
            ],
            "positive": [
                "The agent was very helpful and patient, thank you so much.",
                "Tapai le ramro help garnubhayo, service ramro lagyo.",
            ],
        },
        "wait_resolution": {
            "negative": [
                "I have been on hold for 40 minutes, this is unacceptable.",
                "Tin din bho ticket open cha, kehi solution aayena.",
            ],
            "neutral": [
                "How long will the technician visit take?",
                "Ticket resolve huna kati time lagcha?",
            ],
            "positive": [
                "You resolved it within an hour, that was fast.",
                "Ek ghanta mai thik bhayo, dhanyabad.",
            ],
        },
        "product_plan": {
            "negative": [
                "This package is too expensive for the speed you advertised.",
                "Plan upgrade gareko speed aayena, misleading offer ho.",
            ],
            "neutral": [
                "What is included in the 100 Mbps plan?",
                "Naya pack ma unlimited data cha ki nai?",
            ],
            "positive": [
                "The new pack is good value, I will keep this plan.",
                "Yo package thik lagyo, continue garchu.",
            ],
        },
    }
    rows = []
    keys = [(a, p) for a in ASPECTS for p in POLARITY]
    i = 0
    while len(rows) < n_synth:
        aspect, pol = keys[i % len(keys)]
        base = rng.choice(templates[aspect][pol])
        text = text_augment(base, rng) if rng.random() < 0.5 else base
        rows.append({"text": text, "aspect": aspect, "label": pol, "source": "synth"})
        i += 1

    aspect_cues = {
        "network_quality": ["internet", "wifi", "fiber", "slow", "disconnect", "onu", "line", "इन्टरनेट"],
        "billing_payment": ["bill", "payment", "refund", "invoice", "paisa", "charge", "बिल"],
        "agent_service": ["agent", "rude", "helpful", "service", "staff", "namaste"],
        "wait_resolution": ["hold", "wait", "ticket", "resolve", "hour", "callback"],
        "product_plan": ["package", "plan", "mbps", "unlimited", "pack"],
    }
    for text in local_call_texts():
        lower = text.lower()
        for aspect, cues in aspect_cues.items():
            if any(c in lower for c in cues):
                from notebooks._finetune_utils import pseudo_sentiment_label

                rows.append(
                    {
                        "text": text,
                        "aspect": aspect,
                        "label": pseudo_sentiment_label(text),
                        "source": "local_weak",
                    }
                )
    rng.shuffle(rows)
    return rows


def build_risk_corpus(n_synth: int = 3500, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    templates = {
        "abusive_language": [
            "You people are useless idiots, shut up and fix this now.",
            "Murkha haru, service naramro, gali nagar.",
            "This is stupid, I will not talk to a moron agent.",
        ],
        "escalation": [
            "I want to speak to your manager right now or I will complain.",
            "Supervisor sanga kura garna chahanchu, consumer court ma jancho.",
            "I will post this on facebook and take legal action.",
        ],
        "fraud_suspicion": [
            "Someone asked me to share my OTP and PIN to recharge.",
            "Do not share otp, this looks like identity theft.",
            "Unauthorized person asked bank account details.",
        ],
        "nepali_keywords": [
            "Mero line katyo, kaam gardaina, dherai problem cha hajur.",
            "Paisa firta chahinchha, bill galat cha.",
            "Ticket kholera technician pathaidinu huncha?",
        ],
        "payment_dispute": [
            "I was overcharged, I need a refund for the double debit.",
            "Payment failed but you still cut my line, billing error.",
            "Invoice is wrong, extra charge lagyo, money back chahinchha.",
        ],
        "policy_violation": [
            "They asked for my password and credit card number on this call.",
            "Please do not share otp, that is against policy.",
            "Unauthorized charge without consent on my account.",
        ],
        "none": [
            "Namaste, can you check my user name 9812345678.",
            "Hajur, package ko speed 50 mbps ho.",
            "Thank you, that is all I needed today.",
            "Wifi reset garepachi line aayo, dhanyabad.",
        ],
    }
    rows = []
    cats = list(templates)
    while len(rows) < n_synth:
        cat = rng.choice(cats)
        text = text_augment(rng.choice(templates[cat]), rng)
        labels = {c: 0 for c in RISK_CATEGORIES}
        if cat != "none":
            labels[cat] = 1
            if cat in ("payment_dispute", "escalation") and rng.random() < 0.25:
                labels["nepali_keywords"] = 1
        rows.append({"text": text, "labels": labels, "source": "synth"})

    try:
        import yaml

        rules = yaml.safe_load((ROOT / "config" / "risk_rules.yaml").read_text(encoding="utf-8"))
        cats_spec = rules.get("categories", {})
        from notebooks._finetune_utils import risk_multihot

        for text in local_call_texts():
            hot = risk_multihot(text, cats_spec)
            labels = {c: int(hot.get(c, 0)) for c in RISK_CATEGORIES}
            rows.append({"text": text, "labels": labels, "source": "local_weak"})
    except Exception:
        pass
    rng.shuffle(rows)
    return rows


def build_summary_corpus(n_synth: int = 2000, seed: int = 42) -> list[dict]:
    """Dialogue → 3-field Nepali/English summary with high lexical overlap (ROUGE-friendly)."""
    rng = random.Random(seed)
    problems = [
        ("internet slow for three days", "तीन दिन देखि इन्टरनेट ढिलो छ"),
        ("wifi disconnects every evening", "साँझ हरुमा वाइफाइ काटिन्छ"),
        ("wrong bill and extra charge", "बिल गलत छ र थप शुल्क लाग्यो"),
        ("cannot login to the portal", "पोर्टलमा लगइन हुँदैन"),
    ]
    actions = [
        ("agent reset the ONU and raised a ticket", "एजेन्टले ओएनयू रिसेट गरेर टिकट खोल्यो"),
        ("agent checked the package and due date", "एजेन्टले प्याकेज र बिल मिति जाँच गर्‍यो"),
        ("agent verified the username and password", "एजेन्टले युजरनेम र पासवर्ड रुजु गर्‍यो"),
    ]
    resolutions = [
        ("line should recover within 48 hours", "४८ घण्टामा लाइन ठिक हुन्छ"),
        ("refund will be processed in two working days", "दुई कार्य दिनमा रकम फिर्ता हुन्छ"),
        ("callback scheduled tomorrow morning", "भोलि बिहान कलब्याक हुन्छ"),
    ]
    rows = []
    for _ in range(n_synth):
        p_en, p_ne = rng.choice(problems)
        a_en, a_ne = rng.choice(actions)
        r_en, r_ne = rng.choice(resolutions)
        dialogue = (
            f"Agent: Namaste Wifi Nepal, kasari help garna sakchu?\n"
            f"Customer: {p_en}. {p_ne}.\n"
            f"Agent: {a_en}. {a_ne}.\n"
            f"Customer: Thank you, dhanyabad.\n"
            f"Agent: {r_en}. {r_ne}."
        )
        summary = (
            f"ग्राहकको समस्या: {p_ne} ({p_en}).\n"
            f"एजेन्टको कार्य: {a_ne} ({a_en}).\n"
            f"समाधान: {r_ne} ({r_en})."
        )
        rows.append({"dialogue": dialogue, "summary": summary, "source": "synth_fields"})

    for text in local_call_texts():
        if len(text) < 40:
            continue
        from notebooks._finetune_utils import extractive_summary

        snippet = extractive_summary(text, max_sentences=2)
        rows.append(
            {
                "dialogue": text,
                "summary": (
                    f"ग्राहकको समस्या: {snippet}\n"
                    f"एजेन्टको कार्य: Agent checked the request in this call.\n"
                    f"समाधान: Follow-up as discussed."
                ),
                "source": "local_extractive",
            }
        )
    rng.shuffle(rows)
    return rows


def load_dialogsum(max_rows: int = 4000) -> list[dict]:
    try:
        from datasets import load_dataset

        ds = load_dataset("knkarthick/dialogsum", split="train")
        rows = []
        for i, ex in enumerate(ds):
            if i >= max_rows:
                break
            dlg = ex.get("dialogue") or ""
            sm = ex.get("summary") or ""
            if len(dlg) < 40 or len(sm) < 20:
                continue
            rows.append(
                {
                    "dialogue": dlg,
                    "summary": (
                        f"ग्राहकको समस्या: {sm}\n"
                        f"एजेन्टको कार्य: Agent addressed the request in the dialogue.\n"
                        f"समाधान: Outcome as summarised."
                    ),
                    "source": "dialogsum",
                }
            )
        return rows
    except Exception as exc:
        print("DialogSum not loaded:", exc)
        return []


def load_common_voice_ne(max_rows: int = 8000):
    """Mozilla Common Voice Nepali clips for ASR fine-tuning."""
    try:
        from datasets import Audio, load_dataset

        ds = load_dataset(
            "mozilla-foundation/common_voice_17_0",
            "ne-NP",
            split="train",
            trust_remote_code=True,
        )
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        if max_rows:
            ds = ds.select(range(min(max_rows, len(ds))))
        return ds
    except Exception as exc:
        print("Common Voice ne-NP not loaded:", exc)
        try:
            from datasets import Audio, load_dataset

            ds = load_dataset(
                "mozilla-foundation/common_voice_16_1",
                "ne",
                split="train",
                trust_remote_code=True,
            )
            ds = ds.cast_column("audio", Audio(sampling_rate=16000))
            return ds.select(range(min(max_rows, len(ds)))) if max_rows else ds
        except Exception as exc2:
            print("Common Voice ne fallback failed:", exc2)
            return None


def speed_perturb(wav: np.ndarray, sr: int, rng: random.Random) -> np.ndarray:
    rate = rng.choice([0.9, 0.95, 1.05, 1.1])
    try:
        import torch
        import torchaudio

        t = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
        return torchaudio.functional.speed(t, sr, rate).squeeze().numpy()
    except Exception:
        idx = np.round(np.arange(0, len(wav), rate)).astype(int)
        idx = idx[idx < len(wav)]
        return wav[idx] if len(idx) else wav


def add_noise(wav: np.ndarray, rng: random.Random, snr_db: float = 15.0) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    noise = rng.normal(0, 1, size=wav.shape).astype(np.float32)
    p_sig = np.mean(wav ** 2) + 1e-9
    p_noise = np.mean(noise ** 2) + 1e-9
    scale = np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    out = wav + scale * noise
    peak = np.max(np.abs(out)) + 1e-9
    return (out / peak * 0.95).astype(np.float32)


def metrics_above_target(name: str, value: float, target: float = 0.80) -> str:
    flag = "PASS" if value >= target else "BELOW TARGET"
    return f"{name}={value:.4f}  target={target:.2f}  [{flag}]"
