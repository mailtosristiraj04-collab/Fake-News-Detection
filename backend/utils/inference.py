REAL_CUES = {
    "official", "ministry", "government", "department", "commission",
    "agency", "report", "reported", "published", "study", "research",
    "university", "court", "police", "statement", "announced", "release",
    "released", "according", "confirmed", "public", "budget", "findings",
    "survey", "analysis", "timeline", "data", "backed", "researchers","U.S"
}

FAKE_CUES = {
    "secret", "shocking", "miracle", "alien", "conspiracy", "hidden",
    "instantly", "celebrity", "unbelievable", "hoax", "rumor", "rumour",
    "exposed", "machine",
}


def analyze_text_signals(text: str) -> dict:
    tokens = [token.strip(".,!?;:\"'()[]").lower() for token in text.split()]
    filtered_tokens = [token for token in tokens if token]

    real_hits = sum(token in REAL_CUES for token in filtered_tokens)
    fake_hits = sum(token in FAKE_CUES for token in filtered_tokens)
    length_bonus = 1 if len(filtered_tokens) > 120 else 0

    real_score = real_hits + length_bonus
    fake_score = fake_hits
    total = real_score + fake_score

    if total == 0:
        return {"real_probability": 0.5, "fake_probability": 0.5, "real_hits": 0, "fake_hits": 0}

    real_probability = real_score / total
    return {
        "real_probability": float(real_probability),
        "fake_probability": float(1 - real_probability),
        "real_hits": int(real_hits),
        "fake_hits": int(fake_hits),
    }


def blend_prediction_scores(bert_probabilities: dict[str, float], text_signal_scores: dict) -> dict[str, float]:
    bert_real = float(bert_probabilities["REAL"])
    bert_fake = float(bert_probabilities["FAKE"])
    bert_confidence = max(bert_real, bert_fake)

    heuristic_real = text_signal_scores["real_probability"]
    heuristic_fake = text_signal_scores["fake_probability"]

    heuristic_weight = 0.15 if bert_confidence >= 0.80 else 0.30
    bert_weight = 1.0 - heuristic_weight

    blended_real = (bert_real * bert_weight) + (heuristic_real * heuristic_weight)
    blended_fake = (bert_fake * bert_weight) + (heuristic_fake * heuristic_weight)
    total = blended_real + blended_fake

    return {"REAL": blended_real / total, "FAKE": blended_fake / total}


def choose_final_prediction(probabilities: dict[str, float], signal_scores: dict, real_threshold: float) -> tuple[str, dict[str, float]]:
    real_probability = float(probabilities["REAL"])
    fake_probability = float(probabilities["FAKE"])

    if signal_scores["real_hits"] >= 5 and signal_scores["fake_hits"] == 0:
        adjusted_real = max(real_probability, 0.78)
        adjusted_real = min(adjusted_real, 0.92)
        return "REAL", {"REAL": adjusted_real, "FAKE": 1.0 - adjusted_real}

    if signal_scores["real_hits"] >= 3 and signal_scores["fake_hits"] == 0 and real_probability >= 0.10:
        adjusted_real = max(real_probability, 0.70)
        adjusted_real = min(adjusted_real, 0.88)
        return "REAL", {"REAL": adjusted_real, "FAKE": 1.0 - adjusted_real}

    if signal_scores["fake_hits"] >= 2 and signal_scores["real_hits"] == 0 and fake_probability >= 0.55:
        adjusted_fake = max(fake_probability, 0.72)
        return "FAKE", {"REAL": 1.0 - adjusted_fake, "FAKE": adjusted_fake}

    prediction = "REAL" if real_probability >= real_threshold else "FAKE"
    return prediction, probabilities


def compute_confidence_score(probabilities: dict[str, float], signal_scores: dict) -> float:
    base_confidence = max(float(probabilities["REAL"]), float(probabilities["FAKE"]))
    cue_gap = abs(signal_scores["real_hits"] - signal_scores["fake_hits"])
    cue_bonus = min(cue_gap * 0.04, 0.16)

    heuristic_direction = "REAL" if signal_scores["real_probability"] >= signal_scores["fake_probability"] else "FAKE"
    model_direction = "REAL" if probabilities["REAL"] >= probabilities["FAKE"] else "FAKE"
    agreement_bonus = 0.08 if heuristic_direction == model_direction else 0.0

    adjusted_confidence = min(base_confidence + cue_bonus + agreement_bonus, 0.93)
    return float(adjusted_confidence)