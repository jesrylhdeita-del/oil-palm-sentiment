"""Sentiment pipeline for the oil palm farmers' survey.

VADER (Hutto & Gilbert, 2014) extended with a Cebuano lexicon built from the
farmers' own answers, plus aspect assignment, word frequency, close-ended
statistics and evaluation against manual labels.

Run `python sentiment.py` to print every result used in the paper.
"""
import csv
import re
from collections import Counter
from pathlib import Path

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DATA = Path(__file__).parent / "data"
LABELS = ("Positive", "Neutral", "Negative")

VALENCE_PER_WEIGHT = 1.6  # median |valence| of VADER's 7,506-word lexicon
THRESHOLD = 0.05  # compound cut-off recommended by Hutto & Gilbert (2014)
# Cebuano function words mapped to the English words VADER's rules look for.
FUNCTION_WORDS = {"pero": "but", "apan": "but", "dili": "not", "di": "not"}
# Words set to neutral: Cebuano words VADER misreads as English slang
# (po = "pissed off", nag = "to nag", pay), and nouns that only name the
# programme itself, which VADER rates positive ("dugay ang approval").
NEUTRAL_WORDS = ("po", "nag", "pay", "support", "benefits", "approval")
DEFAULT_ASPECT = "General satisfaction"
STOPWORDS = set("""
sa ang nga ug og kay ra lang man pa na ma mag maka naka pag ge gi ka mi me ko ako
akong akung among amo kami nako siya sya sila ani para aron tungod usahay medyo
gyud jud kaayo wala dili di pero apan naa koy pako pakoy da oil palm ok okay
mga about the and to of is it
""".split())

LIKERT = (("very_good", 5), ("good", 4), ("neutral", 3), ("poor", 2), ("very_poor", 1))
BANDS = ((4.21, "Very Good"), (3.41, "Good"), (2.61, "Neutral"), (1.81, "Poor"), (1.0, "Very Poor"))


def load(name):
    with open(DATA / name, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def clean(text):
    """Lowercase, turn , . - into spaces, collapse whitespace (same as the Excel step)."""
    return " ".join(re.sub(r"[,.\-]", " ", (text or "").lower()).split())


def build_term_pattern(terms):
    """One regex for all lexicon terms, longest first. A term matches at the start
    of a word and may run to the end of that word (tabang -> tabangan)."""
    ordered = sorted(terms, key=len, reverse=True)
    return re.compile(r"(?<!\S)(" + "|".join(map(re.escape, ordered)) + r")\S*")


def net_weight(term, lexicon):
    """Weight of a term plus every shorter term found inside it, so a joined
    phrase scores what the Excel formula scored: maybe satisfied (-1) +
    satisfied (+1) = 0; dili lisod (+2) + lisod (-1) = +1."""
    return sum(w for t, w in lexicon.items() if re.search(r"(?<!\S)" + re.escape(t), term))


class CebuanoVader:
    """VADER with the Cebuano lexicon added and misleading words neutralised."""

    def __init__(self, lexicon_rows):
        self.lexicon = {r["term"]: float(r["weight"]) for r in lexicon_rows}
        self.category = {r["term"]: r["category"] for r in lexicon_rows}
        self.pattern = build_term_pattern(self.lexicon)
        self.analyzer = SentimentIntensityAnalyzer()
        for word in NEUTRAL_WORDS:
            self.analyzer.lexicon.pop(word, None)
        self.analyzer.lexicon.update({
            term.replace(" ", "_"): net_weight(term, self.lexicon) * VALENCE_PER_WEIGHT
            for term in self.lexicon
        })

    def prepare(self, text):
        """Cleaned text with lexicon phrases joined into single tokens and Cebuano
        function words translated, ready for VADER."""
        joined = self.pattern.sub(lambda m: m.group(1).replace(" ", "_"), clean(text))
        return " ".join(FUNCTION_WORDS.get(tok, tok) for tok in joined.split())

    def matched_terms(self, text):
        return [m.group(1) for m in self.pattern.finditer(clean(text))]

    def score(self, text):
        return self.analyzer.polarity_scores(self.prepare(text))["compound"]

    def neutral_rule(self, text):
        """Codebook rules from the study's definition of Neutral ("balanced or no
        strong approval or disapproval"). Returns the rule that applies, or ""."""
        if any(self.category[t] == "No opinion" for t in self.matched_terms(text)):
            return "no opinion"
        tokens = self.prepare(text).split()
        valences = [self.analyzer.lexicon.get(t, 0.0) for t in tokens]
        if "but" in tokens and any(v > 0 for v in valences) and any(v < 0 for v in valences):
            return "mixed (pero/apan)"
        return ""

    def analyse(self, text):
        """(compound, sentiment, rule) for one answer."""
        compound = self.score(text)
        rule = self.neutral_rule(text)
        return compound, ("Neutral" if rule else classify(compound)), rule


def classify(compound):
    if compound >= THRESHOLD:
        return "Positive"
    if compound <= -THRESHOLD:
        return "Negative"
    return "Neutral"


def assign_aspect(text, aspect_rows):
    """First keyword (in priority order) found at the start of a word wins."""
    cleaned = clean(text)
    for row in aspect_rows:
        if re.search(r"(?<!\S)" + re.escape(row["keyword"]), cleaned):
            return row["aspect"]
    return DEFAULT_ASPECT


def score_responses(responses, model, aspect_rows):
    """One output row per answer: 99 respondents x 2 questions = 198 rows.
    Blank (unanswered) questions are skipped."""
    out = []
    for r in responses:
        for q in ("q1", "q2"):
            text = r[f"{q}_response"]
            if not text.strip():
                continue
            compound, sentiment, rule = model.analyse(text)
            out.append({
                "respondent_id": r["respondent_id"],
                "question": q.upper(),
                "response": text,
                "prepared_text": model.prepare(text),
                "matched_terms": "; ".join(model.matched_terms(text)),
                "compound": round(compound, 4),
                "neutral_rule": rule,
                "sentiment": sentiment,
                "manual": r[f"{q}_manual"],
                "aspect": assign_aspect(text, aspect_rows),
            })
    return out


def evaluate(actual, predicted):
    """Confusion matrix (rows = manual, columns = predicted) and per-class
    precision, recall and F1, plus accuracy and macro averages."""
    matrix = {a: {p: 0 for p in LABELS} for a in LABELS}
    for a, p in zip(actual, predicted):
        matrix[a][p] += 1
    per_class = {}
    for c in LABELS:
        tp = matrix[c][c]
        fp = sum(matrix[a][c] for a in LABELS) - tp
        fn = sum(matrix[c].values()) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[c] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    accuracy = sum(matrix[c][c] for c in LABELS) / len(actual)
    # Macro average over the classes that occur (as manual label or prediction), as scikit-learn does.
    present = [c for c in LABELS if per_class[c]["support"] or any(matrix[a][c] for a in LABELS)]
    macro = {m: sum(per_class[c][m] for c in present) / len(present) for m in ("precision", "recall", "f1")}
    return {"matrix": matrix, "per_class": per_class, "accuracy": accuracy, "macro": macro}


def interpret(mean):
    return next(label for floor, label in BANDS if mean >= floor)


def close_ended_stats(rows):
    """Weighted mean = sum(f x w) / N per statement, with the 5-point bands."""
    out = []
    for r in rows:
        counts = {k: int(r[k]) for k, _ in LIKERT}
        n = sum(counts.values())
        mean = sum(counts[k] * w for k, w in LIKERT) / n
        out.append({"no": int(r["no"]), "statement": r["statement"], **counts, "n": n,
                    "weighted_mean": round(mean, 2), "interpretation": interpret(round(mean, 2))})
    return out


def word_frequency(texts, top=20):
    """Number of answers that contain each word (stop words removed)."""
    counts = Counter()
    for t in texts:
        counts.update({w for w in clean(t).split() if w not in STOPWORDS and len(w) > 2})
    return counts.most_common(top)


def run():
    responses = load("responses.csv")
    model = CebuanoVader(load("lexicon.csv"))
    scored = score_responses(responses, model, load("aspects.csv"))
    return {"responses": responses, "scored": scored, "model": model,
            "close": close_ended_stats(load("close_ended.csv"))}


def _pct(part, whole):
    return f"{part / whole:.1%}" if whole else "-"


def main():
    res = run()
    scored = res["scored"]
    print(f"Answers scored: {len(scored)}")
    for q in ("Q1", "Q2", None):
        rows = [s for s in scored if q is None or s["question"] == q]
        dist = Counter(s["sentiment"] for s in rows)
        ev = evaluate([s["manual"] for s in rows], [s["sentiment"] for s in rows])
        mean = sum(s["compound"] for s in rows) / len(rows)
        print(f"\n== {q or 'Overall'} (n={len(rows)}), mean compound {mean:.3f}")
        print("  " + ", ".join(f"{c} {dist[c]} ({_pct(dist[c], len(rows))})" for c in LABELS))
        print(f"  accuracy {ev['accuracy']:.1%}, macro P {ev['macro']['precision']:.1%} "
              f"R {ev['macro']['recall']:.1%} F1 {ev['macro']['f1']:.1%}")
        for c in LABELS:
            m = ev["per_class"][c]
            print(f"  {c:<8} P {m['precision']:.1%} R {m['recall']:.1%} F1 {m['f1']:.1%} (n={m['support']})")
        print("  confusion (rows manual, cols predicted):", {a: list(ev["matrix"][a].values()) for a in LABELS})
    wrong = [s for s in scored if s["sentiment"] != s["manual"]]
    print(f"\nDisagreements with manual labels: {len(wrong)}")
    for s in wrong:
        print(f"  {s['respondent_id']} {s['question']} manual={s['manual']} vader={s['sentiment']} "
              f"({s['compound']}{', ' + s['neutral_rule'] if s['neutral_rule'] else ''}) "
              f"| {s['response']} || {s['prepared_text']}")
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    with open(out / "scored_responses.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)
    print(f"\nWrote {out / 'scored_responses.csv'}")


if __name__ == "__main__":
    main()
