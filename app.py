"""Streamlit dashboard: oil palm farmers' sentiment on Department of Agriculture benefits.

Run locally: streamlit run app.py
"""
import altair as alt
import pandas as pd
import streamlit as st

from sentiment import (LABELS, THRESHOLD, VALENCE_PER_WEIGHT, CebuanoVader, classify, clean,
                       evaluate, load, run, word_frequency)

# Polarity is diverging: blue (positive) / gray midpoint (neutral) / red (negative).
COLORS = {"Positive": "#257de0", "Neutral": "#a3a3a3", "Negative": "#ec4647"}
SCALE = alt.Scale(domain=list(LABELS), range=[COLORS[s] for s in LABELS])
ORDER = {s: i for i, s in enumerate(LABELS)}
QUESTIONS = {"Both questions": None, "Q1 Experience": "Q1", "Q2 Challenges": "Q2"}
QUESTION_TEXT = {
    "Q1": "How would you describe your experience with the benefits you received from the DA?",
    "Q2": "What specific challenges did you encounter in receiving or accessing the benefits?",
}

st.set_page_config(page_title="Oil Palm Farmers' Sentiment on DA Benefits", layout="wide")


@st.cache_data
def load_results():
    res = run()
    return pd.DataFrame(res["scored"]), pd.DataFrame(res["close"]), pd.DataFrame(load("lexicon.csv"))


@st.cache_resource
def get_model():
    return CebuanoVader(load("lexicon.csv"))


def legend():
    return alt.Legend(orient="top", title=None, symbolType="square")


def band_axis():
    """Category axis that shows every label (Vega hides overlapping ones by default)."""
    return alt.Axis(labelLimit=380, labelOverlap=False, labelPadding=6, ticks=False, domain=False)


def share_chart(df, group):
    """100% stacked bar of sentiment share per group, labels inside segments."""
    counts = df.groupby([group, "sentiment"]).size().reset_index(name="n")
    counts["order"] = counts["sentiment"].map(ORDER)
    base = (alt.Chart(counts)
            .transform_joinaggregate(total="sum(n)", groupby=[group])
            .transform_calculate(pct="datum.n / datum.total")
            .transform_stack(stack="pct", groupby=[group], as_=["x0", "x1"], sort=[alt.SortField("order")])
            .transform_calculate(mid="(datum.x0 + datum.x1) / 2"))
    bars = base.mark_bar(stroke="white", strokeWidth=2).encode(
        x=alt.X("x0:Q", title=None, axis=alt.Axis(format="%", grid=False, tickCount=5)), x2="x1:Q",
        y=alt.Y(f"{group}:N", title=None, axis=band_axis()),
        color=alt.Color("sentiment:N", scale=SCALE, legend=legend()),
        tooltip=[alt.Tooltip(f"{group}:N"), "sentiment:N", alt.Tooltip("n:Q", title="answers"),
                 alt.Tooltip("pct:Q", title="share", format=".1%")])
    text = base.transform_filter("datum.pct >= 0.06").mark_text(fontWeight="bold").encode(
        x="mid:Q", y=f"{group}:N", text=alt.Text("pct:Q", format=".1%"),
        color=alt.condition(alt.datum.sentiment == "Neutral", alt.value("#191919"), alt.value("white")))
    return (bars + text).properties(height=alt.Step(56))


def aspect_chart(df):
    counts = df.groupby(["aspect", "sentiment"]).size().reset_index(name="n")
    counts["order"] = counts["sentiment"].map(ORDER)
    neg = counts[counts.sentiment == "Negative"].set_index("aspect")["n"]
    total = counts.groupby("aspect")["n"].sum()
    sort = sorted(total.index, key=lambda a: (-neg.get(a, 0), -total[a]))
    return alt.Chart(counts).mark_bar(stroke="white", strokeWidth=2).encode(
        x=alt.X("n:Q", title="Number of answers", stack="zero", axis=alt.Axis(tickCount=8)),
        y=alt.Y("aspect:N", title=None, sort=sort, axis=band_axis()),
        color=alt.Color("sentiment:N", scale=SCALE, legend=legend()),
        order=alt.Order("order:Q"),
        tooltip=["aspect:N", "sentiment:N", alt.Tooltip("n:Q", title="answers")],
    ).properties(height=alt.Step(30))


def word_chart(words):
    bars = alt.Chart(words).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("answers:Q", title="Number of answers containing the word", axis=alt.Axis(tickCount=8)),
        y=alt.Y("word:N", title=None, sort=list(words["word"]), axis=band_axis()),
        color=alt.Color("polarity:N", scale=SCALE, legend=alt.Legend(orient="top", title="Polarity of the word")),
        tooltip=["word:N", "answers:Q", "polarity:N"])
    labels = bars.mark_text(align="left", dx=4, color="#191919").encode(text="answers:Q", color=alt.value("#191919"))
    return (bars + labels).properties(height=alt.Step(26))


def mean_chart(close):
    """Dot plot: the 1-5 scale has no zero, so bars would exaggerate."""
    dots = alt.Chart(close).mark_point(filled=True, size=140, color="#2370cd", opacity=1).encode(
        x=alt.X("weighted_mean:Q", title="Weighted mean (1 = Very Poor, 5 = Very Good)",
                scale=alt.Scale(domain=[1, 5]), axis=alt.Axis(tickCount=9)),
        y=alt.Y("short:N", title=None, sort=list(close.sort_values("weighted_mean", ascending=False)["short"]),
                axis=band_axis()),
        tooltip=["statement:N", "weighted_mean:Q", "interpretation:N", "n:Q"])
    labels = dots.mark_text(align="left", dx=10, color="#191919").encode(
        text=alt.Text("weighted_mean:Q", format=".2f"))
    return (dots + labels).properties(height=alt.Step(32))


def distribution_table(df):
    rows = []
    for q in sorted(df["question"].unique()) + ["All"]:
        part = df if q == "All" else df[df.question == q]
        dist = part["sentiment"].value_counts()
        rows.append({"Question": q, "Answers": len(part), "Mean compound": round(part["compound"].mean(), 3),
                     **{s: f"{dist.get(s, 0)} ({dist.get(s, 0) / len(part):.1%})" for s in LABELS}})
    return pd.DataFrame(rows)


def tab_sentiment(df):
    st.subheader("Sentiment distribution")
    view = df.assign(group=df["question"].map({"Q1": "Q1 Experience", "Q2": "Q2 Challenges"}))
    st.altair_chart(share_chart(view, "group"))
    st.dataframe(distribution_table(df), hide_index=True)
    for q in sorted(df["question"].unique()):
        st.caption(f"**{q}:** {QUESTION_TEXT[q]}")


def tab_aspects(df):
    st.subheader("Aspect-based sentiment")
    st.caption("Each answer is assigned to the first aspect keyword it contains (priority order). "
               "Sorted by number of negative answers.")
    st.altair_chart(aspect_chart(df))
    table = pd.crosstab(df["aspect"], df["sentiment"]).reindex(columns=list(LABELS), fill_value=0)
    table["Total"] = table.sum(axis=1)
    table["% Positive"] = (table["Positive"] / table["Total"]).map("{:.0%}".format)
    table["% Negative"] = (table["Negative"] / table["Total"]).map("{:.0%}".format)
    st.dataframe(table.sort_values("Total", ascending=False))


def tab_words(df, model):
    st.subheader("Most frequent words")
    st.caption("Stop words (sa, ang, nga, ug, kay ...) removed. Colour shows how the lexicon scores the word.")
    top = st.slider("Number of words", 10, 30, 15)
    words = pd.DataFrame(word_frequency(df["response"], top), columns=["word", "answers"])
    words["polarity"] = words["word"].map(lambda w: classify(model.score(w)))
    st.altair_chart(word_chart(words))


def tab_close(close):
    st.subheader("Close-ended assessment (Part II)")
    n_all = close["n"].sum()
    overall = sum(close[k].sum() * w for k, w in (("very_good", 5), ("good", 4), ("neutral", 3),
                                                   ("poor", 2), ("very_poor", 1))) / n_all
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall weighted mean", f"{overall:.2f}")
    c2.metric("Very Good + Good", f"{(close.very_good.sum() + close.good.sum()) / n_all:.1%}")
    c3.metric("Poor + Very Poor", f"{(close.poor.sum() + close.very_poor.sum()) / n_all:.1%}")
    st.altair_chart(mean_chart(close.assign(short=close["statement"].str.split(" \\(").str[0])))
    st.dataframe(close.drop(columns=["no"]), hide_index=True)
    st.caption("Weighted mean = Σ(f × w) / N, with w = 5 (Very Good) to 1 (Very Poor). "
               "Bands: 4.21–5.00 Very Good · 3.41–4.20 Good · 2.61–3.40 Neutral · 1.81–2.60 Poor · 1.00–1.80 Very Poor.")


def tab_evaluation(df):
    st.subheader("Performance evaluation (VADER vs. manual labels)")
    ev = evaluate(df["manual"].tolist(), df["sentiment"].tolist())
    c = st.columns(4)
    c[0].metric("Accuracy", f"{ev['accuracy']:.1%}")
    c[1].metric("Precision (macro)", f"{ev['macro']['precision']:.1%}")
    c[2].metric("Recall (macro)", f"{ev['macro']['recall']:.1%}")
    c[3].metric("F1-score (macro)", f"{ev['macro']['f1']:.1%}")
    left, right = st.columns(2)
    left.markdown("**Confusion matrix** (rows = manual label, columns = VADER)")
    left.dataframe(pd.DataFrame(ev["matrix"]).T.reindex(columns=list(LABELS)))
    right.markdown("**Per-class metrics**")
    right.dataframe(pd.DataFrame(ev["per_class"]).T.style.format(
        {"precision": "{:.1%}", "recall": "{:.1%}", "f1": "{:.1%}", "support": "{:.0f}"}))
    wrong = df[df.sentiment != df.manual][["respondent_id", "question", "response", "manual",
                                           "sentiment", "compound", "neutral_rule"]]
    st.markdown(f"**Disagreements ({len(wrong)})**")
    st.dataframe(wrong, hide_index=True)
    st.caption("The lexicon was built from these same answers, so these figures are in-sample; "
               "accuracy on new answers is expected to be lower.")


def try_sentence(model):
    st.markdown("**Try an answer**: see each processing step.")
    text = st.text_input("Answer in Cebuano or English", "Dali ra ang application pero dugay ang final approval")
    if not text.strip():
        return
    compound, sentiment, rule = model.analyse(text)
    tokens = model.prepare(text).split()
    st.markdown(f"1. Cleaned: `{clean(text)}`\n2. Prepared for VADER: `{' '.join(tokens)}`")
    valences = pd.DataFrame([(t, model.analyzer.lexicon.get(t, 0.0)) for t in tokens], columns=["token", "valence"])
    st.dataframe(valences[valences.valence != 0], hide_index=True)
    st.markdown(f"3. Compound score: **{compound:.4f}** → **{sentiment}**" + (f" (rule: {rule})" if rule else ""))


def tab_method(df, lexicon, model):
    st.subheader("Data and method")
    st.markdown(f"""
1. **Encoding**: paper questionnaires typed into Excel, one row per respondent (R001–R099).
2. **Cleaning**: lowercase; commas, periods and hyphens replaced by spaces; extra spaces removed.
3. **Lexicon matching**: {len(lexicon)} Cebuano/English terms from the farmers' own answers. Multi-word terms
   are joined into one token (`wala koy nadawat` → `wala_koy_nadawat`); *pero/apan* → *but*, *dili/di* → *not*.
4. **VADER scoring**: each term's valence = Excel weight × {VALENCE_PER_WEIGHT} (median VADER word strength).
   VADER sums the valences and normalises: compound = x / √(x² + 15).
5. **Classification**: compound ≥ {THRESHOLD} Positive, ≤ −{THRESHOLD} Negative, otherwise Neutral.
   Answers with a *no opinion* term, or with positive and negative words joined by *pero/apan*, are Neutral.
6. **Aspect**: first matching keyword from the aspect list (priority order).
7. **Evaluation**: VADER labels compared with manual labels (accuracy, precision, recall, F1).
""")
    try_sentence(model)
    st.markdown("**Dataset** (one row per answer)")
    st.dataframe(df, hide_index=True)
    st.download_button("Download scored answers (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "scored_responses.csv", "text/csv")
    st.markdown("**Lexicon**")
    st.dataframe(lexicon, hide_index=True)


def main():
    scored, close, lexicon = load_results()
    model = get_model()
    st.title("Oil Palm Farmers' Sentiment on DA Benefits")
    st.caption("Bunawan, Agusan del Sur · 99 respondents · VADER sentiment analysis with a Cebuano lexicon")
    choice = st.segmented_control("Question", list(QUESTIONS), default="Both questions") or "Both questions"
    q = QUESTIONS[choice]
    df = scored if q is None else scored[scored.question == q]
    dist = df["sentiment"].value_counts()
    cols = st.columns(5)
    cols[0].metric("Respondents", scored["respondent_id"].nunique())
    cols[1].metric("Answers analysed", len(df))
    for col, s in zip(cols[2:], LABELS):
        col.metric(f"{s} ({dist.get(s, 0)} answers)", f"{dist.get(s, 0) / len(df):.1%}")
    tabs = st.tabs(["Sentiment", "Aspects", "Word frequency", "Close-ended", "Evaluation", "Data & method"])
    with tabs[0]:
        tab_sentiment(df)
    with tabs[1]:
        tab_aspects(df)
    with tabs[2]:
        tab_words(df, model)
    with tabs[3]:
        tab_close(close)
    with tabs[4]:
        tab_evaluation(df)
    with tabs[5]:
        tab_method(df, lexicon, model)


main()
