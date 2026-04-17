from __future__ import annotations

import re
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from gensim import corpora, models
from gensim.models.coherencemodel import CoherenceModel
from gensim.models.phrases import Phrases, Phraser
from matplotlib.patches import Circle
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(
    page_title="Political Topic Modeling Dashboard",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

LEADERS = {
    "Piyush Goyal": {"role": "Ruling", "color": "#D97706"},
    "Sanjay Raut": {"role": "Opposition", "color": "#0F766E"},
}
MAX_WORDS = 24
DEFAULT_TOP_N = 10
DEFAULT_THRESHOLD = 0.12
K_RANGE = range(3, 7)
FLOWCHART_PATH = Path("artifacts/topic_modeling_pipeline_flowchart.svg")
CUSTOM_STOPWORDS = set(
    """
    say said says tell told speak spoke address addressed claim claimed claims reply replied announce
    announced call calls calling urge urges urged slam slams slammed meet meets meeting visit visits visited
    launch launches launched hold holds held begin begins began conclude concludes concluded amid latest live
    breaking update updates today yesterday tomorrow week month year years day days news report reported
    reporter article story india indian country nation national government govt minister ministry leader
    leaders party political opposition ruling union honble people public mr mrs shri ji new first last
    way make made get got going come came take took many much lot very well still already yet never always
    often thing things something anything someone anyone need want like know look give put let mean seem try
    keep use used using show shown showed now com co air et ani dd ndtv hindu moneycontrol news18 yourstory
    economic times mint express in on for
    """
    .split()
)


def inject_styles() -> None:
    # UPDATED: Replaced hardcoded light colors with Streamlit's native CSS variables 
    # so the text is always highly visible in both Dark and Light modes.
    st.markdown(
        """
        <style>
        .stApp {
            background-color: var(--background-color);
            background-image:
                radial-gradient(circle at top left, rgba(217,119,6,.12), transparent 28%),
                radial-gradient(circle at top right, rgba(15,118,110,.12), transparent 30%);
        }
        [data-testid="stSidebar"] { 
            background-color: var(--secondary-background-color); 
            background-image: linear-gradient(180deg, rgba(0,0,0,0.02) 0%, transparent 100%);
        }
        [data-testid="stMetric"] {
            background-color: var(--secondary-background-color); 
            border: 1px solid var(--faded-text-10);
            border-radius: 18px; padding: 14px 16px; 
            box-shadow: 0 8px 24px rgba(0,0,0,.04);
        }
        .hero {
            background-color: var(--secondary-background-color);
            border: 1px solid var(--faded-text-10); border-radius: 24px; padding: 28px 30px 22px;
            box-shadow: 0 12px 32px rgba(0,0,0,.05); margin-bottom: 1rem;
        }
        .hero-subtitle {
            letter-spacing:.12em; text-transform:uppercase; font-size:.78rem; 
            color: var(--faded-text-60); font-weight:700; margin-bottom:.5rem;
        }
        .hero-title {
            font-size:2.1rem; line-height:1.15; color: var(--text-color); 
            font-weight:800; margin-bottom:.65rem;
        }
        .hero-text {
            color: var(--text-color); opacity: 0.85; line-height:1.6; max-width:64rem;
        }
        .chip {
            display: inline-block; margin: .18rem .32rem .18rem 0; padding: .34rem .72rem; border-radius: 999px;
            border: 1px solid var(--faded-text-20); font-size: .87rem; font-weight: 600; color: var(--text-color);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def candidate_paths() -> list[Path]:
    cwd = Path.cwd()
    return [
        cwd / "Scraped_Data.csv",
        cwd / "Scraped_data.csv",
        cwd.parent / "Scraped_Data.csv",
        cwd.parent / "Scraped_data.csv",
        Path(r"Scraped_Data.csv"),
        Path(r"Scraped_data.csv"),
    ]


def find_csv() -> Path | None:
    for path in candidate_paths():
        if path.exists():
            return path
    return None


def extract_source(title: str) -> str:
    return str(title).rsplit(" - ", 1)[-1].strip() if " - " in str(title) else "Unknown"


def strip_source(title: str) -> str:
    return str(title).rsplit(" - ", 1)[0].strip() if " - " in str(title) else str(title).strip()


def raw_tokens(text: str) -> list[str]:
    return [w for w in re.sub(r"[^a-zA-Z\s]", " ", str(text).lower()).split() if w]


@st.cache_data(show_spinner=False)
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = {"leader", "title"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    df = df.copy()
    df["leader"] = df["leader"].astype(str).str.strip()
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df = df[df["leader"].isin(LEADERS) & df["title"].ne("")].copy()
    df["source"] = df["title"].apply(extract_source)
    df["headline"] = df["title"].apply(strip_source)
    df["key"] = df["headline"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["leader", "key"]).reset_index(drop=True)
    if "date" in df.columns:
        df["parsed_date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
        df["display_date"] = df["parsed_date"].dt.strftime("%d %b %Y").fillna(df["date"].astype(str))
    else:
        df["parsed_date"] = pd.NaT
        df["display_date"] = "Unknown"
    return df


def build_stopwords(df: pd.DataFrame) -> set[str]:
    dynamic = set()
    for leader in df["leader"].unique():
        dynamic.update(raw_tokens(leader))
    for source in df["source"].unique():
        dynamic.update(raw_tokens(source))
    return set(ENGLISH_STOP_WORDS) | CUSTOM_STOPWORDS | dynamic


def normalize(text: str, stopwords: set[str]) -> list[str]:
    text = re.sub(r"[^a-zA-Z\s]", " ", str(text).lower())
    text = re.sub(r"\s+", " ", text).strip()
    return [w for w in text.split() if len(w) >= 3 and w not in stopwords]


def build_dictionary(token_lists: list[list[str]]) -> tuple[corpora.Dictionary, list[list[tuple[int, int]]]]:
    dictionary = corpora.Dictionary(token_lists)
    dictionary.filter_extremes(no_below=3, no_above=0.75)
    return dictionary, [dictionary.doc2bow(tokens) for tokens in token_lists]


def run_sweep(token_lists: list[list[str]]) -> list[tuple[int, float, Any, corpora.Dictionary, list[list[tuple[int, int]]]]]:
    dictionary, corpus = build_dictionary(token_lists)
    if not len(dictionary):
        raise ValueError("The vocabulary is empty after preprocessing.")
    results = []
    for k in K_RANGE:
        lda = models.LdaModel(corpus=corpus, id2word=dictionary, num_topics=k, random_state=42, passes=8, alpha="auto")
        score = CoherenceModel(model=lda, texts=token_lists, dictionary=dictionary, coherence="c_v", processes=1).get_coherence()
        results.append((k, float(score), lda, dictionary, corpus))
    return results


def best_model(token_lists: list[list[str]]) -> tuple[int, float, Any, corpora.Dictionary, list[list[tuple[int, int]]]]:
    return max(run_sweep(token_lists), key=lambda item: item[1])


def topic_words(model: Any, topn: int = MAX_WORDS) -> list[list[str]]:
    return [[w for w, _ in model.show_topic(tid, topn=topn)] for tid in range(model.num_topics)]


def pretty(term: str) -> str:
    return term.replace("_", " ")


def topic_label(words: list[str]) -> str:
    return " / ".join(pretty(w).title() for w in words[:3])


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return 0.0 if not (sa or sb) else len(sa & sb) / len(sa | sb)


def match_topics(topics_a: list[list[str]], topics_b: list[list[str]], threshold: float) -> dict[str, Any]:
    candidates = []
    for (i, ta), (j, tb) in product(enumerate(topics_a), enumerate(topics_b)):
        sim = jaccard(ta, tb)
        if sim >= threshold:
            candidates.append((sim, i, j, sorted(set(ta) & set(tb))))
    candidates.sort(reverse=True)
    used_a, used_b, matches = set(), set(), []
    for sim, i, j, overlap in candidates:
        if i in used_a or j in used_b:
            continue
        matches.append({"topic_a": i, "topic_b": j, "similarity": sim, "overlap": overlap})
        used_a.add(i)
        used_b.add(j)
    return {
        "matches": matches,
        "unique_a": [i for i in range(len(topics_a)) if i not in used_a],
        "unique_b": [j for j in range(len(topics_b)) if j not in used_b],
    }


def assign_topics(df_leader: pd.DataFrame, token_lists: list[list[str]], corpus: list[list[tuple[int, int]]], model: Any) -> tuple[pd.DataFrame, dict[int, list[dict[str, Any]]]]:
    docs = df_leader.copy().reset_index(drop=True)
    dominant, scores = [], []
    reps = {tid: [] for tid in range(model.num_topics)}
    for idx, bow in enumerate(corpus):
        dist = sorted(model.get_document_topics(bow, minimum_probability=0), key=lambda x: x[1], reverse=True)
        topic_id, score = dist[0]
        dominant.append(topic_id)
        scores.append(float(score))
        reps[topic_id].append(
            {
                "headline": docs.loc[idx, "headline"],
                "source": docs.loc[idx, "source"],
                "date": docs.loc[idx, "display_date"],
                "score": float(score),
            }
        )
    docs["tokens"] = token_lists
    docs["dominant_topic"] = dominant
    docs["topic_score"] = scores
    for tid in reps:
        reps[tid] = sorted(reps[tid], key=lambda item: item["score"], reverse=True)[:5]
    return docs, reps


@st.cache_resource(show_spinner="Building topic models from your scraped CSV...")
def build_analysis(csv_path: str) -> dict[str, Any]:
    df = load_data(csv_path)
    stopwords = build_stopwords(df)
    df["tokens_base"] = df["headline"].apply(lambda text: normalize(text, stopwords))
    df = df[df["tokens_base"].map(len) >= 3].copy().reset_index(drop=True)
    phraser = Phraser(Phrases(df["tokens_base"].tolist(), min_count=5, threshold=8))
    df["tokens"] = df["tokens_base"].apply(lambda tokens: list(phraser[tokens]))

    leaders = {}
    for leader in LEADERS:
        df_leader = df[df["leader"] == leader].copy().reset_index(drop=True)
        token_lists = df_leader["tokens"].tolist()
        sweep = run_sweep(token_lists)
        best_k, best_score, model, dictionary, corpus = max(sweep, key=lambda item: item[1])
        keywords = topic_words(model)
        docs, reps = assign_topics(df_leader, token_lists, corpus, model)
        leaders[leader] = {
            "data": docs,
            "keywords": keywords,
            "labels": {tid: topic_label(words) for tid, words in enumerate(keywords)},
            "best_k": best_k,
            "best_score": best_score,
            "coherence": pd.DataFrame([{"k": k, "coherence": score} for k, score, *_ in sweep]).set_index("k"),
            "reps": reps,
        }

    timeline = pd.DataFrame()
    if df["parsed_date"].notna().any():
        timeline = (
            df.dropna(subset=["parsed_date"])
            .set_index("parsed_date")
            .groupby([pd.Grouper(freq="W"), "leader"])
            .size()
            .unstack(fill_value=0)
            .sort_index()
        )
    return {
        "path": csv_path,
        "raw_rows": len(pd.read_csv(csv_path)),
        "rows": len(df),
        "data": df,
        "leaders": leaders,
        "timeline": timeline,
        "source_counts": df.groupby(["leader", "source"]).size().rename("articles").reset_index(),
        "date_min": df["parsed_date"].min() if df["parsed_date"].notna().any() else None,
        "date_max": df["parsed_date"].max() if df["parsed_date"].notna().any() else None,
    }


def chips(words: list[str], color: str) -> str:
    return "".join(
        f"<span class='chip' style='background:{color}25;border-color:{color}66'>{pretty(w)}</span>"
        for w in words
    )


# def overview_page(analysis: dict[str, Any], topn: int, threshold: float) -> None:
#     date_min, date_max = analysis["date_min"], analysis["date_max"]
#     coverage = "Unknown"
#     if date_min is not None and date_max is not None:
#         # coverage = f"{date_min.strftime('%d %b %Y')} to {date_max.strftime('%d %b %Y')}"
#         # Change the format from '%d %b %Y' to '%d/%m/%y'
#         coverage = f"{date_min.strftime('%m/%y')}"
    
#     # UPDATED: Replaced inline styles with CSS classes tied to native variables
#     st.markdown(
#         """
#         <div class="hero">
#             <div class="hero-subtitle">Integrated Streamlit App</div>
#             <div class="hero-title">Political topic modeling dashboard</div>
#             <div class="hero-text">
#                 This app reads your scraped CSV directly, rebuilds the topic models inside Streamlit, moves navigation into the sidebar,
#                 and makes the overlap view fully dynamic with live <strong>Top N</strong> and <strong>similarity threshold</strong> controls.
#             </div>
#         </div>
#         """,
#         unsafe_allow_html=True,
#     )
#     m1, m2, m3, m4, m5 = st.columns(5)
#     m1.metric("Unique articles", f"{analysis['rows']:,}")
#     m2.metric("Original rows", f"{analysis['raw_rows']:,}")
#     m3.metric("Coverage", coverage)
#     m4.metric("Top N words", topn)
#     m5.metric("Similarity threshold", f"{threshold:.2f}")

#     leader_a, leader_b = list(LEADERS)
#     match = match_topics(
#         [topic[:topn] for topic in analysis["leaders"][leader_a]["keywords"]],
#         [topic[:topn] for topic in analysis["leaders"][leader_b]["keywords"]],
#         threshold,
#     )
#     st.info(
#         f"At the current settings, the dashboard finds {len(match['matches'])} shared topic pair(s), "
#         f"{len(match['unique_a'])} topic(s) unique to {leader_a}, and {len(match['unique_b'])} unique to {leader_b}."
#     )
#     if match["matches"]:
#         strongest = max(match["matches"], key=lambda item: item["similarity"])
#         shared = ", ".join(pretty(word) for word in strongest["overlap"]) or "no shared words"
#         st.caption(
#             f"Strongest overlap: {analysis['leaders'][leader_a]['labels'][strongest['topic_a']]} vs "
#             f"{analysis['leaders'][leader_b]['labels'][strongest['topic_b']]} "
#             f"(similarity {strongest['similarity']:.2f}; overlap: {shared})."
#         )

#     left, right = st.columns([1.25, 1])
#     with left:
#         st.subheader("Article volume")
#         st.bar_chart(analysis["data"]["leader"].value_counts().rename_axis("leader").to_frame("articles"))
#         if not analysis["timeline"].empty:
#             st.subheader("Weekly coverage")
#             st.line_chart(analysis["timeline"])
#     with right:
#         st.subheader("Model summary")
#         summary = pd.DataFrame(
#             [
#                 {
#                     "Leader": leader,
#                     "Role": LEADERS[leader]["role"],
#                     "Articles": len(info["data"]),
#                     "Best k": info["best_k"],
#                     "Best coherence": round(info["best_score"], 3),
#                 }
#                 for leader, info in analysis["leaders"].items()
#             ]
#         )
#         st.dataframe(summary, hide_index=True, use_container_width=True)
#         st.subheader("Top sources")
#         sources = (
#             analysis["source_counts"]
#             .groupby("source", as_index=False)["articles"]
#             .sum()
#             .sort_values("articles", ascending=False)
#             .head(10)
#             .set_index("source")
#         )
#         st.bar_chart(sources)

def overview_page(analysis: dict[str, Any], topn: int, threshold: float) -> None:
    date_min, date_max = analysis["date_min"], analysis["date_max"]
    coverage = "Unknown"
    if date_min is not None and date_max is not None:
        coverage = f"{date_max.strftime('%m/%y')}"
    
    st.markdown(
        """
        <div class="hero">
            <div class="hero-subtitle">Integrated Streamlit App</div>
            <div class="hero-title">Political topic modeling dashboard</div>
            <div class="hero-text">
                This app reads your scraped CSV directly, rebuilds the topic models inside Streamlit, moves navigation into the sidebar,
                and makes the overlap view fully dynamic with live <strong>Top N</strong> and <strong>similarity threshold</strong> controls.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Unique articles", f"{analysis['rows']:,}")
    m2.metric("Original rows", f"{analysis['raw_rows']:,}")
    m3.metric("Coverage", coverage)
    m4.metric("Top N words", topn)
    m5.metric("Similarity threshold", f"{threshold:.2f}")

    leader_a, leader_b = list(LEADERS)
    match = match_topics(
        [topic[:topn] for topic in analysis["leaders"][leader_a]["keywords"]],
        [topic[:topn] for topic in analysis["leaders"][leader_b]["keywords"]],
        threshold,
    )
    st.info(
        f"At the current settings, the dashboard finds {len(match['matches'])} shared topic pair(s), "
        f"{len(match['unique_a'])} topic(s) unique to {leader_a}, and {len(match['unique_b'])} unique to {leader_b}."
    )
    if match["matches"]:
        strongest = max(match["matches"], key=lambda item: item["similarity"])
        shared = ", ".join(pretty(word) for word in strongest["overlap"]) or "no shared words"
        st.caption(
            f"Strongest overlap: {analysis['leaders'][leader_a]['labels'][strongest['topic_a']]} vs "
            f"{analysis['leaders'][leader_b]['labels'][strongest['topic_b']]} "
            f"(similarity {strongest['similarity']:.2f}; overlap: {shared})."
        )

    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Topic trends over time")
        
        # Added toggle to switch between leaders
        trend_leader = st.radio("Select leader:", list(LEADERS.keys()), horizontal=True)
        
        df_trend = analysis["leaders"][trend_leader]["data"].copy()
        
        if df_trend["parsed_date"].notna().any():
            df_trend = df_trend.dropna(subset=["parsed_date"])
            
            # Map the dominant topic IDs back to their human-readable keyword labels
            labels_dict = analysis["leaders"][trend_leader]["labels"]
            df_trend["Topic Name"] = df_trend["dominant_topic"].map(labels_dict)
            
            # Group by Month Start (MS) and the Topic Name
            monthly_trends = (
                df_trend
                .set_index("parsed_date")
                .groupby([pd.Grouper(freq="MS"), "Topic Name"])
                .size()
                .unstack(fill_value=0)
            )
            
            # Format the X-axis index to "Month, Year" (e.g., "Jan 2024")
            monthly_trends.index = monthly_trends.index.strftime("%b %Y")
            
            # Plot the multi-line chart
            st.line_chart(monthly_trends)
        else:
            st.info(f"No date information available in the dataset to plot a timeline for {trend_leader}.")

    with right:
        st.subheader("Model summary")
        summary = pd.DataFrame(
            [
                {
                    "Leader": leader,
                    "Role": LEADERS[leader]["role"],
                    "Articles": len(info["data"]),
                    "Best k": info["best_k"],
                    "Best coherence": round(info["best_score"], 3),
                }
                for leader, info in analysis["leaders"].items()
            ]
        )
        st.dataframe(summary, hide_index=True, use_container_width=True)
        st.subheader("Top sources")
        sources = (
            analysis["source_counts"]
            .groupby("source", as_index=False)["articles"]
            .sum()
            .sort_values("articles", ascending=False)
            .head(10)
            .set_index("source")
        )
        st.bar_chart(sources)


def leader_page(analysis: dict[str, Any], topn: int) -> None:
    leader = st.selectbox("Choose a leader", list(LEADERS))
    info = analysis["leaders"][leader]
    color = LEADERS[leader]["color"]
    counts = info["data"]["dominant_topic"].value_counts().sort_index()
    st.subheader(f"{leader} topics")
    st.caption(f"{LEADERS[leader]['role']} leader | best k = {info['best_k']} | coherence = {info['best_score']:.3f}")
    c1, c2 = st.columns([1.15, 1])
    with c1:
        chart = pd.DataFrame({"articles": counts})
        chart.index = [f"Topic {i + 1}" for i in chart.index]
        st.bar_chart(chart)
    with c2:
        st.line_chart(info["coherence"])
    for tid, words in enumerate(info["keywords"]):
        label = info["labels"][tid]
        count = int(counts.get(tid, 0))
        share = count / max(len(info["data"]), 1)
        with st.expander(f"Topic {tid + 1}: {label}", expanded=(tid == 0)):
            a, b = st.columns(2)
            a.metric("Articles", count)
            b.metric("Share", f"{share * 100:.1f}%")
            st.markdown(chips(words[:topn], color), unsafe_allow_html=True)
            st.markdown("**Representative headlines**")
            for doc in info["reps"].get(tid, [])[:4]:
                st.markdown(f"- {doc['headline']}  \n  `{doc['source']}` | `{doc['date']}` | score `{doc['score']:.2f}`")


def overlap_figure(leader_a: str, leader_b: str, match: dict[str, Any], threshold: float) -> plt.Figure:
    # Set the matplotlib figure background to transparent so it blends with Streamlit's theme
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    
    ax.add_patch(Circle((0.40, 0.52), 0.23, color=LEADERS[leader_a]["color"], alpha=0.34))
    ax.add_patch(Circle((0.60, 0.52), 0.23, color=LEADERS[leader_b]["color"], alpha=0.34))
    ax.text(0.28, 0.82, leader_a, fontsize=15, weight="bold", color=LEADERS[leader_a]["color"], ha="center")
    ax.text(0.72, 0.82, leader_b, fontsize=15, weight="bold", color=LEADERS[leader_b]["color"], ha="center")
    
    # Force the numbers inside the venn diagram to adapt to theme (gray so it's visible in both)
    ax.text(0.30, 0.52, str(len(match["unique_a"])), fontsize=28, weight="bold", ha="center", va="center", color="gray")
    ax.text(0.50, 0.52, str(len(match["matches"])), fontsize=28, weight="bold", ha="center", va="center", color="gray")
    ax.text(0.70, 0.52, str(len(match["unique_b"])), fontsize=28, weight="bold", ha="center", va="center", color="gray")
    ax.text(0.50, 0.12, f"Dynamic overlap using Jaccard similarity on top topic words (threshold >= {threshold:.2f})", fontsize=11, ha="center", color="gray")
    
    ax.set_xlim(0.06, 0.94)
    ax.set_ylim(0.02, 1.0)
    ax.axis("off")
    return fig


def overlap_page(analysis: dict[str, Any], topn: int, threshold: float) -> None:
    leader_a, leader_b = list(LEADERS)
    match = match_topics(
        [topic[:topn] for topic in analysis["leaders"][leader_a]["keywords"]],
        [topic[:topn] for topic in analysis["leaders"][leader_b]["keywords"]],
        threshold,
    )
    st.subheader("Dynamic topic overlap")
    st.pyplot(overlap_figure(leader_a, leader_b, match, threshold), use_container_width=True)
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Unique to {leader_a}", len(match["unique_a"]))
    m2.metric("Shared topic pairs", len(match["matches"]))
    m3.metric(f"Unique to {leader_b}", len(match["unique_b"]))
    if match["matches"]:
        rows = []
        for item in match["matches"]:
            rows.append(
                {
                    f"{leader_a} topic": analysis["leaders"][leader_a]["labels"][item["topic_a"]],
                    f"{leader_b} topic": analysis["leaders"][leader_b]["labels"][item["topic_b"]],
                    "Similarity": round(item["similarity"], 3),
                    "Shared words": ", ".join(pretty(word) for word in item["overlap"]),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.warning("No topic pairs cross the current threshold. Lower the slider to surface softer overlaps.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"Unique to {leader_a}")
        for tid in match["unique_a"]:
            st.markdown(f"- **Topic {tid + 1}**: {analysis['leaders'][leader_a]['labels'][tid]}")
    with c2:
        st.subheader(f"Unique to {leader_b}")
        for tid in match["unique_b"]:
            st.markdown(f"- **Topic {tid + 1}**: {analysis['leaders'][leader_b]['labels'][tid]}")


def corpus_page(analysis: dict[str, Any]) -> None:
    st.subheader("Corpus explorer")
    df = analysis["data"].copy()
    leaders = st.multiselect("Filter by leader", list(LEADERS), default=list(LEADERS))
    sources = sorted(df["source"].unique().tolist())
    chosen_sources = st.multiselect("Filter by source", sources, default=sources[:10])
    filtered = df[df["leader"].isin(leaders)].copy()
    if chosen_sources:
        filtered = filtered[filtered["source"].isin(chosen_sources)]
    left, right = st.columns([1.1, 1])
    with left:
        st.metric("Filtered articles", f"{len(filtered):,}")
        st.dataframe(
            filtered[["leader", "display_date", "source", "headline"]].rename(
                columns={"leader": "Leader", "display_date": "Date", "source": "Source", "headline": "Headline"}
            ),
            hide_index=True,
            use_container_width=True,
        )
    with right:
        mix = (
            filtered.groupby(["leader", "source"]).size().rename("articles").reset_index().sort_values("articles", ascending=False).head(12)
        )
        st.dataframe(mix, hide_index=True, use_container_width=True)
        counter = Counter()
        for tokens in filtered["tokens"]:
            counter.update(tokens)
        common = pd.DataFrame([{"term": pretty(term), "count": count} for term, count in counter.most_common(15)]).set_index("term")
        if not common.empty:
            st.bar_chart(common)


def method_page(analysis: dict[str, Any]) -> None:
    st.subheader("Method")
    st.markdown(
        """
        1. The app loads your saved CSV and removes duplicate headlines per leader.
        2. It models the cleaned headlines directly because the scraped `text` field still contains Google consent boilerplate.
        3. Common stop words and source names are removed, phrase detection builds bigrams, and one LDA model is fit per leader.
        4. Topic overlap is computed live with Jaccard similarity on the sidebar-selected top words.
        5. Representative headlines are pulled from dominant-topic assignments so each topic is easier to interpret.
        """
    )
    rows = pd.DataFrame(
        [
            {"Leader": leader, "Articles": len(info["data"]), "Chosen k": info["best_k"], "Best coherence": round(info["best_score"], 3)}
            for leader, info in analysis["leaders"].items()
        ]
    )
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.markdown(
        """
        - The current corpus behaves like a headline corpus, so the dashboard captures media framing more than full article bodies.
        - Topic modeling is unsupervised, so keyword clusters still need human interpretation.
        - Similarity is sensitive to both the threshold and the chosen Top N words, which is why those controls are exposed live.
        """
    )
    if FLOWCHART_PATH.exists():
        svg = FLOWCHART_PATH.read_text(encoding="utf-8")
        # UPDATED: Replaced inline styles with native CSS variables for background/border
        st.markdown(f"<div style='background-color:var(--secondary-background-color);border:1px solid var(--faded-text-10);border-radius:20px;padding:22px;overflow:auto'>{svg}</div>", unsafe_allow_html=True)


def sidebar(csv_path: Path) -> tuple[str, int, float]:
    st.sidebar.markdown("## Navigate")
    page = st.sidebar.radio("Page", ["Overview", "Leader Topics", "Topic Overlap", "Corpus Explorer", "Method"], label_visibility="collapsed")
    st.sidebar.markdown("---")
    topn = st.sidebar.slider("Top N words", 5, 20, DEFAULT_TOP_N)
    threshold = st.sidebar.slider("Similarity threshold", 0.05, 0.50, DEFAULT_THRESHOLD, 0.01)
    st.sidebar.markdown("---")
    st.sidebar.markdown("## Data source")
    st.sidebar.caption(str(csv_path))
    st.sidebar.markdown("Using your saved scraped CSV directly. No scraping step is required.")
    return page, topn, threshold


def main() -> None:
    inject_styles()
    csv_path = find_csv()
    if csv_path is None:
        checked = "\n".join(f"- `{path}`" for path in candidate_paths())
        st.error(f"Could not find `Scraped_Data.csv`.\n\nChecked:\n{checked}")
        st.stop()
    try:
        analysis = build_analysis(str(csv_path))
    except Exception as exc:
        st.exception(exc)
        st.stop()
    page, topn, threshold = sidebar(csv_path)
    if page == "Overview":
        overview_page(analysis, topn, threshold)
    elif page == "Leader Topics":
        leader_page(analysis, topn)
    elif page == "Topic Overlap":
        overlap_page(analysis, topn, threshold)
    elif page == "Corpus Explorer":
        corpus_page(analysis)
    else:
        method_page(analysis)


if __name__ == "__main__":
    main()
