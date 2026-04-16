"""
app.py — Streamlit UI for the Topic-Modeling Comparison project.

What this app does
------------------
Loads the artifacts produced by `topic_modeling_leaders.ipynb`
(`artifacts/results.pkl`, `artifacts/venn.png`, and flowchart) and renders them in a
four-tab interface:
    1. 📋  Topics by Leader  – pick a leader; see their LDA topics + keywords.
    2. 🎯  Venn Diagram       – show the unique-vs-shared-topic visual.
    3. 📝  Interpretation     – human-written analytical summary.
    4. ⚙️  Process Flow       – visual flowchart of the NLP pipeline.

Run it with:
    streamlit run app.py
"""

import pickle
from pathlib import Path

import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Page-level config.  MUST be the first Streamlit call on the page.
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Ruling vs Opposition: Topic Modeling",
    page_icon="🗳️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Constants — where we expect the notebook's artifacts.
# ---------------------------------------------------------------------------
ARTIFACTS_DIR   = Path("artifacts")
RESULTS_PATH    = ARTIFACTS_DIR / "results.pkl"
VENN_PATH       = ARTIFACTS_DIR / "venn.png"
COHERENCE_PATH  = ARTIFACTS_DIR / "coherence.png"   # optional extra
FLOWCHART_PATH  = ARTIFACTS_DIR / "topic_modeling_pipeline_flowchart.svg" # NEW: Process Flow SVG


# ---------------------------------------------------------------------------
# Loader.  Cached because the pickle does not change while the app is running.
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading topic-model artifacts…")
def load_artifacts(path: Path) -> dict | None:
    """Return the pickled results dict, or None if the file doesn't exist."""
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Friendly error if the user ran app.py before the notebook.
# ---------------------------------------------------------------------------
data = load_artifacts(RESULTS_PATH)
if data is None:
    st.title("🗳️ Ruling vs Opposition — Topic Modeling")
    st.error(
        "**Artifacts not found.**\n\n"
        f"Expected file: `{RESULTS_PATH}`\n\n"
        "Run the notebook `topic_modeling_leaders.ipynb` end-to-end first — "
        "the last code cell saves the pickle + PNG that this app reads."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🗳️ Ruling vs Opposition: Topic Modeling of Indian Political Discourse")
st.markdown(
    "### **Piyush Goyal** (BJP — *Ruling*)  vs  **Sanjay Raut** (Shiv Sena UBT — *Opposition*)"
)

# Tiny project-level stats bar so the viewer sees what the numbers are based on.
doc_counts = data.get("doc_counts", {})
c1, c2, c3, c4 = st.columns(4)
c1.metric("Goyal – documents", doc_counts.get("Piyush Goyal", "—"))
c2.metric("Raut – documents",  doc_counts.get("Sanjay Raut",  "—"))
c3.metric("Goyal – k topics",  data.get("k_goyal", "—"))
c4.metric("Raut – k topics",   data.get("k_raut",  "—"))

st.divider()


# ---------------------------------------------------------------------------
# Sidebar — global options.
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ About")
    st.markdown(
        f"**Similarity threshold (Jaccard):** `{data.get('similarity_threshold', '—')}`"
    )
    if COHERENCE_PATH.exists():
        st.image(str(COHERENCE_PATH), caption="Coherence sweep (model selection)")


# ---------------------------------------------------------------------------
# Four tabs, updated to include the Process Flow.
# ---------------------------------------------------------------------------
tab_topics, tab_venn, tab_interp, tab_flow = st.tabs(
    ["📋 Topics by Leader", "🎯 Venn Diagram", "📝 Interpretation", "⚙️ Process Flow"]
)


# ==== TAB 1 — Topics ========================================================
with tab_topics:
    st.subheader("Explore each leader's topics")

    # User chooses which leader's topics they want to inspect.
    leader = st.selectbox(
        "Select a leader",
        options=["Piyush Goyal", "Sanjay Raut"],
        index=0,
    )

    # Pull the right slice out of the pickle.
    if leader == "Piyush Goyal":
        topics = data["topics_goyal"]
        labels = data["labels_goyal"]
        tint   = "#FF9933"  # illustrative saffron
    else:
        topics = data["topics_raut"]
        labels = data["labels_raut"]
        tint   = "#138808"  # illustrative green

    st.markdown(
        f"**{leader}** — {len(topics)} topics extracted "
        f"(top-{len(topics[0])} keywords each)."
    )

    # Render each topic as an expandable card with its keyword chips.
    for i, kws in enumerate(topics):
        with st.expander(f"Topic {i + 1} — {labels[i]}", expanded=(i == 0)):
            # Keyword chips row. We use inline HTML for compact styling because
            # Streamlit's markdown doesn't support inline background colour.
            chips = " ".join(
                f"<span style='background:{tint}33;border:1px solid {tint};"
                f"border-radius:12px;padding:3px 10px;margin:3px;"
                f"display:inline-block;font-size:0.92em'>{w}</span>"
                for w in kws
            )
            st.markdown(chips, unsafe_allow_html=True)

    # Small table showing which topics were matched to the OTHER leader.
    st.markdown("---")
    st.markdown("##### 🔗 Cross-leader matches this topic participated in")
    rows = []
    for m in data["matching"]["matches"]:
        if leader == "Piyush Goyal":
            rows.append({
                "This leader's topic":  f"T{m['goyal_topic']+1}: {data['labels_goyal'][m['goyal_topic']]}",
                "Matched with (Raut)":  f"T{m['raut_topic']+1}: {data['labels_raut'][m['raut_topic']]}",
                "Similarity":           f"{m['similarity']:.2f}",
                "Shared words":         ", ".join(m["overlap_words"]),
            })
        else:
            rows.append({
                "This leader's topic":   f"T{m['raut_topic']+1}: {data['labels_raut'][m['raut_topic']]}",
                "Matched with (Goyal)":  f"T{m['goyal_topic']+1}: {data['labels_goyal'][m['goyal_topic']]}",
                "Similarity":            f"{m['similarity']:.2f}",
                "Shared words":          ", ".join(m["overlap_words"]),
            })
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        st.info("No topic from this leader crossed the similarity threshold. "
                "All of their topics are unique in this run.")


# ==== TAB 2 — Venn Diagram ==================================================
with tab_venn:
    st.subheader("Overlap of themes — Venn view")

    if VENN_PATH.exists():
        st.image(Image.open(VENN_PATH), width=800,
                 caption="LDA topics — unique vs. shared between the two leaders.")
    else:
        st.warning(f"Venn image not found at `{VENN_PATH}`. Re-run the notebook.")

    # Quick numeric summary below the figure.
    n_only_g = len(data["matching"]["unique_a"])
    n_only_r = len(data["matching"]["unique_b"])
    n_common = len(data["matching"]["matches"])

    col1, col2, col3 = st.columns(3)
    col1.metric("Unique to Goyal",  n_only_g)
    col2.metric("Unique to Raut",   n_only_r)
    col3.metric("Shared topic pairs", n_common)

    # Enumerate each region in prose too — helps accessibility + viva presentation.
    st.markdown("#### Unique to **Piyush Goyal**")
    if n_only_g:
        for i in data["matching"]["unique_a"]:
            st.markdown(f"- **T{i+1}** · {data['labels_goyal'][i]}")
    else:
        st.markdown("_(none)_")

    st.markdown("#### Unique to **Sanjay Raut**")
    if n_only_r:
        for j in data["matching"]["unique_b"]:
            st.markdown(f"- **T{j+1}** · {data['labels_raut'][j]}")
    else:
        st.markdown("_(none)_")

    st.markdown("#### Shared (Jaccard ≥ "
                f"{data.get('similarity_threshold', 0.15)})")
    if n_common:
        for m in data["matching"]["matches"]:
            st.markdown(
                f"- **Goyal T{m['goyal_topic']+1}** "
                f"*({data['labels_goyal'][m['goyal_topic']]})* "
                f"⇔ **Raut T{m['raut_topic']+1}** "
                f"*({data['labels_raut'][m['raut_topic']]})* "
                f"— sim `{m['similarity']:.2f}`, shared: "
                f"`{', '.join(m['overlap_words'])}`"
            )
    else:
        st.markdown("_(no pairs passed the threshold — consider lowering it)_")


# ==== TAB 3 — Interpretation ================================================
with tab_interp:
    st.subheader("Why we see what we see")
    st.markdown(data.get("interpretation", "_No interpretation saved._"))

    with st.expander("📚 Method caveats"):
        st.markdown(
            "- **Sample bias** — Google News RSS over-represents certain outlets.\n"
            "- **Language bias** — English-only scraping under-samples "
            "Marathi / Hindi press where Raut is most active.\n"
            "- **Topic instability** — LDA is stochastic; `random_state=42` "
            "fixes the run, not the method.\n"
            "- **Threshold sensitivity** — Jaccard ≥ 0.15 is a judgment call; "
            "report how results change at 0.10 and 0.20.\n"
            "- **Pre-processing leakage** — removing the leader's own name is "
            "essential, otherwise it becomes its own topic."
        )

# ==== TAB 4 — Process Flow ==================================================
with tab_flow:
    st.subheader("Data Pipeline Architecture")
    st.markdown("A visual representation of the end-to-end data processing and modeling workflow.")
    
    if FLOWCHART_PATH.exists():
        # Reading SVG as text is the most reliable way to render it in Streamlit
        with open(FLOWCHART_PATH, "r", encoding="utf-8") as f:
            svg_code = f.read()
        
        # Center the SVG using HTML/CSS
        st.markdown(
            f"""
            <div style="display: flex; justify-content: center; align-items: center; width: 100%; padding: 20px;">
                {svg_code}
            </div>
            """, 
            unsafe_allow_html=True
        )
    else:
        st.warning(f"Flowchart SVG not found at `{FLOWCHART_PATH}`. Please ensure it is uploaded to the artifacts folder.")

# Footer
st.divider()
st.caption(
    "Built with Streamlit · Topic modelling via gensim-LDA · "
    "Preprocessing via spaCy · Venn via matplotlib-venn."
)