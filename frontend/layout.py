import streamlit as st

from src.engine import MATCH_HYBRID, MATCH_SEMANTIC
from src.search import MATCH_ALL, MATCH_ANY


MODE_OPTIONS = {
    "AND (all words)": MATCH_ALL,
    "OR (any word)": MATCH_ANY,
    "Hybrid (Lexical + Semantic)": MATCH_HYBRID,
    "Semantic (Word2Vec)": MATCH_SEMANTIC,
}

# Shown under the mode selector, so people know what the choice does
MODE_HINTS = {
    MATCH_ALL: "Every query word must appear in the document.",
    MATCH_ANY: "Documents that contain at least one query word.",
    MATCH_HYBRID: "Exact TF-IDF matches combined with semantic similarity.",
    MATCH_SEMANTIC: "Finds related meanings using Word2Vec embeddings with character n-gram fallback.",
}

SAMPLE_QUERIES = [
    "zakat on gold",
    "fasting while travelling",
    "pillars of islam",
    "conditions of tayammum",
]


def render_header():
    """Displays the application header banner."""
    st.markdown(
        '<div class="lcqa-header"><div class="lcqa-header-inner">'
        '<span class="lcqa-badge">Islamic legal Q&amp;A</span>'
        '<h1 class="lcqa-title">LCQA Islamic Search Engine</h1>'
        '<p class="lcqa-subtitle">Find scholarly answers together with the Hadith and '
        'Quran references behind them. Search by exact words, by meaning, or both.</p>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def render_section_heading(title, description=None):
    """A section title with an optional one-line description under it."""
    html = f'<div class="lcqa-section-title" role="heading" aria-level="2">{title}</div>'

    if description:
        html += f'<p class="lcqa-section-sub">{description}</p>'

    st.markdown(html, unsafe_allow_html=True)


def render_empty_state():
    """Shown before the first search, so the page never looks unfinished."""
    st.markdown(
        '<div class="lcqa-empty">'
        '<p class="lcqa-empty-title">Ask a question to get started</p>'
        '<p class="lcqa-empty-text">Type a question or a few keywords above, '
        'or pick one of the sample searches.</p>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_sidebar(engine_info=None):
    """
    Displays sidebar search controls and live index metrics.

    Args:
        engine_info (dict | None): Optional engine.info dict with total_docs,
            unique_terms, and num_barrels.

    Returns:
        tuple[str, int]: (mode, top_k)
    """
    with st.sidebar:
        st.markdown('<div class="lcqa-side-title">Search settings</div>', unsafe_allow_html=True)

        selected_label = st.selectbox(
            "Search mode",
            options=list(MODE_OPTIONS.keys()),
            index=0,
        )
        mode = MODE_OPTIONS[selected_label]
        st.caption(MODE_HINTS.get(mode, ""))

        top_k = st.slider(
            "Number of results",
            min_value=1,
            max_value=100,
            value=20,
            step=1,
            help="Maximum number of ranked Q&A results to retrieve.",
        )

        if engine_info:
            st.divider()
            st.markdown('<div class="lcqa-side-heading">Index statistics</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="lcqa-stats">'
                '<div class="lcqa-stat">'
                f'<div class="lcqa-stat-value">{engine_info.get("total_docs", 0):,}</div>'
                '<div class="lcqa-stat-label">Documents</div></div>'
                '<div class="lcqa-stat">'
                f'<div class="lcqa-stat-value">{engine_info.get("num_barrels", 0):,}</div>'
                '<div class="lcqa-stat-label">Barrels</div></div>'
                '<div class="lcqa-stat lcqa-stat-wide">'
                f'<div class="lcqa-stat-value">{engine_info.get("unique_terms", 0):,}</div>'
                '<div class="lcqa-stat-label">Unique lexicon terms</div></div>'
                '</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown('<div class="lcqa-side-heading">How it works</div>', unsafe_allow_html=True)
        st.markdown(
            '<dl class="lcqa-arch">'
            '<dt>Lexical index</dt><dd>Position-balanced barrels with TF-IDF ranking</dd>'
            '<dt>Semantic index</dt><dd>Word2Vec embeddings with character n-gram fallback</dd>'
            '<dt>Storage</dt><dd>Byte-offset JSONL document store</dd>'
            '</dl>',
            unsafe_allow_html=True,
        )

    return mode, top_k


def render_sample_queries():
    """
    Renders one-click sample query chips for instant testing.

    Returns:
        str | None: Clicked sample query or None.
    """
    st.markdown('<div class="lcqa-ac-label">Try a sample search</div>', unsafe_allow_html=True)
    cols = st.columns(len(SAMPLE_QUERIES))
    for idx, sample in enumerate(SAMPLE_QUERIES):
        with cols[idx]:
            if st.button(sample, key=f"lcqa_sample_{idx}", use_container_width=True):
                return sample
    return None


def render_autocomplete_suggestions(suggestions, key_prefix="lcqa_ac"):
    """
    Renders clickable Trie autocomplete suggestions below the search bar.

    Returns:
        str | None: Clicked suggestion or None.
    """
    if not suggestions:
        return None

    st.markdown('<div class="lcqa-ac-label">Suggestions</div>', unsafe_allow_html=True)
    visible = suggestions[:5]
    cols = st.columns(len(visible))

    for idx, term in enumerate(visible):
        with cols[idx]:
            if st.button(term, key=f"{key_prefix}_{idx}_{term}", use_container_width=True):
                return term

    return None
