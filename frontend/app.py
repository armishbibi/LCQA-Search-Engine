
import streamlit as st
import json

from src.engine import MATCH_HYBRID, MATCH_SEMANTIC, SearchEngine
from src.search import MATCH_ANY
from src.autocomplete import Autocomplete

from frontend.autocomplete_input import autocomplete_search_input
from frontend.document_store import DocumentStore
from frontend.results import render_results
from frontend.styles import apply_styles
from frontend.layout import (
    render_header,
    render_sidebar,
    render_section_heading,
    render_empty_state,
)


# --------------------------------------------------
# PAGE CONFIGURATION & THEME
# --------------------------------------------------

st.set_page_config(
    page_title="LCQA Islamic Search Engine",
    page_icon="\U0001F4D6",
    layout="wide"
)

apply_styles()
render_header()


# --------------------------------------------------
# LOAD BACKEND COMPONENTS
# --------------------------------------------------

@st.cache_resource
def load_search_engine():
    engine = SearchEngine()

    # Warm up the lexical index for faster first searches.
    engine.search("allah", MATCH_ANY, top_k=1)

    # Warm up semantic search when a semantic index is available.
    if engine.semantic_available:
        engine.search("allah", MATCH_SEMANTIC, top_k=1)

    return engine


@st.cache_resource
def load_document_store():
    return DocumentStore("data/processed/documents.jsonl")


@st.cache_resource
def load_autocomplete(_engine):
    return Autocomplete(
        _engine.lexicon,
        _engine.searcher
    )


# --------------------------------------------------
# INITIALIZE COMPONENTS
# --------------------------------------------------

try:
    engine = load_search_engine()
    document_store = load_document_store()
    autocomplete = load_autocomplete(engine)

except FileNotFoundError as error:
    st.error(f"Required project files were not found: {error}")
    st.info("Make sure the dataset and generated indexes are available.")
    st.stop()

except Exception as error:
    st.error(f"Could not initialize the search engine: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR SEARCH SETTINGS
# --------------------------------------------------

mode, top_k = render_sidebar(engine.info)

if mode in (MATCH_SEMANTIC, MATCH_HYBRID) and not engine.semantic_available:
    st.warning(
        "Semantic search is unavailable. "
        "Please build the index using Python 3.13 with Gensim installed."
    )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "lcqa_search_output" not in st.session_state:
    st.session_state["lcqa_search_output"] = None

if "lcqa_query" not in st.session_state:
    st.session_state["lcqa_query"] = ""

if "lcqa_last_submit_seq" not in st.session_state:
    st.session_state["lcqa_last_submit_seq"] = 0

if "lcqa_pending_search" not in st.session_state:
    st.session_state["lcqa_pending_search"] = False


# --------------------------------------------------
# SEARCH INPUT AND LIVE AUTOCOMPLETE
# --------------------------------------------------

@st.fragment
def render_search_input_fragment():

    component_state = st.session_state.get(
        "lcqa_query_component", {}
    )

    input_state = component_state.get("input_state")

    if isinstance(input_state, dict):
        active_query = str(
            input_state.get(
                "query",
                st.session_state["lcqa_query"]
            )
        )
    else:
        active_query = st.session_state["lcqa_query"]

    query, submit_seq = autocomplete_search_input(
        "Enter your question or keywords",
        suggestions=[],
        placeholder=(
            "Example: zakat on gold, fasting while travelling, "
            "inheritance shares..."
        ),
        default=st.session_state["lcqa_query"],
        cache_version=len(engine.lexicon.term_to_id),
        key="lcqa_query_component",
    )

    st.session_state["lcqa_query"] = query

    if submit_seq > st.session_state["lcqa_last_submit_seq"]:
        st.session_state["lcqa_last_submit_seq"] = submit_seq
        st.session_state["lcqa_pending_search"] = True
        st.rerun()


# --------------------------------------------------
# SEARCH SECTION
# --------------------------------------------------

render_section_heading(
    "Search the knowledge base",
    "Ask a question or enter keywords. Results show the question, "
    "the answer and the supporting references."
)

render_search_input_fragment()


# --------------------------------------------------
# SEARCH BUTTON
# --------------------------------------------------

search_button = st.button(
    "Search",
    use_container_width=True,
    type="primary"
)


# --------------------------------------------------
# PERFORM SEARCH AND PRESERVE RESULTS
# --------------------------------------------------

submitted_via_enter = st.session_state.pop(
    "lcqa_pending_search",
    False
)

if search_button or submitted_via_enter:

    current_query = st.session_state["lcqa_query"]

    if not current_query.strip():
        st.session_state["lcqa_search_output"] = None
        st.warning("Please enter a search query.")

    else:
        try:
            with st.spinner(
                "Searching the Islamic knowledge database..."
            ):
                output = engine.search(
                    query=current_query,
                    mode=mode,
                    top_k=top_k
                )

            # Preserve results across Streamlit reruns.
            st.session_state["lcqa_search_output"] = output

        except Exception as error:
            st.session_state["lcqa_search_output"] = None
            st.error(f"An error occurred during search: {error}")


# --------------------------------------------------
# DISPLAY SAVED SEARCH RESULTS
# --------------------------------------------------

saved_output = st.session_state["lcqa_search_output"]

if saved_output is not None:

    col_spacer, col_clear = st.columns([6, 1])

    with col_clear:
        if st.button(
            "Clear results",
            key="lcqa_clear_results",
            use_container_width=True
        ):
            st.session_state["lcqa_search_output"] = None
            st.rerun()

    render_results(
        saved_output,
        document_store.get_documents
    )

else:
    render_empty_state()


# --------------------------------------------------
# DOCUMENT SUBMISSION DISABLED FOR PUBLIC DEMO

st.divider()
st.info("Document submission is temporarily disabled for this public demo.")


# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="lcqa-footer">'
    'LCQA-Islamic Search Engine &bull; DSA Project &bull; NUST SEECS'
    '</div>',
    unsafe_allow_html=True,
)
