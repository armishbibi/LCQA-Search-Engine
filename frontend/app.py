
import streamlit as st
import json

from src.document_adder import DocumentAdder
from src.preprocessing import transform_record
from src.engine import MATCH_HYBRID, MATCH_SEMANTIC, SearchEngine
from src.search import MATCH_ALL, MATCH_ANY
from src.autocomplete import Autocomplete

from frontend.autocomplete_input import autocomplete_search_input
from frontend.document_store import DocumentStore
from frontend.results import render_results


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="LCQA Islamic Search Engine",
    page_icon="📖",
    layout="wide"
)


# --------------------------------------------------
# LOAD BACKEND COMPONENTS
# --------------------------------------------------

SEARCH_MODES = {
    "AND (all words)": MATCH_ALL,
    "OR (any word)": MATCH_ANY,
    "Semantic (meaning, Word2Vec)": MATCH_SEMANTIC,
    "Hybrid (keywords + meaning)": MATCH_HYBRID,
}


@st.cache_resource
def load_search_engine():
    engine = SearchEngine()
    # Warm-up query: loads the first barrel pages and vectors into memory,
    # so the user's first search is as fast as the rest.
    engine.search("allah", MATCH_ANY, top_k=1)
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
# APPLICATION HEADER
# --------------------------------------------------

st.title("📖 LCQA Islamic Search Engine")

st.markdown(
    "Search Islamic questions, answers, and supporting "
    "Hadith references using our DSA-based search engine."
)

st.divider()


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
# SEARCH INPUT AND LIVE AUTOCOMPLETE (ISOLATED FRAGMENT)
# --------------------------------------------------

@st.fragment
def render_search_input_fragment():
    component_state = st.session_state.get("lcqa_query_component", {})
    input_state = component_state.get("input_state")

    if isinstance(input_state, dict):
        active_query = str(
            input_state.get("query", st.session_state["lcqa_query"])
        )
    else:
        active_query = st.session_state["lcqa_query"]

    suggestions = (
        autocomplete.suggest_last_word(active_query, limit=5)
        if active_query.strip()
        else []
    )

    query, submit_seq = autocomplete_search_input(
        "Enter your question or keywords",
        suggestions=suggestions,
        placeholder="Example: zakat on gold",
        default=st.session_state["lcqa_query"],
        cache_version=len(engine.lexicon.term_to_id),
        key="lcqa_query_component",
    )

    st.session_state["lcqa_query"] = query

    if submit_seq > st.session_state["lcqa_last_submit_seq"]:
        st.session_state["lcqa_last_submit_seq"] = submit_seq
        st.session_state["lcqa_pending_search"] = True
        st.rerun()


st.subheader("Search")

render_search_input_fragment()


# --------------------------------------------------
# SEARCH OPTIONS
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    search_mode = st.selectbox(
        "Search mode",
        list(SEARCH_MODES)
    )

    if (
        SEARCH_MODES[search_mode] in (MATCH_SEMANTIC, MATCH_HYBRID)
        and not engine.semantic_available
    ):
        st.caption(
            "⚠️ Semantic search is not available: the index was built "
            "without gensim (use Python 3.13 and rebuild)."
        )

with col2:

    top_k = st.slider(
        "Number of results",
        min_value=1,
        max_value=100,
        value=20
    )


search_button = st.button(
    "🔍 Search",
    use_container_width=True,
    type="primary"
)


# --------------------------------------------------
# PERFORM SEARCH AND PRESERVE RESULTS
# --------------------------------------------------

submitted_via_enter = st.session_state.pop("lcqa_pending_search", False)

if search_button or submitted_via_enter:

    current_query = st.session_state["lcqa_query"]

    if not current_query.strip():

        st.session_state["lcqa_search_output"] = None
        st.warning("Please enter a search query.")

    else:

        mode = SEARCH_MODES[search_mode]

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

    render_results(
        saved_output,
        document_store.get_documents
    )


# --------------------------------------------------
# ADD NEW DOCUMENTS
# --------------------------------------------------

st.divider()
st.subheader("Add a New Document")

document_adder = DocumentAdder(engine, document_store)

tab_json, tab_txt, tab_manual = st.tabs(
    ["Upload JSON", "Upload TXT", "Manual Entry"]
)


def add_and_report(document):

    try:

        result = document_adder.add_document(document)

        st.success(
            f"Document added successfully! Document ID: {result['doc_id']}"
        )

        st.write(f"New terms: {result['new_terms']}")
        st.write(f"Total documents: {result['total_docs']}")

    except Exception as error:

        st.error(f"Could not add document: {error}")


# --------------------------------------------------
# JSON UPLOAD
# --------------------------------------------------

with tab_json:

    uploaded_json = st.file_uploader(
        "Choose a JSON or JSONL file",
        type=["json", "jsonl"],
        key="json_upload"
    )

    if st.button("Add JSON Document"):

        if uploaded_json is None:

            st.warning("Please upload a JSON file.")

        else:

            try:

                raw_text = uploaded_json.getvalue().decode("utf-8")

                if uploaded_json.name.lower().endswith(".jsonl"):

                    records = [
                        json.loads(line)
                        for line in raw_text.splitlines()
                        if line.strip()
                    ]

                else:

                    records = json.loads(raw_text)

                if isinstance(records, dict):
                    records = [records]

                if not isinstance(records, list) or len(records) != 1:

                    raise ValueError(
                        "Please provide exactly one JSON document."
                    )

                record = records[0]

                if not isinstance(record, dict):

                    raise ValueError(
                        "The JSON document must be an object."
                    )

                # Standard project document format.
                if all(
                    key in record
                    for key in ["title", "content", "context"]
                ):

                    document = {
                        "title": record["title"],
                        "content": record["content"],
                        "context": record["context"],
                        "metadata": record.get("metadata", {})
                    }

                # Original LCQA dataset format.
                elif all(
                    key in record
                    for key in ["Question", "Answer", "document"]
                ):

                    document = transform_record(record, 1)

                    if document is None:

                        raise ValueError(
                            "The raw LCQA document contains empty required fields."
                        )

                    document.pop("doc_id", None)

                else:

                    raise ValueError("Unrecognized JSON format.")

                add_and_report(document)

            except Exception as error:

                st.error(f"Invalid JSON: {error}")


# --------------------------------------------------
# TXT UPLOAD
# --------------------------------------------------

with tab_txt:

    txt_title = st.text_input(
        "Document title",
        key="txt_title"
    )

    txt_context = st.text_area(
        "Supporting context",
        key="txt_context"
    )

    uploaded_txt = st.file_uploader(
        "Choose a TXT file containing the answer",
        type=["txt"],
        key="txt_upload"
    )

    if st.button("Add TXT Document"):

        if (
            not txt_title.strip()
            or not txt_context.strip()
            or uploaded_txt is None
        ):

            st.warning(
                "Please provide a title, context, and TXT file."
            )

        else:

            try:

                answer = uploaded_txt.getvalue().decode("utf-8")

                document = {
                    "title": txt_title,
                    "content": answer,
                    "context": txt_context,
                    "metadata": {
                        "answer_length": len(answer.split()),
                        "context_length": len(txt_context.split())
                    }
                }

                add_and_report(document)

            except Exception as error:

                st.error(f"Could not read TXT file: {error}")


# --------------------------------------------------
# MANUAL ENTRY
# --------------------------------------------------

with tab_manual:

    with st.form("manual_document_form"):

        manual_title = st.text_input("Question / Title")

        manual_content = st.text_area("Answer / Content")

        manual_context = st.text_area("Supporting Context")

        manual_submit = st.form_submit_button("Add Document")

    if manual_submit:

        document = {
            "title": manual_title,
            "content": manual_content,
            "context": manual_context,
            "metadata": {
                "answer_length": len(manual_content.split()),
                "context_length": len(manual_context.split())
            }
        }

        add_and_report(document)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "LCQA-Islamic Search Engine | DSA Project | NUST SEECS"
)
