
import streamlit as st

from src.engine import SearchEngine
from src.search import MATCH_ALL, MATCH_ANY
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

@st.cache_resource
def load_search_engine():
    return SearchEngine()


@st.cache_resource
def load_document_store():
    return DocumentStore("data/processed/documents.jsonl")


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

except FileNotFoundError as error:
    st.error(f"Required project files were not found: {error}")
    st.info("Make sure the dataset and generated indexes are available.")
    st.stop()

except Exception as error:
    st.error(f"Could not initialize the search engine: {error}")
    st.stop()


# --------------------------------------------------
# SEARCH INPUT
# --------------------------------------------------

st.subheader("Search")

with st.form("search_form"):

    query = st.text_input(
        "Enter your question or keywords",
        placeholder="Example: zakat on gold"
    )

    col1, col2 = st.columns(2)

    with col1:
        search_mode = st.selectbox(
            "Search mode",
            ["AND (all words)", "OR (any word)"]
        )

    with col2:
        top_k = st.slider(
            "Number of results",
            min_value=1,
            max_value=100,
            value=20
        )

    search_button = st.form_submit_button(
        "🔍 Search",
        use_container_width=True
    )


# --------------------------------------------------
# PERFORM SEARCH
# --------------------------------------------------

if search_button:

    if not query.strip():
        st.warning("Please enter a search query.")

    else:

        mode = (
            MATCH_ALL
            if search_mode == "AND (all words)"
            else MATCH_ANY
        )

        try:

            with st.spinner("Searching the Islamic knowledge database..."):

                output = engine.search(
                    query=query,
                    mode=mode,
                    top_k=top_k
                )

            # Afrasyab's results renderer
            render_results(
                output,
                document_store.get_documents
            )

        except Exception as error:
            st.error(f"An error occurred during search: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "LCQA-Islamic Search Engine | DSA Project | NUST SEECS"
)
