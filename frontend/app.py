
import streamlit as st

from src.engine import SearchEngine
from src.search import MATCH_ALL, MATCH_ANY
from frontend.document_store import DocumentStore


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
# INITIALIZE SEARCH ENGINE
# --------------------------------------------------

try:
    engine = load_search_engine()
    document_store = load_document_store()

except FileNotFoundError as error:
    st.error(f"Required project files were not found: {error}")
    st.info("Make sure the full dataset and generated indexes are available.")
    st.stop()

except Exception as error:
    st.error(f"Could not initialize the search engine: {error}")
    st.stop()


# --------------------------------------------------
# SEARCH SETTINGS AND INPUT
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
            max_value=20,
            value=10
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

                results = output["results"]

                doc_ids = [
                    doc_id for doc_id, score in results
                ]

                documents = document_store.get_documents(doc_ids)

                documents_by_id = {
                    document["doc_id"]: document
                    for document in documents
                }

            # --------------------------------------
            # SEARCH STATISTICS
            # --------------------------------------

            st.divider()
            st.subheader("Search Results")

            stat1, stat2, stat3 = st.columns(3)

            stat1.metric(
                "Matching documents",
                output["total_matches"]
            )

            stat2.metric(
                "Search time",
                f"{output['time_ms']:.2f} ms"
            )

            stat3.metric(
                "Barrels accessed",
                len(output["barrels_used"])
            )

            st.caption(
                f"Query: {query} | Mode: {search_mode} | "
                f"Showing top {len(results)} results"
            )

            # --------------------------------------
            # UNKNOWN TERMS
            # --------------------------------------

            if output["unknown_terms"]:
                st.warning(
                    "Words not found in the index: "
                    + ", ".join(output["unknown_terms"])
                )

            # --------------------------------------
            # DISPLAY RESULTS
            # --------------------------------------

            if not results:
                st.info("No matching documents found.")

            else:

                for rank, (doc_id, score) in enumerate(
                    results, start=1
                ):

                    document = documents_by_id.get(doc_id)

                    if document is None:
                        continue

                    with st.container(border=True):

                        st.markdown(
                            f"**Result {rank}** "
                            f"· Document ID: {doc_id} "
                            f"· Score: {score:.3f}"
                        )

                        st.markdown("### " + document["title"])

                        st.markdown("**Answer**")
                        st.write(document["content"])

                        with st.expander(
                            "View supporting context / Hadith"
                        ):
                            st.write(document["context"])

        except Exception as error:
            st.error(f"An error occurred during search: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "LCQA-Islamic Search Engine | DSA Project | "
    "NUST SEECS"
)
