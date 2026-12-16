"""
Search results display for the LCQA-Islamic search engine (Afrasyab).

Agreed interface:

    render_results(output, get_documents)

    output:        the dict returned by SearchEngine.search()
                   {"query", "results": [(doc_id, score), ...], "total_matches",
                    "unknown_terms", "barrels_used", "time_ms"}
    get_documents: a function that takes a list of doc_ids and returns their
                   full records (a list of documents, or a dict doc_id -> document)

What it shows:
    1. Search statistics: matching documents, ranked results, search time,
       barrels loaded from disk, and query words that are not in the lexicon.
    2. The ranked results, RESULTS_PER_PAGE per page. Each result has its rank,
       relevance score, question (title), answer (content) and supporting
       context, with the query words highlighted.

Only the documents on the current page are fetched, so a top-k of 50 still
reads just 10 records per page.

Query words are found with the same tokenizer that built the index, so the
highlighted words are exactly the words the engine matched.

make_get_documents(docs_path) is an optional helper: it builds a
doc_id -> byte offset table for documents.jsonl once, so each page of
results is read with a few seeks instead of scanning the whole file.
"""

import html
import json
import math
import re
import time

import streamlit as st

from src.tokenizer import tokenize_text


RESULTS_PER_PAGE = 10
ANSWER_PREVIEW_WORDS = 60
SNIPPET_WORDS = 50

# Same word rule as src/tokenizer.py. The brackets make re.split() keep the
# words, so the parts alternate: text between words, word, text between words, ...
WORD_SPLIT = re.compile(r"([^\W_]+)")

# Preprocessing leaves <D> between the passages of the context field (I19)
PASSAGE_MARKER = re.compile(r"<[A-Z]>")

# session_state keys, prefixed so they don't clash with app.py or layout.py
PAGE_KEY = "lcqa_results_page"
SIGNATURE_KEY = "lcqa_results_signature"

# Default look in the agreed palette. Zainab's styles.py can override the
# colours by setting --lcqa-green, --lcqa-cream and --lcqa-gold.
RESULTS_CSS = """
<style>
.lcqa-result-head { display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap; }
.lcqa-rank {
    background: var(--lcqa-green, #1F4D3A); color: var(--lcqa-cream, #F7F1E3);
    font-weight: 700; border-radius: 999px; padding: 0.15rem 0.7rem;
}
.lcqa-score { font-weight: 600; }
.lcqa-doc-id { opacity: 0.65; font-size: 0.85rem; }
.lcqa-score-track {
    flex: 1; min-width: 6rem; max-width: 14rem; height: 0.45rem;
    background: rgba(201, 162, 39, 0.2); border-radius: 999px; overflow: hidden;
}
.lcqa-score-fill { height: 100%; background: var(--lcqa-gold, #C9A227); }
.lcqa-label {
    text-transform: uppercase; letter-spacing: 0.06em; font-size: 0.72rem;
    font-weight: 700; opacity: 0.7; margin: 0.8rem 0 0.2rem 0;
}
.lcqa-question { font-size: 1.12rem; font-weight: 600; line-height: 1.45; }
.lcqa-text { line-height: 1.6; }
.lcqa-snippet {
    line-height: 1.6; border-left: 3px solid var(--lcqa-gold, #C9A227);
    padding-left: 0.75rem;
}
.lcqa-hit {
    background: var(--lcqa-gold, #C9A227); color: #1B1B1B;
    padding: 0 0.15rem; border-radius: 0.2rem;
}
.lcqa-results-heading { font-weight: 600; margin: 0.5rem 0; }
.lcqa-page-info { text-align: center; padding-top: 0.45rem; }
</style>
"""


# ---------------------------------------------------------------------------
# Text helpers (no Streamlit calls, so they can be tested on their own)
# ---------------------------------------------------------------------------

def get_query_terms(output):
    """
    The query words the engine actually searched for: the query tokenized
    like the index, minus the words that are not in the lexicon.
    """

    unknown = set(output.get("unknown_terms") or [])

    return {term for term in tokenize_text(output.get("query", "")) if term not in unknown}


def get_related_terms(output):
    """
    Words close in meaning to the query words (from Word2Vec), as a set.
    Only semantic and hybrid searches return them.
    """

    related = output.get("related_terms") or {}

    return {word for words in related.values() for word in words}


def highlight(text, terms):
    """
    Returns the text as safe HTML, with every query word wrapped in <mark>.

    The text is split into words and the gaps between them. Every part is
    escaped, so text from the dataset can never inject HTML. A word is marked
    only if the whole word matches, so "pray" does not mark "prayer".
    """

    if not isinstance(text, str):
        return ""

    parts = WORD_SPLIT.split(text)
    pieces = []

    for index, part in enumerate(parts):

        safe = html.escape(part)

        # Odd positions hold the words captured by WORD_SPLIT
        if index % 2 == 1 and part.lower() in terms:
            safe = f'<mark class="lcqa-hit">{safe}</mark>'

        pieces.append(safe)

    joined = "".join(pieces)

    # "$" would start a LaTeX formula in st.markdown. Line breaks become <br>
    # so the block has no blank lines and Markdown leaves the HTML alone.
    return joined.replace("$", "&#36;").replace("\n", "<br>")


def count_hits(text, terms):
    """Number of query word occurrences in the text."""

    return sum(1 for token in tokenize_text(text) if token in terms)


def shorten(text, max_words):
    """
    Returns (first max_words words, was_shortened).
    """

    words = text.split()

    if len(words) <= max_words:
        return text, False

    return " ".join(words[:max_words]) + " ΓÇª", True


def make_snippet(text, terms, max_words=SNIPPET_WORDS):
    """
    A window of about max_words words around the first query word, so the
    snippet shows why the document matched rather than just its first line.
    """

    words = text.split()

    if len(words) <= max_words:
        return text

    first_hit = 0

    for position, word in enumerate(words):
        if any(token in terms for token in tokenize_text(word)):
            first_hit = position
            break

    # Start a little before the hit, but never run past the end of the text
    start = max(0, first_hit - max_words // 4)
    start = min(start, len(words) - max_words)
    end = start + max_words

    snippet = " ".join(words[start:end])

    if start > 0:
        snippet = "ΓÇª " + snippet
    if end < len(words):
        snippet = snippet + " ΓÇª"

    return snippet


def split_passages(context):
    """Splits the context field into its passages at the <D> markers."""

    if not isinstance(context, str):
        return []

    return [passage.strip() for passage in PASSAGE_MARKER.split(context) if passage.strip()]


def best_passage(passages, terms):
    """The passage with the most query words (the first one on a tie)."""

    return max(passages, key=lambda passage: count_hits(passage, terms))


def fetch_documents(get_documents, doc_ids):
    """
    Calls get_documents and returns a dict doc_id -> document.
    Accepts either a list of documents or a dict from get_documents.
    """

    if not doc_ids:
        return {}

    records = get_documents(doc_ids)

    if not records:
        return {}

    if isinstance(records, dict):
        return {int(doc_id): document for doc_id, document in records.items() if document}

    return {document["doc_id"]: document for document in records if document}


# ---------------------------------------------------------------------------
# Optional document loader for app.py
# ---------------------------------------------------------------------------

def build_document_offsets(docs_path):
    """
    Reads documents.jsonl once and returns a hash map doc_id -> byte offset
    of that document's line. About 66k entries, a few MB of RAM.
    """

    offsets = {}
    id_pattern = re.compile(rb'^\{"doc_id":\s*(\d+)')

    with open(docs_path, "rb") as file:

        offset = 0

        for line in file:

            match = id_pattern.match(line)

            if match:
                offsets[int(match.group(1))] = offset
            elif line.strip():
                # doc_id is not the first key: fall back to parsing the line
                offsets[json.loads(line)["doc_id"]] = offset

            offset += len(line)

    return offsets


def make_get_documents(docs_path):
    """
    Returns a get_documents(doc_ids) function for render_results.

    The offset table is built once. Each call then seeks straight to the
    wanted lines (O(1) lookup per document) instead of scanning the file.
    In app.py, wrap the call in st.cache_resource so it runs only once.
    """

    offsets = build_document_offsets(docs_path)

    def get_documents(doc_ids):

        documents = {}
        known = [doc_id for doc_id in set(doc_ids) if doc_id in offsets]

        with open(docs_path, "rb") as file:

            # Reading in file order keeps the seeks moving forward
            for doc_id in sorted(known, key=offsets.get):
                file.seek(offsets[doc_id])
                documents[doc_id] = json.loads(file.readline())

        return documents

    return get_documents


# ---------------------------------------------------------------------------
# Streamlit rendering
# ---------------------------------------------------------------------------

def render_statistics(output, fetch_ms):
    """Shows what the search did, so the DSA work is visible in the demo."""

    results = output.get("results") or []
    barrels = output.get("barrels_used") or []

    if "num_barrels" in output:
        barrel_value = f"{len(barrels)} of {output['num_barrels']}"
    else:
        barrel_value = str(len(barrels))

    if output.get("mode") == "semantic":
        # Semantic search compares document vectors, not barrel postings
        barrel_value = "0 (vectors)"

    matches_label = (
        "Similar documents" if output.get("mode") == "semantic" else "Matching documents"
    )

    matches_col, ranked_col, time_col, barrels_col = st.columns(4)

    matches_col.metric(matches_label, f"{output.get('total_matches', 0):,}")
    ranked_col.metric("Ranked results", f"{len(results):,}")
    time_col.metric("Search time", f"{output.get('time_ms', 0.0):.1f} ms")
    barrels_col.metric("Barrels loaded", barrel_value)

    details = []

    if barrels:
        details.append("Barrels read: " + ", ".join(str(barrel_id) for barrel_id in barrels))
    if fetch_ms is not None:
        details.append(f"Documents for this page fetched in {fetch_ms:.1f} ms")

    if details:
        st.caption(" ┬╖ ".join(details))

    unknown = output.get("unknown_terms") or []

    related = output.get("related_terms") or {}

    if related:
        st.caption(
            "Related words (Word2Vec): "
            + " ┬╖ ".join(f"**{word}** ΓåÆ {', '.join(similar)}" for word, similar in related.items())
        )

    if output.get("mode") == "hybrid" and not output.get("semantic_used"):
        st.warning(
            "Semantic search is not available for this index, so these are "
            "keyword (OR) results only."
        )

    if unknown and output.get("mode") != "semantic":
        st.warning("Not in the index, so left out of the search: " + ", ".join(unknown))


SEMANTIC_EXPLANATION = (
    "**Semantic search (Word2Vec).** Word2Vec is trained on the whole "
    "collection, so words used in similar contexts get similar vectors "
    "(salah Γëê namaz Γëê prayer). Each document is the IDF- and field-weighted "
    "average of its word vectors (question 3.0, answer 1.0, context 0.5), and "
    "the query is encoded the same way. The score is the **cosine "
    "similarity** between the two, from 0 to 1, so a document can match "
    "without containing the exact query words. Misspelled or unseen words "
    "fall back to character n-gram vectors (FastText-style)."
)

HYBRID_EXPLANATION = (
    "**Hybrid search.** The keyword (OR) BM25F scores are divided by the best "
    "keyword score so they run from 0 to 1, then averaged with the semantic "
    "cosine similarity: **score = 0.5 ├ù keyword + 0.5 ├ù semantic**. Documents "
    "that both contain the words and match the meaning rise to the top."
)


def render_ranking_explanation(mode=None):
    """A short note on the scoring, for users and for the viva demo."""

    with st.expander("How are these results ranked?"):

        if mode == "semantic":
            st.markdown(SEMANTIC_EXPLANATION)
            return

        if mode == "hybrid":
            st.markdown(HYBRID_EXPLANATION + "\n\n" + SEMANTIC_EXPLANATION)
            st.markdown("**Keyword part:**")

        st.markdown(
            "Each result's score combines three signals:\n\n"
            "1. **Word frequency (BM25F).** For every query word, "
            "**idf = ln(1 + (N ΓêÆ df + 0.5) / (df + 0.5))**, so rare words "
            "count more than common ones. The word's count in each field is "
            "weighted (**question 3.0, answer 1.0, context 0.5**) and divided "
            "by the field's length relative to the average, then saturated "
            "with **k1 = 1.2, b = 0.75**, so repeating a word helps less "
            "and less.\n"
            "2. **Word position.** The top 200 candidates get a bonus when "
            "the query words appear close together (within 5 words) and "
            "when they appear near the start of the question or answer.\n"
            "3. **Metadata.** A small bonus for fuller answers, based on "
            "the document's answer length.\n\n"
            "Ties go to the lower document ID. The bar next to each score "
            "compares it with the top result."
        )


def render_no_results(output):
    """Explains why nothing was found."""

    unknown = output.get("unknown_terms") or []
    known = get_query_terms(output)

    if output.get("mode") == "semantic":
        st.info("No document is close in meaning to this query. Try other words.")
    elif not known and unknown:
        st.info("None of these words are in the index. Check the spelling or try other words.")
    else:
        st.info(
            "No document contains all of these words. "
            "Try fewer words, or search for any of the words (OR mode)."
        )


def render_result(rank, doc_id, score, top_score, document, terms,
                  hits_label="Query words found"):
    """One result: rank, score, question, answer and supporting context."""

    with st.container(border=True):

        percent = (score / top_score * 100) if top_score > 0 else 0

        st.markdown(
            '<div class="lcqa-result-head">'
            f'<span class="lcqa-rank">#{rank}</span>'
            f'<span class="lcqa-score">Score {score:.3f}</span>'
            f'<span class="lcqa-score-track"><span class="lcqa-score-fill" '
            f'style="display:block;width:{percent:.0f}%"></span></span>'
            f'<span class="lcqa-doc-id">Document {doc_id}</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        if document is None:
            st.warning(f"Document {doc_id} could not be loaded.")
            return

        title = document.get("title", "")
        content = document.get("content", "")
        passages = split_passages(document.get("context", ""))

        # Question
        st.markdown('<div class="lcqa-label">Question</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="lcqa-question">{highlight(title, terms)}</div>',
            unsafe_allow_html=True,
        )

        # Answer: a preview, and the full text in an expander if it is long
        preview, shortened = shorten(content, ANSWER_PREVIEW_WORDS)

        st.markdown('<div class="lcqa-label">Answer</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="lcqa-text">{highlight(preview, terms)}</div>',
            unsafe_allow_html=True,
        )

        if shortened:
            with st.expander("Read the full answer"):
                st.markdown(
                    f'<div class="lcqa-text">{highlight(content, terms)}</div>',
                    unsafe_allow_html=True,
                )

        # Where the query words were found, per field
        context_hits = sum(count_hits(passage, terms) for passage in passages)

        st.caption(
            f"{hits_label}: question {count_hits(title, terms)} ┬╖ "
            f"answer {count_hits(content, terms)} ┬╖ context {context_hits}"
        )

        # Context: the best passage as a snippet, every passage in an expander
        if passages:

            snippet = make_snippet(best_passage(passages, terms), terms)

            st.markdown('<div class="lcqa-label">From the context</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="lcqa-snippet">{highlight(snippet, terms)}</div>',
                unsafe_allow_html=True,
            )

            label = "passage" if len(passages) == 1 else "passages"

            with st.expander(f"Supporting context ({len(passages)} {label})"):
                for number, passage in enumerate(passages, start=1):
                    st.markdown(f"**Passage {number}**")
                    st.markdown(
                        f'<div class="lcqa-text">{highlight(passage, terms)}</div>',
                        unsafe_allow_html=True,
                    )


def current_page(output, total_pages):
    """
    The page to show. Goes back to the first page whenever the results change
    (a new query, mode or top-k).
    """

    signature = (output.get("query"), tuple(doc_id for doc_id, _ in output["results"]))

    if st.session_state.get(SIGNATURE_KEY) != signature:
        st.session_state[SIGNATURE_KEY] = signature
        st.session_state[PAGE_KEY] = 0

    page = st.session_state.get(PAGE_KEY, 0)

    return min(max(page, 0), total_pages - 1)


def change_page(step):
    """Button callback: runs before Streamlit reruns the script."""

    st.session_state[PAGE_KEY] = st.session_state.get(PAGE_KEY, 0) + step


def render_pagination(page, total_pages):
    """Previous / Next buttons with the page number between them."""

    previous_col, info_col, next_col = st.columns([1, 2, 1])

    with previous_col:
        st.button("ΓåÉ Previous", key="lcqa_previous_page", disabled=page == 0,
                  on_click=change_page, args=(-1,))

    with info_col:
        st.markdown(
            f'<div class="lcqa-page-info">Page {page + 1} of {total_pages}</div>',
            unsafe_allow_html=True,
        )

    with next_col:
        st.button("Next ΓåÆ", key="lcqa_next_page", disabled=page >= total_pages - 1,
                  on_click=change_page, args=(1,))


def render_results(output, get_documents):
    """
    Displays the output of SearchEngine.search(). See the module docstring.
    """

    if not output or not str(output.get("query", "")).strip():
        return

    st.markdown(RESULTS_CSS, unsafe_allow_html=True)

    results = list(output.get("results") or [])

    if not results:
        render_statistics(output, None)
        render_no_results(output)
        return

    terms = get_query_terms(output)

    # Work out the page, then fetch only the documents on it
    total_pages = math.ceil(len(results) / RESULTS_PER_PAGE)
    page = current_page(output, total_pages)
    start = page * RESULTS_PER_PAGE
    page_results = results[start:start + RESULTS_PER_PAGE]

    fetch_start = time.perf_counter()
    documents = fetch_documents(get_documents, [doc_id for doc_id, _ in page_results])
    fetch_ms = (time.perf_counter() - fetch_start) * 1000

    render_statistics(output, fetch_ms)
    render_ranking_explanation(output.get("mode"))

    # Semantic results may match through related words, so mark those too
    related = get_related_terms(output)
    terms = terms | related
    hits_label = "Query and related words found" if related else "Query words found"

    st.markdown(
        f'<div class="lcqa-results-heading">Showing results {start + 1}ΓÇô'
        f'{start + len(page_results)} of {len(results)}</div>',
        unsafe_allow_html=True,
    )

    top_score = max(score for _, score in results)

    for offset, (doc_id, score) in enumerate(page_results):
        render_result(start + offset + 1, doc_id, score, top_score,
                      documents.get(doc_id), terms, hits_label)

    if total_pages > 1:
        render_pagination(page, total_pages)
