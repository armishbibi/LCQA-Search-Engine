"""
Builds every index file from documents.jsonl in one streaming pass.

    python -m src.build_index

Documents are read one at a time, so the collection is never held in
memory. For each document the build:
    1. tokenizes title / content / context and adds new words to the Lexicon
    2. appends its entry to the forward index file (doc -> terms)
    3. appends its postings to compact per-term arrays (the inverted index)
    4. records field lengths and metadata for ranking
    5. writes its tokens to a temporary corpus file for Word2Vec
       (only when gensim is installed; otherwise semantic search is skipped)

Postings are sorted in batches with NumPy and merged into binary barrels, Word2Vec is trained
from the corpus file, and document vectors are built from the forward index.

Files written to indexes/:
    lexicon.json                    word -> term ID
    forward_index.bin / forward_directory.npy
    barrels/barrel_<id>.bin, barrels/term_directory.npy, barrels/barrel_ranges.json
    doc_stats.npy                   field lengths + answer length per doc_id
    semantic_index.npz              Word2Vec vectors + document vectors
    autocomplete_stats.json         term ID -> document frequency
    index_info.json                 counts and settings
"""

import contextlib
import json
import os
import time
import numpy as np

from src.barrels import MAX_TF, BarrelWriter
from src.forward_index import ForwardIndexReader, ForwardIndexWriter
from src.lexicon import Lexicon
from src.ranking import DocStats
from src.semantic import GENSIM_MISSING_MESSAGE, SemanticIndex, gensim_available
from src.tokenizer import tokenize_document


# File locations
PROCESSED_PATH = "data/processed/documents.jsonl"
SAMPLE_PATH = "data/sample/sample_documents.jsonl"

# Use the full processed dataset when it exists, otherwise the small sample
DATA_PATH = PROCESSED_PATH if os.path.exists(PROCESSED_PATH) else SAMPLE_PATH
MAX_DOCUMENTS = None
INDEX_PATH = "indexes"

# Maximum number of terms in each barrel
TERMS_PER_BARREL = 1000

# Maximum number of positions in each barrel (4 bytes each on disk).
# Stops common words from making one barrel much bigger than the rest.
MAX_POSITIONS_PER_BARREL = 1000000

# Words seen fewer times than this get no Word2Vec vector of their own
# (they still get one from their character n-grams)
SEMANTIC_MIN_COUNT = 5

# Documents added later through the UI (replayed when the engine starts)
DELTA_FILE = "delta_documents.jsonl"

CORPUS_FILE = "_word2vec_corpus.txt"

# Word2Vec trains on title + answer + this many words of the context
SEMANTIC_CONTEXT_WORDS = 200

# Word positions sorted and written to disk at a time (bounds build RAM)
RUN_TOKENS = 10_000_000

FIELDS = ("title", "content", "context")


def iter_documents(filepath, limit=None):
    """Yields documents from a JSONL file one at a time, validating them."""

    seen_ids = set()
    count = 0

    with open(filepath, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            document = json.loads(line)

            for field in ("doc_id", "title", "content", "context", "metadata"):
                if field not in document:
                    raise ValueError(
                        f"Missing field '{field}' at line {line_number}"
                    )

            doc_id = document["doc_id"]

            if not isinstance(doc_id, int) or doc_id < 0:
                raise ValueError(f"Invalid doc_id at line {line_number}")

            if doc_id in seen_ids:
                raise ValueError(f"Duplicate doc_id: {doc_id}")

            seen_ids.add(doc_id)
            yield document

            count += 1
            if limit is not None and count >= limit:
                break


def load_documents(filepath, limit=None):
    """All documents as a list (small files only)."""
    return list(iter_documents(filepath, limit))


def answer_length(document):
    metadata = document.get("metadata") or {}
    value = metadata.get("answer_length")
    if isinstance(value, (int, float)):
        return value
    return len(str(document.get("content", "")).split())


class RunBuilder:
    """
    The inverted index under construction.

    Postings are collected per document as NumPy arrays. Every RUN_TOKENS
    word positions they are sorted by term ID once (in C, not per word in
    Python) and written to a temporary "run" file. At the end the runs are
    merged term by term into the barrels. RAM therefore holds only one batch,
    whatever the size of the collection.
    """

    def __init__(self, run_dir):
        os.makedirs(run_dir, exist_ok=True)
        self.run_dir = run_dir
        self.runs = []
        self._reset()

    def _reset(self):
        self._terms, self._docs, self._tf, self._positions = [], [], [], []
        self._tokens = 0

    def add_document(self, doc_id, terms, tf, positions):
        """terms sorted; positions grouped by term, then field, then position."""
        self._terms.append(terms)
        self._docs.append(np.full(len(terms), doc_id, dtype=np.uint32))
        self._tf.append(tf)
        self._positions.append(positions)
        self._tokens += len(positions)
        if self._tokens >= RUN_TOKENS:
            self.flush()

    def flush(self):
        if not self._terms:
            return
        terms = np.concatenate(self._terms)
        docs = np.concatenate(self._docs)
        tf = np.concatenate(self._tf)
        positions = np.concatenate(self._positions)
        self._reset()

        # Documents were added in doc_id order; a stable sort by term keeps
        # that order inside every term
        order = np.argsort(terms, kind="stable")
        npos = tf.sum(axis=1, dtype=np.int64)
        old_start = np.concatenate(([0], np.cumsum(npos)[:-1]))[order]
        npos = npos[order]
        new_start = np.concatenate(([0], np.cumsum(npos)[:-1]))
        gather = np.repeat(old_start - new_start, npos) + np.arange(len(positions))

        run = os.path.join(self.run_dir, f"run_{len(self.runs)}")
        np.save(run + "_terms.npy", terms[order])
        np.save(run + "_docs.npy", docs[order])
        np.save(run + "_tf.npy", tf[order])
        np.save(run + "_pos.npy", positions[gather])
        self.runs.append(run)

    def merge(self, num_terms, writer):
        """Writes every term (all runs, in doc order) to the barrel writer."""
        self.flush()
        runs = []
        def load(path):
            # Plain ndarray view of the memory map: slicing a np.memmap
            # object is several times slower
            return np.load(path, mmap_mode="r").view(np.ndarray)

        for run in self.runs:
            terms = load(run + "_terms.npy")
            tf = load(run + "_tf.npy")
            pair_start = np.searchsorted(terms, np.arange(num_terms + 1)).tolist()
            pos_cum = np.concatenate(([0], np.cumsum(tf.sum(axis=1, dtype=np.int64))))
            runs.append((
                pair_start,
                pos_cum[pair_start].tolist(),
                load(run + "_docs.npy"),
                tf,
                load(run + "_pos.npy"),
            ))

        doc_freqs = np.zeros(num_terms, dtype=np.int64)
        for run in runs:
            doc_freqs += np.diff(np.asarray(run[0]))

        for term_id in range(num_terms):
            parts = []
            for pair_start, pos_start, docs, tf, positions in runs:
                a, b = pair_start[term_id], pair_start[term_id + 1]
                if b > a:
                    parts.append((docs[a:b], tf[a:b],
                                  positions[pos_start[term_id]:pos_start[term_id + 1]]))
            if not parts:
                continue
            if len(parts) == 1:
                writer.add_term(term_id, *parts[0])
            else:
                writer.add_term(term_id, *(np.concatenate(x) for x in zip(*parts)))

        del runs
        return doc_freqs

    def cleanup(self):
        for run in self.runs:
            for part in ("_terms", "_docs", "_tf", "_pos"):
                _remove(run + part + ".npy")
        try:
            os.rmdir(self.run_dir)
        except OSError:
            pass


def document_arrays(lexicon, tokenized):
    """
    One document's postings as arrays, computed with NumPy:
        terms      uint32[n]      distinct term IDs, sorted
        tf         uint16[n, 3]   occurrences in title / content / context
        positions  uint32[...]    grouped by term, then field, then position
    New words are added to the lexicon in first-seen order.
    """
    fields = [tokenized[name][:MAX_TF] for name in FIELDS]
    tokens = fields[0] + fields[1] + fields[2]

    term_to_id = lexicon.term_to_id
    for token in dict.fromkeys(tokens):
        if token not in term_to_id:
            lexicon.add_term(token)

    n = len(tokens)
    if n == 0:
        return (np.zeros(0, np.uint32), np.zeros((0, 3), np.uint16),
                np.zeros(0, np.uint32))

    ids = np.fromiter(map(term_to_id.__getitem__, tokens), dtype=np.uint32, count=n)
    lengths = [len(f) for f in fields]
    field_codes = np.repeat(np.arange(3, dtype=np.int64), lengths)
    positions = np.concatenate([np.arange(k, dtype=np.uint32) for k in lengths])

    order = np.argsort(ids, kind="stable")
    ids = ids[order]
    new_group = np.empty(n, dtype=bool)
    new_group[0] = True
    np.not_equal(ids[1:], ids[:-1], out=new_group[1:])
    group = np.cumsum(new_group) - 1
    terms = ids[new_group]
    tf = np.bincount(group * 3 + field_codes[order], minlength=len(terms) * 3)
    return terms, tf.astype(np.uint16).reshape(-1, 3), positions[order]


def _remove(path):
    if os.path.exists(path):
        os.remove(path)


def build_indexes():

    start_time = time.perf_counter()

    os.makedirs(INDEX_PATH, exist_ok=True)
    corpus_path = os.path.join(INDEX_PATH, CORPUS_FILE)

    # Old monolithic files from earlier versions are no longer used
    for old in ("forward_index.json", "inverted_index.json", DELTA_FILE):
        _remove(os.path.join(INDEX_PATH, old))

    # Word2Vec needs gensim. Without it the keyword index is still built
    # and semantic search is marked unavailable.
    semantic_enabled = gensim_available()
    if not semantic_enabled:
        print("WARNING: " + GENSIM_MISSING_MESSAGE)

    print("Reading, tokenizing and indexing documents...")

    lexicon = Lexicon()
    runs = RunBuilder(os.path.join(INDEX_PATH, "_runs"))
    forward_writer = ForwardIndexWriter(INDEX_PATH)
    field_lengths = {}
    answer_lengths = {}
    num_documents = 0

    corpus_file = (
        open(corpus_path, "w", encoding="utf-8")
        if semantic_enabled
        else contextlib.nullcontext()
    )

    with corpus_file as corpus:

        for document in iter_documents(DATA_PATH, MAX_DOCUMENTS):

            doc_id = document["doc_id"]
            tokenized = tokenize_document(document)

            terms, tf, positions = document_arrays(lexicon, tokenized)
            runs.add_document(doc_id, terms, tf, positions)
            forward_writer.add(doc_id, terms, tf)

            field_lengths[doc_id] = [len(tokenized[name]) for name in FIELDS]
            answer_lengths[doc_id] = answer_length(document)

            # Word2Vec training text: question, answer and the start of the
            # supporting passage (keeps training to about a minute)
            if corpus is not None:
                corpus.write(" ".join(
                    tokenized["title"] + tokenized["content"]
                    + tokenized["context"][:SEMANTIC_CONTEXT_WORDS]
                ))
                corpus.write("\n")

            num_documents += 1
            if num_documents % 5000 == 0:
                print(f"  {num_documents} documents, {lexicon.next_id} terms "
                      f"({time.perf_counter() - start_time:.0f} s)")

    forward_writer.close()

    if num_documents == 0:
        raise ValueError(f"No documents found in {DATA_PATH}")

    print("Documents indexed:", num_documents)
    print("Unique terms:", lexicon.next_id)

    print("Writing barrels...")

    barrel_dir = os.path.join(INDEX_PATH, "barrels")
    writer = BarrelWriter(barrel_dir, TERMS_PER_BARREL, MAX_POSITIONS_PER_BARREL)
    term_doc_freqs = runs.merge(lexicon.next_id, writer)
    writer.close()
    runs.cleanup()
    print(f"  done ({time.perf_counter() - start_time:.0f} s)")

    lexicon.save(os.path.join(INDEX_PATH, "lexicon.json"))

    # Ranking statistics, indexed by doc_id
    max_doc_id = max(field_lengths)
    lengths = np.zeros((max_doc_id + 1, 3), dtype=np.int32)
    answers = np.zeros(max_doc_id + 1, dtype=np.int32)
    for doc_id, value in field_lengths.items():
        lengths[doc_id] = value
        answers[doc_id] = answer_lengths[doc_id]
    DocStats(lengths, answers).save(os.path.join(INDEX_PATH, "doc_stats.npy"))
    del field_lengths, answer_lengths

    # Document frequencies for autocomplete ranking
    with open(os.path.join(INDEX_PATH, "autocomplete_stats.json"), "w",
              encoding="utf-8") as file:
        file.write(json.dumps(
            {str(t): int(df) for t, df in enumerate(term_doc_freqs.tolist()) if df}
        ))

    semantic_path = os.path.join(INDEX_PATH, "semantic_index.npz")

    if semantic_enabled:
        print("Training Word2Vec and building document vectors...")

        semantic_start = time.perf_counter()
        semantic_index = SemanticIndex(min_count=SEMANTIC_MIN_COUNT, sg=0)
        forward_reader = ForwardIndexReader(INDEX_PATH)
        semantic_index.build_from_files(
            corpus_path, lexicon, term_doc_freqs, num_documents, forward_reader
        )
        forward_reader.close()
        semantic_index.save(semantic_path)
        _remove(corpus_path)
        print(f"  Word2Vec vocabulary: {len(semantic_index.word_to_idx)} words "
              f"({time.perf_counter() - semantic_start:.1f} s)")
    else:
        # An old model would not match the new doc_ids and lexicon
        _remove(semantic_path)
        print("Skipped Word2Vec: semantic search is unavailable for this index.")

    barrel_sizes = writer.barrel_sizes

    index_info = {
        "total_docs": num_documents,
        "max_doc_id": int(max_doc_id),
        "unique_terms": lexicon.next_id,
        "num_barrels": len(writer.barrel_starts),
        "terms_per_barrel": TERMS_PER_BARREL,
        "max_positions_per_barrel": MAX_POSITIONS_PER_BARREL,
        "semantic_available": semantic_enabled,
    }

    with open(os.path.join(INDEX_PATH, "index_info.json"), "w",
              encoding="utf-8") as file:
        json.dump(index_info, file, indent=2)

    print("\nIndex building completed successfully!")
    print("Documents indexed:", num_documents)
    print("Unique terms:", lexicon.next_id)
    print("Number of barrels:", len(writer.barrel_starts))
    print("Largest barrel (positions):", max(barrel_sizes, default=0))
    print("Smallest barrel (positions):", min(barrel_sizes, default=0))
    print("Semantic search:", "available" if semantic_enabled else "UNAVAILABLE (gensim missing)")
    print(f"Time taken: {time.perf_counter() - start_time:.1f} s")


if __name__ == "__main__":
    build_indexes()
