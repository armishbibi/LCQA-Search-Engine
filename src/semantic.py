"""
Semantic search with Word2Vec word embeddings (no transformers / LLMs).

Word vectors
    Trained on the indexed collection with gensim's Word2Vec (negative
    sampling; CBOW for the full collection, skip-gram for small ones). Words used in similar contexts get similar vectors,
    so "salah" ends up close to "prayer" and "sadaqah" close to "charity".

Unknown words (FastText-style fallback)
    Every word vector is also added to buckets of its character n-grams
    ("<pr", "pra", "ray", ...). A word missing from the vocabulary (a typo,
    a rare inflection) gets the average of its n-gram buckets, so "praying"
    still lands near "prayer".

Documents and queries
    A document vector is the IDF-weighted, field-weighted sum of its word
    vectors (title > content > context), normalised to unit length. A query
    is encoded the same way and documents are ranked by cosine similarity,
    which is a single matrix-vector product over all documents.

Scale
    For the full collection the model streams a corpus file from disk
    (gensim corpus_file mode, all CPU cores), and document vectors are built
    from the forward index in chunks, so RAM stays well under 2 GB.
"""

import json
import math
import os
import zlib
from collections import Counter

import numpy as np

from src.ranking import DEFAULT_FIELD_WEIGHTS
from src.tokenizer import tokenize_text

DEFAULT_SUBWORD_BUCKETS = 16384

GENSIM_MISSING_MESSAGE = (
    "Semantic search is unavailable because gensim is not installed. "
    "Keyword search still works. To enable it, use Python 3.9-3.13 "
    "(gensim has no Windows wheel for 3.14 yet), run "
    "'pip install gensim==4.4.0', then rebuild: python -m src.build_index"
)


class SemanticUnavailableError(RuntimeError):
    """Raised when semantic search is requested but cannot run."""


def gensim_available():
    """True if gensim can be imported (needed only to train Word2Vec)."""
    try:
        import gensim.models  # noqa: F401
    except ImportError:
        return False
    return True


def _extract_ngrams(word, min_n=3, max_n=5):
    """Extracts boundary-marked character n-grams for a word."""
    padded = f"<{word}>"
    length = len(padded)
    ngrams = []
    for n in range(min_n, max_n + 1):
        if length < n:
            break
        for i in range(length - n + 1):
            ngrams.append(padded[i:i + n])
    return ngrams


def _hash_ngram(ngram, num_buckets=DEFAULT_SUBWORD_BUCKETS):
    """Deterministic hash of a character n-gram into [0, num_buckets)."""
    return zlib.crc32(ngram.encode("utf-8")) % num_buckets


def _normalize_rows(matrix):
    """L2-normalizes each row of a 2D array."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (matrix / norms).astype(np.float32)


def _normalize_vec(vec):
    """L2-normalizes a 1D vector."""
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        return (vec / norm).astype(np.float32)
    return vec.astype(np.float32)


def _idf(doc_freq, num_docs):
    return math.log((num_docs + 1) / (doc_freq + 1)) + 1.0


class SemanticIndex:
    """
    Word2Vec semantic index for fast cosine-similarity retrieval.
    """

    def __init__(
        self,
        vector_size=100,
        window=5,
        min_count=1,
        negative=5,
        epochs=5,
        learning_rate=0.025,
        min_n=3,
        max_n=5,
        num_buckets=DEFAULT_SUBWORD_BUCKETS,
        field_weights=None,
        seed=42,
        sg=1,
        sample=1e-4,
        workers=None,
    ):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.negative = negative
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.min_n = min_n
        self.max_n = max_n
        self.num_buckets = num_buckets
        self.field_weights = dict(field_weights or DEFAULT_FIELD_WEIGHTS)
        self.seed = seed
        self.sg = sg
        self.sample = sample
        self.workers = workers

        self.word_to_idx = {}
        self.word_vectors = np.zeros((0, vector_size), dtype=np.float32)
        self.subword_vectors = np.zeros((num_buckets, vector_size), dtype=np.float32)
        self.idf_weights = np.zeros((0,), dtype=np.float32)
        self.default_oov_idf = 1.0

        self.doc_ids = np.zeros((0,), dtype=np.int64)
        self.doc_embeddings = np.zeros((0, vector_size), dtype=np.float32)
        self.doc_id_to_row = {}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _train_word2vec(self, sentences=None, corpus_file=None, workers=1):
        try:
            from gensim.models import Word2Vec
        except ImportError as error:
            raise SemanticUnavailableError(GENSIM_MISSING_MESSAGE) from error

        model = Word2Vec(
            sentences=sentences,
            corpus_file=corpus_file,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            sg=self.sg,
            negative=self.negative,
            sample=self.sample,
            epochs=self.epochs,
            alpha=self.learning_rate,
            seed=self.seed,
            workers=workers,
        )
        return model.wv

    def _set_vocabulary(self, keyed_vectors, doc_freq, num_docs):
        """
        Stores the trained vectors, their IDF weights and the n-gram table.

        doc_freq: function word -> number of documents containing it
        """
        words = list(keyed_vectors.index_to_key)
        self.word_to_idx = {word: idx for idx, word in enumerate(words)}
        self.word_vectors = _normalize_rows(keyed_vectors.vectors)

        self.idf_weights = np.array(
            [_idf(doc_freq(word), num_docs) for word in words],
            dtype=np.float32,
        )
        self.default_oov_idf = (
            float(np.max(self.idf_weights)) if len(words) else 1.0
        )

        # Character n-gram table for out-of-vocabulary words
        dim = self.vector_size
        subword_accum = np.zeros((self.num_buckets, dim), dtype=np.float32)
        subword_counts = np.zeros(self.num_buckets, dtype=np.float32)

        bucket_ids, word_ids = [], []
        for word, idx in self.word_to_idx.items():
            for ng in _extract_ngrams(word, self.min_n, self.max_n):
                bucket_ids.append(_hash_ngram(ng, self.num_buckets))
                word_ids.append(idx)

        bucket_ids = np.asarray(bucket_ids, dtype=np.int64)
        word_ids = np.asarray(word_ids, dtype=np.int64)
        subword_counts += np.bincount(bucket_ids, minlength=self.num_buckets)
        step = 100_000
        for start in range(0, len(bucket_ids), step):
            np.add.at(subword_accum, bucket_ids[start:start + step],
                      self.word_vectors[word_ids[start:start + step]])

        nonzero = subword_counts > 0
        subword_accum[nonzero] /= subword_counts[nonzero, None]
        self.subword_vectors = _normalize_rows(subword_accum)

    def build(self, tokenized_documents):
        """
        Trains Word2Vec on a (small) list of tokenized documents and encodes
        them. Each item: {"doc_id", "title", "content", "context"} token lists.
        """
        docs = list(tokenized_documents)
        if not docs:
            return

        doc_freqs = Counter()
        sentences = []
        for doc in docs:
            tokens = []
            for field in ("title", "content", "context"):
                tokens.extend(doc.get(field, []))
            if tokens:
                sentences.append(tokens)
            doc_freqs.update(set(tokens))

        if not sentences:
            return

        # One worker keeps small builds reproducible
        keyed_vectors = self._train_word2vec(sentences=sentences, workers=1)
        self._set_vocabulary(keyed_vectors, lambda w: doc_freqs[w], len(docs))

        vectors = [
            self.encode_document(
                doc.get("title", []), doc.get("content", []), doc.get("context", [])
            )
            for doc in docs
        ]
        self._set_documents(
            np.array([doc["doc_id"] for doc in docs], dtype=np.int64),
            np.vstack(vectors).astype(np.float32),
        )

    def build_from_files(self, corpus_file, lexicon, term_doc_freqs, num_docs,
                         forward_reader, chunk_docs=4096):
        """
        Builds the index for a large collection without loading it in memory.

        corpus_file:     text file, one document per line, tokens separated
                         by spaces (streamed by gensim on all CPU cores)
        lexicon:         Lexicon of the collection
        term_doc_freqs:  array, term_id -> document frequency
        forward_reader:  ForwardIndexReader (doc -> term IDs and field tf)
        """
        workers = self.workers or max(1, (os.cpu_count() or 2) - 1)
        keyed_vectors = self._train_word2vec(corpus_file=corpus_file, workers=workers)

        def doc_freq(word):
            term_id = lexicon.get_term_id(word)
            if term_id is None or term_id >= len(term_doc_freqs):
                return 0
            return int(term_doc_freqs[term_id])

        self._set_vocabulary(keyed_vectors, doc_freq, num_docs)
        del keyed_vectors

        # Weighted vector of every lexicon term (in-vocabulary or n-gram)
        num_terms = lexicon.next_id
        term_matrix = np.zeros((num_terms, self.vector_size), dtype=np.float32)
        for term_id in range(num_terms):
            word = lexicon.get_term(term_id)
            if word is None:
                continue
            idx = self.word_to_idx.get(word)
            if idx is not None:
                term_matrix[term_id] = self.idf_weights[idx] * self.word_vectors[idx]
            else:
                vec = self.get_word_vector(word)
                if vec is not None:
                    term_matrix[term_id] = self.default_oov_idf * vec

        weights = np.array(
            [self.field_weights.get(f, 0.0) for f in ("title", "content", "context")],
            dtype=np.float32,
        )

        doc_ids = forward_reader.doc_ids.astype(np.int64)
        embeddings = np.zeros((len(doc_ids), self.vector_size), dtype=np.float32)

        for start in range(0, len(doc_ids), chunk_docs):
            stop = min(start + chunk_docs, len(doc_ids))
            for row in range(start, stop):
                term_ids, tf = forward_reader.read_row(row)
                if len(term_ids):
                    w = tf.astype(np.float32) @ weights
                    embeddings[row] = w @ term_matrix[term_ids]

        self._set_documents(doc_ids, _normalize_rows(embeddings))

    def _set_documents(self, doc_ids, embeddings):
        self.doc_id_to_row = {int(d): row for row, d in enumerate(doc_ids)}
        self.doc_ids = doc_ids
        self.doc_embeddings = embeddings

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def get_word_vector(self, word):
        """
        Unit vector for a word, falling back to character n-grams if the
        word is out-of-vocabulary. Returns None if no n-gram matches.
        """
        idx = self.word_to_idx.get(word)
        if idx is not None:
            return self.word_vectors[idx]

        ngrams = _extract_ngrams(word, self.min_n, self.max_n)
        if not ngrams:
            return None

        buckets = [_hash_ngram(ng, self.num_buckets) for ng in ngrams]
        summed = np.sum(self.subword_vectors[buckets], axis=0)
        norm = float(np.linalg.norm(summed))
        if norm <= 1e-12:
            return None
        return (summed / norm).astype(np.float32)

    def _token_vector(self, token):
        idx = self.word_to_idx.get(token)
        if idx is not None:
            return float(self.idf_weights[idx]) * self.word_vectors[idx]
        sub_vec = self.get_word_vector(token)
        if sub_vec is not None:
            return self.default_oov_idf * sub_vec
        return None

    def encode_document(self, title_tokens, content_tokens, context_tokens):
        """Encodes a document's fields into a single unit vector."""
        vec = np.zeros(self.vector_size, dtype=np.float32)
        fields = (
            ("title", title_tokens),
            ("content", content_tokens),
            ("context", context_tokens),
        )

        for field_name, tokens in fields:
            f_weight = self.field_weights.get(field_name, 0.0)
            if f_weight <= 0.0 or not tokens:
                continue
            for token, count in Counter(tokens).items():
                token_vec = self._token_vector(token)
                if token_vec is not None:
                    vec += (f_weight * count) * token_vec

        return _normalize_vec(vec)

    def encode_query(self, query):
        """Tokenizes and encodes a query string into a unit vector."""
        vec = np.zeros(self.vector_size, dtype=np.float32)
        for token in tokenize_text(query):
            token_vec = self._token_vector(token)
            if token_vec is not None:
                vec += token_vec
        return _normalize_vec(vec)

    def similarity(self, word1, word2):
        """Cosine similarity between two words."""
        v1 = self.get_word_vector(word1.lower() if isinstance(word1, str) else "")
        v2 = self.get_word_vector(word2.lower() if isinstance(word2, str) else "")
        if v1 is None or v2 is None:
            return 0.0
        return float(np.dot(v1, v2))

    def most_similar(self, word, topn=5):
        """The vocabulary words closest in meaning to `word`."""
        vec = self.get_word_vector(word.lower())
        if vec is None or not len(self.word_vectors):
            return []
        sims = self.word_vectors @ vec
        order = np.argsort(-sims)
        words = list(self.word_to_idx)
        result = []
        for idx in order[:topn + 1]:
            if words[idx] != word.lower():
                result.append((words[idx], float(sims[idx])))
        return result[:topn]

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def _snapshot(self):
        # Read ids before embeddings: add_document() replaces ids first, so
        # the embeddings seen here always have at least as many rows.
        doc_ids = self.doc_ids
        embeddings = self.doc_embeddings
        n = min(len(doc_ids), len(embeddings))
        return doc_ids[:n], embeddings[:n]

    def score_documents(self, query, doc_ids=None):
        """
        Cosine similarity for `query` against all documents (or the subset
        `doc_ids`), returned as {doc_id: score}.
        """
        q_vec = self.encode_query(query)
        all_ids, embeddings = self._snapshot()
        if float(np.linalg.norm(q_vec)) <= 1e-12 or len(all_ids) == 0:
            return {}

        if doc_ids is None:
            scores = embeddings @ q_vec
            return {int(d): float(s) for d, s in zip(all_ids, scores)}

        id_to_row = self.doc_id_to_row
        rows = [id_to_row[d] for d in doc_ids if d in id_to_row and id_to_row[d] < len(all_ids)]
        if not rows:
            return {}

        sub_scores = embeddings[rows] @ q_vec
        return {int(all_ids[row]): float(s) for row, s in zip(rows, sub_scores)}

    def search(self, query, top_k=10, min_score=0.0):
        """
        The top_k documents most similar in meaning to `query`.

        Returns [(doc_id, score), ...] sorted by descending score, then doc_id.
        """
        q_vec = self.encode_query(query)
        all_ids, embeddings = self._snapshot()
        if float(np.linalg.norm(q_vec)) <= 1e-12 or len(all_ids) == 0:
            return []

        scores = embeddings @ q_vec
        n_docs = len(scores)

        if top_k is not None and 0 < top_k < n_docs:
            top_idx = np.argpartition(-scores, top_k)[:top_k]
        else:
            top_idx = np.arange(n_docs)

        candidates = [
            (int(all_ids[i]), float(scores[i]))
            for i in top_idx
            if scores[i] > min_score
        ]
        candidates.sort(key=lambda item: (-item[1], item[0]))
        if top_k is not None:
            candidates = candidates[:top_k]
        return candidates

    def add_document(self, doc_id, title_tokens, content_tokens, context_tokens):
        """
        Encodes and appends a new document. Builds new arrays instead of
        changing the old ones, so concurrent searches are not disturbed.
        """
        vec = self.encode_document(title_tokens, content_tokens, context_tokens)
        doc_id = int(doc_id)

        if doc_id in self.doc_id_to_row:
            embeddings = self.doc_embeddings.copy()
            embeddings[self.doc_id_to_row[doc_id]] = vec
            self.doc_embeddings = embeddings
            return

        row = len(self.doc_ids)
        id_to_row = dict(self.doc_id_to_row)
        id_to_row[doc_id] = row
        new_ids = np.append(self.doc_ids, np.int64(doc_id))
        new_embeddings = np.vstack([self.doc_embeddings.reshape(-1, self.vector_size),
                                    vec[None, :]])

        self.doc_id_to_row = id_to_row
        self.doc_ids = new_ids
        self.doc_embeddings = new_embeddings

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def save(self, filepath):
        """Saves the semantic index to an .npz file."""
        vocab_list = [None] * len(self.word_to_idx)
        for word, idx in self.word_to_idx.items():
            vocab_list[idx] = word

        config = {
            "vector_size": self.vector_size,
            "window": self.window,
            "min_count": self.min_count,
            "negative": self.negative,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "min_n": self.min_n,
            "max_n": self.max_n,
            "num_buckets": self.num_buckets,
            "field_weights": self.field_weights,
            "seed": self.seed,
            "sg": self.sg,
            "sample": self.sample,
            "default_oov_idf": self.default_oov_idf,
        }

        np.savez(
            filepath,
            word_vectors=self.word_vectors,
            subword_vectors=self.subword_vectors,
            idf_weights=self.idf_weights,
            doc_ids=self.doc_ids,
            doc_embeddings=self.doc_embeddings,
            vocab_json=np.frombuffer(
                json.dumps(vocab_list, ensure_ascii=False).encode("utf-8"),
                dtype=np.uint8,
            ),
            config_json=np.frombuffer(
                json.dumps(config).encode("utf-8"),
                dtype=np.uint8,
            ),
        )

    @classmethod
    def load(cls, filepath):
        """Loads a SemanticIndex saved by save()."""
        with np.load(filepath, allow_pickle=False) as data:
            config = json.loads(bytes(data["config_json"]).decode("utf-8"))
            vocab_list = json.loads(bytes(data["vocab_json"]).decode("utf-8"))

            instance = cls(
                vector_size=config["vector_size"],
                window=config["window"],
                min_count=config["min_count"],
                negative=config["negative"],
                epochs=config["epochs"],
                learning_rate=config["learning_rate"],
                min_n=config["min_n"],
                max_n=config["max_n"],
                num_buckets=config["num_buckets"],
                field_weights=config["field_weights"],
                seed=config["seed"],
                sg=config.get("sg", 1),
                sample=config.get("sample", 1e-4),
            )
            instance.default_oov_idf = config["default_oov_idf"]
            instance.word_to_idx = {w: i for i, w in enumerate(vocab_list)}
            instance.word_vectors = data["word_vectors"]
            instance.subword_vectors = data["subword_vectors"]
            instance.idf_weights = data["idf_weights"]
            instance._set_documents(data["doc_ids"], data["doc_embeddings"])
            return instance
