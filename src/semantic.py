"""
Semantic search using Word2Vec-equivalent SPPMI-SVD & FastText subword
embeddings (pure NumPy, no transformers/LLMs).

Uses Shifted Positive Pointwise Mutual Information (SPPMI) matrix
factorization via Randomized SVD — mathematically equivalent to Word2Vec
Skip-gram with Negative Sampling (Levy & Goldberg, 2014) — combined with
FastText-style character n-gram subword vectors for out-of-vocabulary and
morphological generalization.
"""

import json
import math
import zlib
from collections import Counter

import numpy as np

from src.ranking import DEFAULT_FIELD_WEIGHTS
from src.tokenizer import tokenize_text


DEFAULT_SUBWORD_BUCKETS = 16384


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
    """L2-normalizes each row of a 2D float32 array in place / safely."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (matrix / norms).astype(np.float32)


def _normalize_vec(vec):
    """L2-normalizes a 1D float32 vector."""
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        return (vec / norm).astype(np.float32)
    return vec.astype(np.float32)


class SemanticIndex:
    """
    Word2Vec / FastText semantic index for fast cosine-similarity retrieval.
    """

    def __init__(
        self,
        vector_size=100,
        window=5,
        min_count=1,
        negative=5,
        epochs=15,
        learning_rate=0.05,
        min_n=3,
        max_n=5,
        num_buckets=DEFAULT_SUBWORD_BUCKETS,
        field_weights=None,
        seed=42,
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

        self.word_to_idx = {}
        self.word_vectors = np.zeros((0, vector_size), dtype=np.float32)
        self.subword_vectors = np.zeros((num_buckets, vector_size), dtype=np.float32)
        self.idf_weights = np.zeros((0,), dtype=np.float32)
        self.default_oov_idf = 1.0

        self.doc_ids = np.zeros((0,), dtype=np.int64)
        self.doc_embeddings = np.zeros((0, vector_size), dtype=np.float32)
        self.doc_id_to_row = {}

    def build(self, tokenized_documents):
        """
        Trains Word2Vec (SGNS) + subword embeddings and encodes all documents.

        tokenized_documents: iterable of dicts with keys:
            "doc_id", "title", "content", "context" (token lists)
        """
        docs = list(tokenized_documents)
        if not docs:
            return

        # 1. Count term frequencies and document frequencies
        term_counts = Counter()
        doc_freqs = Counter()
        corpus_sequences = []

        for doc in docs:
            seq = []
            seen_in_doc = set()
            for field in ("title", "content", "context"):
                tokens = doc.get(field, [])
                seq.extend(tokens)
                term_counts.update(tokens)
                seen_in_doc.update(tokens)
            doc_freqs.update(seen_in_doc)
            if seq:
                corpus_sequences.append(seq)

        # Build vocabulary
        vocab_words = [
            word for word, count in term_counts.items()
            if count >= self.min_count
        ]
        if not vocab_words:
            return

        self.word_to_idx = {word: idx for idx, word in enumerate(vocab_words)}
        vocab_size = len(vocab_words)
        num_docs = len(docs)

        # IDF weights aligned with vocab indices
        self.idf_weights = np.array(
            [
                math.log((num_docs + 1) / (doc_freqs[w] + 1)) + 1.0
                for w in vocab_words
            ],
            dtype=np.float32,
        )
        self.default_oov_idf = float(np.max(self.idf_weights))

        # 2. Build co-occurrence SPPMI matrix & factorize via Randomized SVD
        # (Equivalent to Word2Vec Skip-gram with Negative Sampling, Levy & Goldberg 2014)
        rng = np.random.default_rng(self.seed)
        dim = self.vector_size

        counts_arr = np.array(
            [term_counts[w] for w in vocab_words], dtype=np.float64
        )
        total_tokens = float(counts_arr.sum())

        # Subsampling probabilities for very frequent words on larger corpora
        if vocab_size > 200 and total_tokens > 1000:
            freqs = counts_arr / total_tokens
            threshold = 1e-3
            keep_probs = np.minimum(
                1.0, (np.sqrt(freqs / threshold) + 1.0) * (threshold / freqs)
            )
        else:
            keep_probs = np.ones(vocab_size, dtype=np.float64)

        # Vectorized sliding-window co-occurrence pair extraction
        win = self.window
        pair_chunks = []
        v_stride = np.int64(vocab_size)

        for seq in corpus_sequences:
            raw_ids = [
                self.word_to_idx[t]
                for t in seq
                if t in self.word_to_idx
            ]
            if len(raw_ids) < 2:
                continue
            ids = np.array(raw_ids, dtype=np.int64)
            if vocab_size > 200 and total_tokens > 1000:
                keep_mask = rng.random(len(ids)) <= keep_probs[ids]
                ids = ids[keep_mask]
            n_ids = len(ids)
            if n_ids < 2:
                continue
            for offset in range(1, min(win + 1, n_ids)):
                left = ids[:-offset]
                right = ids[offset:]
                pair_chunks.append(left * v_stride + right)
                pair_chunks.append(right * v_stride + left)

        if pair_chunks:
            all_codes = np.concatenate(pair_chunks)
            unique_codes, pair_counts = np.unique(all_codes, return_counts=True)
            u_c = (unique_codes // v_stride).astype(np.int64)
            u_ctx = (unique_codes % v_stride).astype(np.int64)

            total_pairs = float(pair_counts.sum())
            row_counts = np.bincount(u_c, weights=pair_counts, minlength=vocab_size)
            col_counts = np.bincount(u_ctx, weights=pair_counts, minlength=vocab_size)

            denom = row_counts[u_c] * col_counts[u_ctx]
            pmi = np.log((pair_counts * total_pairs) / np.maximum(denom, 1e-12) + 1e-12)
            shift = math.log(max(1, self.negative))
            sppmi = np.maximum(0.0, pmi - shift).astype(np.float32)

            pos_mask = sppmi > 0.0
            u_c = u_c[pos_mask]
            u_ctx = u_ctx[pos_mask]
            sppmi = sppmi[pos_mask]

            if len(sppmi) > 0:
                eff_dim = min(dim, vocab_size)
                oversample = min(vocab_size, eff_dim + 20)
                omega = rng.standard_normal((vocab_size, oversample)).astype(np.float32)

                def spmv(mat):
                    out = np.zeros((vocab_size, mat.shape[1]), dtype=np.float32)
                    np.add.at(out, u_c, sppmi[:, None] * mat[u_ctx])
                    return out

                y = spmv(omega)
                q, _ = np.linalg.qr(y, mode="reduced")
                # 1 power iteration for sharper spectral separation
                y = spmv(spmv(q))
                q, _ = np.linalg.qr(y, mode="reduced")

                b_mat = q.T @ spmv(q)
                u_b, s_vals, _ = np.linalg.svd(b_mat, full_matrices=False)
                w_eff = (q @ u_b[:, :eff_dim]) * np.sqrt(
                    np.maximum(s_vals[:eff_dim], 0.0)
                )[None, :]

                if eff_dim < dim:
                    w_in = np.zeros((vocab_size, dim), dtype=np.float32)
                    w_in[:, :eff_dim] = w_eff
                else:
                    w_in = w_eff.astype(np.float32)
            else:
                w_in = rng.uniform(
                    -0.5 / dim, 0.5 / dim, size=(vocab_size, dim)
                ).astype(np.float32)
        else:
            w_in = rng.uniform(
                -0.5 / dim, 0.5 / dim, size=(vocab_size, dim)
            ).astype(np.float32)

        self.word_vectors = _normalize_rows(w_in)

        # 3. Build subword character n-gram table (FastText-style OOV support)
        subword_accum = np.zeros((self.num_buckets, dim), dtype=np.float32)
        subword_counts = np.zeros((self.num_buckets, 1), dtype=np.float32)

        for word, idx in self.word_to_idx.items():
            vec = self.word_vectors[idx]
            for ng in _extract_ngrams(word, self.min_n, self.max_n):
                bucket = _hash_ngram(ng, self.num_buckets)
                subword_accum[bucket] += vec
                subword_counts[bucket] += 1.0

        nonzero = subword_counts[:, 0] > 0
        subword_accum[nonzero] /= subword_counts[nonzero]
        self.subword_vectors = _normalize_rows(subword_accum)

        # 4. Encode all documents
        doc_ids_list = []
        doc_vecs_list = []

        for doc in docs:
            doc_id = doc["doc_id"]
            vec = self.encode_document(
                doc.get("title", []),
                doc.get("content", []),
                doc.get("context", []),
            )
            doc_ids_list.append(doc_id)
            doc_vecs_list.append(vec)

        self.doc_ids = np.array(doc_ids_list, dtype=np.int64)
        self.doc_embeddings = np.vstack(doc_vecs_list).astype(np.float32)
        self.doc_id_to_row = {
            int(doc_id): row for row, doc_id in enumerate(self.doc_ids)
        }

    def get_word_vector(self, word):
        """
        Returns the unit vector for a word, falling back to character n-grams
        if the word is out-of-vocabulary. Returns None if no n-grams match.
        """
        idx = self.word_to_idx.get(word)
        if idx is not None:
            return self.word_vectors[idx]

        ngrams = _extract_ngrams(word, self.min_n, self.max_n)
        if not ngrams:
            return None

        buckets = [_hash_ngram(ng, self.num_buckets) for ng in ngrams]
        vecs = self.subword_vectors[buckets]
        summed = np.sum(vecs, axis=0)
        norm = float(np.linalg.norm(summed))
        if norm <= 1e-12:
            return None
        return (summed / norm).astype(np.float32)

    def encode_document(self, title_tokens, content_tokens, context_tokens):
        """Encodes a document's fields into a single L2-normalized vector."""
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

            for token in tokens:
                idx = self.word_to_idx.get(token)
                if idx is not None:
                    vec += (f_weight * float(self.idf_weights[idx])) * self.word_vectors[idx]
                else:
                    sub_vec = self.get_word_vector(token)
                    if sub_vec is not None:
                        vec += (f_weight * self.default_oov_idf) * sub_vec

        return _normalize_vec(vec)

    def encode_query(self, query):
        """Tokenizes and encodes a query string into a unit vector."""
        tokens = tokenize_text(query)
        if not tokens:
            return np.zeros(self.vector_size, dtype=np.float32)

        vec = np.zeros(self.vector_size, dtype=np.float32)
        for token in tokens:
            idx = self.word_to_idx.get(token)
            if idx is not None:
                vec += float(self.idf_weights[idx]) * self.word_vectors[idx]
            else:
                sub_vec = self.get_word_vector(token)
                if sub_vec is not None:
                    vec += self.default_oov_idf * sub_vec

        return _normalize_vec(vec)

    def similarity(self, word1, word2):
        """Cosine similarity between two words."""
        v1 = self.get_word_vector(word1.lower() if isinstance(word1, str) else "")
        v2 = self.get_word_vector(word2.lower() if isinstance(word2, str) else "")
        if v1 is None or v2 is None:
            return 0.0
        return float(np.dot(v1, v2))

    def score_documents(self, query, doc_ids=None):
        """
        Computes semantic cosine similarity for `query` against all documents
        (or a subset `doc_ids`), returning {doc_id: score}.
        """
        q_vec = self.encode_query(query)
        if float(np.linalg.norm(q_vec)) <= 1e-12 or len(self.doc_ids) == 0:
            return {}

        if doc_ids is None:
            scores = self.doc_embeddings @ q_vec
            return {
                int(did): float(s)
                for did, s in zip(self.doc_ids, scores)
            }

        rows = [
            self.doc_id_to_row[did]
            for did in doc_ids
            if did in self.doc_id_to_row
        ]
        if not rows:
            return {}

        sub_scores = self.doc_embeddings[rows] @ q_vec
        return {
            int(self.doc_ids[row]): float(s)
            for row, s in zip(rows, sub_scores)
        }

    def search(self, query, top_k=10, min_score=0.0):
        """
        Finds the top_k most semantically similar documents for `query`.

        Returns [(doc_id, score), ...] sorted by descending score, then doc_id.
        """
        q_vec = self.encode_query(query)
        if float(np.linalg.norm(q_vec)) <= 1e-12 or len(self.doc_ids) == 0:
            return []

        scores = self.doc_embeddings @ q_vec
        n_docs = len(scores)

        if top_k is not None and 0 < top_k < n_docs:
            # O(N) partition to find top_k candidates, then sort only those
            top_idx = np.argpartition(-scores, top_k)[:top_k]
            candidates = [
                (int(self.doc_ids[i]), float(scores[i]))
                for i in top_idx
                if scores[i] > min_score
            ]
        else:
            valid = np.where(scores > min_score)[0]
            candidates = [
                (int(self.doc_ids[i]), float(scores[i]))
                for i in valid
            ]

        candidates.sort(key=lambda item: (-item[1], item[0]))
        if top_k is not None:
            candidates = candidates[:top_k]
        return candidates

    def add_document(self, doc_id, title_tokens, content_tokens, context_tokens):
        """Incrementally encodes and appends a new document."""
        vec = self.encode_document(title_tokens, content_tokens, context_tokens)
        if doc_id in self.doc_id_to_row:
            row = self.doc_id_to_row[doc_id]
            self.doc_embeddings[row] = vec
            return

        row = len(self.doc_ids)
        self.doc_ids = np.append(self.doc_ids, np.int64(doc_id))
        if len(self.doc_embeddings) == 0:
            self.doc_embeddings = vec[None, :]
        else:
            self.doc_embeddings = np.vstack([self.doc_embeddings, vec[None, :]])
        self.doc_id_to_row[int(doc_id)] = row

    def save(self, filepath):
        """Saves the semantic index to a compressed/uncompressed .npz file."""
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
            )
            instance.default_oov_idf = config["default_oov_idf"]
            instance.word_to_idx = {w: i for i, w in enumerate(vocab_list)}
            instance.word_vectors = data["word_vectors"]
            instance.subword_vectors = data["subword_vectors"]
            instance.idf_weights = data["idf_weights"]
            instance.doc_ids = data["doc_ids"]
            instance.doc_embeddings = data["doc_embeddings"]
            instance.doc_id_to_row = {
                int(did): row for row, did in enumerate(instance.doc_ids)
            }
            return instance
