"""
Ranking: frequency (BM25F), word position, and document metadata.

score(doc) = sum over query terms t of   idf(t) * tfn * (k1 + 1) / (tfn + k1)
           + proximity bonus     (query words close together in one field)
           + early-position bonus (query words near the start of a field)
           + metadata bonus      (documents with a substantive answer)

    tfn    = sum over fields f of  weight[f] * tf_f / (1 - b + b * len_f / avg_len_f)
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))          (BM25, always > 0)

* Frequency: BM25 saturates, so the 20th "zakat" adds far less than the 2nd,
  and long documents are normalised by their field length.
* Fields (metadata): title matches count more than answer (content), which
  count more than the supporting context.
* Position: proximity and early-position bonuses need word positions, so they
  are computed for the best RERANK_DEPTH candidates only (two-stage ranking);
  BM25 and the metadata bonus are computed for every candidate with NumPy.
* Metadata: metadata.answer_length gives a small bonus to documents whose
  answer is substantive rather than a one-liner.

Ties are broken by lower doc_id so results are deterministic.
"""

import math

import numpy as np

from src.postings import FIELDS, TermPostings

DEFAULT_FIELD_WEIGHTS = {
    "title": 3.0,
    "content": 1.0,
    "context": 0.5,
}

DEFAULT_K1 = 1.2
DEFAULT_B = 0.75

DEFAULT_PROXIMITY_WEIGHT = 0.25
DEFAULT_PROXIMITY_WINDOW = 5

DEFAULT_EARLY_WEIGHT = 0.1
EARLY_POSITION_SCALE = 10.0

DEFAULT_METADATA_WEIGHT = 0.25
ANSWER_LENGTH_SATURATION = 100      # words; answers this long get the full bonus

RERANK_DEPTH = 200                  # candidates that get position bonuses


def _min_position_distance(pos_a, pos_b):
    """Two-pointer minimum |a - b| between two sorted position lists."""
    i = 0
    j = 0
    len_a = len(pos_a)
    len_b = len(pos_b)
    best = math.inf

    while i < len_a and j < len_b:
        a = pos_a[i]
        b = pos_b[j]
        diff = a - b if a >= b else b - a
        if diff < best:
            best = diff
            if best == 1:
                return 1
        if a < b:
            i += 1
        else:
            j += 1

    return best


class DocStats:
    """
    Per-document statistics used by ranking, indexed by doc_id:
    field lengths (title, content, context) and metadata.answer_length.

    Immutable: with_document() returns a new object, so searches running
    while a document is added keep a consistent view.
    """

    def __init__(self, lengths, answer_lengths):
        self.lengths = np.asarray(lengths, dtype=np.float32).reshape(-1, 3)
        self.answer_lengths = np.asarray(answer_lengths, dtype=np.float32)

        present = self.lengths.sum(axis=1) > 0
        if present.any():
            avg = self.lengths[present].mean(axis=0)
        else:
            avg = np.ones(3, dtype=np.float32)
        self.avg_lengths = np.maximum(avg, 1.0).astype(np.float32)

    def __len__(self):
        return len(self.lengths)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        return cls(data[:, :3], data[:, 3])

    def save(self, path):
        data = np.concatenate(
            [self.lengths, self.answer_lengths[:, None]], axis=1
        ).astype(np.int32)
        np.save(path, data)

    def with_document(self, doc_id, field_lengths, answer_length):
        size = max(len(self), doc_id + 1)
        lengths = np.zeros((size, 3), dtype=np.float32)
        answers = np.zeros(size, dtype=np.float32)
        lengths[:len(self)] = self.lengths
        answers[:len(self)] = self.answer_lengths
        lengths[doc_id] = field_lengths
        answers[doc_id] = answer_length
        return DocStats(lengths, answers)


class Ranker:

    def __init__(
        self,
        total_docs,
        field_weights=None,
        proximity_weight=DEFAULT_PROXIMITY_WEIGHT,
        proximity_window=DEFAULT_PROXIMITY_WINDOW,
        doc_stats=None,
        k1=DEFAULT_K1,
        b=DEFAULT_B,
        early_weight=DEFAULT_EARLY_WEIGHT,
        metadata_weight=DEFAULT_METADATA_WEIGHT,
        rerank_depth=RERANK_DEPTH,
    ):
        if total_docs <= 0:
            raise ValueError("total_docs must be positive")

        self.total_docs = total_docs
        self.field_weights = dict(field_weights or DEFAULT_FIELD_WEIGHTS)
        self.proximity_weight = proximity_weight
        self.proximity_window = proximity_window
        self.doc_stats = doc_stats
        self.k1 = k1
        self.b = b
        self.early_weight = early_weight
        self.metadata_weight = metadata_weight
        self.rerank_depth = rerank_depth

        self._weights = np.array(
            [self.field_weights.get(name, 0.0) for name in FIELDS],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Formula pieces
    # ------------------------------------------------------------------

    def idf(self, doc_freq):
        """
        BM25 inverse document frequency (always positive).
        """

        n = max(self.total_docs, doc_freq)
        return math.log(1 + (n - doc_freq + 0.5) / (doc_freq + 0.5))

    def _length_norms(self, doc_ids):
        """(len(doc_ids), 3) BM25 length normalisation; 1 without stats."""
        stats = self.doc_stats
        norms = np.ones((len(doc_ids), 3), dtype=np.float32)
        if stats is None or self.b == 0.0:
            return norms
        idx = doc_ids.astype(np.int64)
        known = np.nonzero(idx < len(stats))[0]
        lengths = stats.lengths[idx[known]]
        # Documents without recorded lengths are left unnormalised
        has_lengths = lengths.sum(axis=1) > 0
        known = known[has_lengths]
        norms[known] = (1.0 - self.b) + self.b * lengths[has_lengths] / stats.avg_lengths
        return np.maximum(norms, 1e-3)

    def term_scores(self, postings, idf):
        """BM25F score of one term for every document in its postings."""
        tfn = (postings.tf.astype(np.float32) * self._weights
               / self._length_norms(postings.doc_ids)).sum(axis=1)
        return idf * tfn * (self.k1 + 1.0) / (tfn + self.k1)

    def _metadata_bonus(self, doc_ids):
        stats = self.doc_stats
        if stats is None or self.metadata_weight <= 0.0:
            return np.zeros(len(doc_ids), dtype=np.float64)
        idx = doc_ids.astype(np.int64)
        answers = np.zeros(len(doc_ids), dtype=np.float64)
        known = idx < len(stats)
        answers[known] = stats.answer_lengths[idx[known]]
        ratio = np.log1p(answers) / math.log1p(ANSWER_LENGTH_SATURATION)
        return self.metadata_weight * np.minimum(ratio, 1.0)

    def _proximity_bonus(self, term_matches, idf_map):
        """
        Rewards documents where distinct query terms appear close together
        in the same field.
        """
        if self.proximity_weight <= 0.0 or len(term_matches) < 2:
            return 0.0

        bonus = 0.0
        term_ids = list(term_matches.keys())
        num_terms = len(term_ids)

        for field_name, f_weight in self.field_weights.items():
            if f_weight <= 0.0:
                continue

            field_terms = [
                (tid, term_matches[tid][field_name])
                for tid in term_ids
                if len(term_matches[tid].get(field_name, ())) > 0
            ]
            if len(field_terms) < 2:
                continue

            for idx_a in range(len(field_terms)):
                tid_a, pos_a = field_terms[idx_a]
                idf_a = idf_map[tid_a]
                for idx_b in range(idx_a + 1, len(field_terms)):
                    tid_b, pos_b = field_terms[idx_b]
                    dist = _min_position_distance(pos_a, pos_b)
                    if 0 < dist <= self.proximity_window:
                        avg_idf = 0.5 * (idf_a + idf_map[tid_b])
                        bonus += (self.proximity_weight * f_weight * avg_idf) / dist

        # Normalize when many query terms are present so bonus stays bounded
        if num_terms > 2:
            bonus /= (num_terms - 1)

        return bonus

    def _early_bonus(self, term_matches, idf_map):
        """
        Rewards query terms that appear near the start of a field (the
        opening words of a question or answer say what it is about).
        """
        if self.early_weight <= 0.0:
            return 0.0

        bonus = 0.0
        for term_id, fields in term_matches.items():
            best = 0.0
            for field_name, positions in fields.items():
                if len(positions) == 0:
                    continue
                weight = self.field_weights.get(field_name, 0.0)
                value = weight / (1.0 + positions[0] / EARLY_POSITION_SCALE)
                if value > best:
                    best = value
            bonus += self.early_weight * idf_map[term_id] * best

        return bonus

    def position_bonus(self, term_matches, idf_map):
        """Proximity + early-position bonus for one document."""
        return (self._proximity_bonus(term_matches, idf_map)
                + self._early_bonus(term_matches, idf_map))

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score_document(self, term_matches, doc_freqs, _idfs=None):
        """
        Score of one document.

        term_matches: term_id -> field_name -> positions   (one document)
        doc_freqs:    term_id -> document frequency
        """

        if _idfs is None:
            _idfs = {
                tid: self.idf(doc_freqs.get(tid, 0))
                for tid in term_matches
            }

        score = 0.0
        for term_id, fields in term_matches.items():
            postings = TermPostings.from_dict({0: fields})
            score += float(self.term_scores(postings, _idfs[term_id])[0])

        return score + self.position_bonus(term_matches, _idfs)

    def rank_postings(self, postings_by_term, mode="all", top_k=None,
                      doc_freqs=None):
        """
        Ranks documents straight from TermPostings arrays.

        postings_by_term: term_id -> TermPostings (or None)
        mode:             "all" (every term) or "any" (at least one)
        doc_freqs:        optional term_id -> df override for IDF

        Returns (ranked [(doc_id, score), ...] best first, total_matches).
        """

        present = {tid: p for tid, p in postings_by_term.items() if p is not None and p.df}
        if not present or (mode == "all" and len(present) < len(postings_by_term)):
            return [], 0

        size = 1 + max(int(p.doc_ids[-1]) for p in present.values())
        scores = np.zeros(size, dtype=np.float64)
        counts = np.zeros(size, dtype=np.int32)

        idfs = {}
        for tid, postings in present.items():
            df = doc_freqs.get(tid, postings.df) if doc_freqs else postings.df
            idfs[tid] = self.idf(df)
            idx = postings.doc_ids.astype(np.int64)
            scores[idx] += self.term_scores(postings, idfs[tid])
            counts[idx] += 1

        needed = len(present) if mode == "all" else 1
        candidates = np.nonzero(counts >= needed)[0]
        total = len(candidates)
        if not total:
            return [], 0

        cand_scores = scores[candidates] + self._metadata_bonus(candidates)

        # Stage 2: word-position bonuses for the best candidates
        depth = self.rerank_depth
        if top_k is not None:
            depth = max(depth, top_k)
        if total > depth:
            best = np.argpartition(-cand_scores, depth - 1)[:depth]
        else:
            best = np.arange(total)

        if self.proximity_weight > 0.0 or self.early_weight > 0.0:
            best_docs = candidates[best]
            per_doc = [dict() for _ in range(len(best))]
            for tid, postings in present.items():
                rows = np.searchsorted(postings.doc_ids, best_docs)
                rows = np.minimum(rows, postings.df - 1)
                found = np.nonzero(postings.doc_ids[rows] == best_docs)[0]
                for i, row in zip(found.tolist(), rows[found].tolist()):
                    per_doc[i][tid] = {
                        name: postings.field_positions(row, f_idx).tolist()
                        for f_idx, name in enumerate(FIELDS)
                    }
            for i, term_matches in enumerate(per_doc):
                cand_scores[best[i]] += self.position_bonus(term_matches, idfs)

        # Final order: score descending, then doc_id ascending
        if top_k is not None and 0 <= top_k < total:
            pool = best if total > depth else np.arange(total)
            order = pool[np.lexsort((candidates[pool], -cand_scores[pool]))][:top_k]
        else:
            order = np.lexsort((candidates, -cand_scores))

        return (
            [(int(candidates[i]), float(cand_scores[i])) for i in order],
            total,
        )

    def rank(self, search_result, top_k=None):
        """
        Ranks a SearchResult (dict form). Returns [(doc_id, score), ...].
        """
        matches = search_result.matches
        if not matches:
            return []

        by_term = {}
        for doc_id, term_matches in matches.items():
            for term_id, fields in term_matches.items():
                by_term.setdefault(term_id, {})[doc_id] = fields

        postings = {tid: TermPostings.from_dict(p) for tid, p in by_term.items()}
        ranked, _ = self.rank_postings(
            postings, mode="any", top_k=top_k, doc_freqs=search_result.doc_freqs
        )
        return ranked


def combine_hybrid_scores(lexical_results, semantic_scores, alpha=0.5, top_k=None):
    """
    Combines lexical results [(doc_id, score), ...] and semantic cosine
    similarity scores {doc_id: score} into a single ranked list.

    Lexical scores are max-normalized to [0, 1]; semantic scores are clamped
    at 0.0. Returns [(doc_id, combined_score), ...] sorted best first.
    """
    lex_map = dict(lexical_results)
    max_lex = max(lex_map.values(), default=0.0)

    all_doc_ids = set(lex_map.keys()) | set(semantic_scores.keys())
    if not all_doc_ids:
        return []

    combined = []
    for doc_id in all_doc_ids:
        lex_norm = (lex_map[doc_id] / max_lex) if (max_lex > 0.0 and doc_id in lex_map) else 0.0
        sem_norm = max(0.0, float(semantic_scores.get(doc_id, 0.0)))
        score = alpha * lex_norm + (1.0 - alpha) * sem_norm
        if score > 0.0:
            combined.append((doc_id, score))

    combined.sort(key=lambda item: (-item[1], item[0]))
    if top_k is not None:
        combined = combined[:top_k]
    return combined
