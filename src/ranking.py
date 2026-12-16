"""
TF-IDF ranking with field weights and term proximity boost.

score(doc) = sum over query terms t of:
                 idf(t) * sum over fields f of: weight[f] * (1 + ln(tf_f))
             + proximity_bonus (when multiple query terms appear close together
                                in the same field)

    tf_f  = occurrences of t in field f (length of the positions list)
    idf   = ln((N + 1) / (df + 1)) + 1     (smoothed, always positive)

Title matches count more than content, which count more than context.
Ties are broken by lower doc_id so results are deterministic.
"""

import heapq
import math

DEFAULT_FIELD_WEIGHTS = {
    "title": 3.0,
    "content": 1.0,
    "context": 0.5,
}

DEFAULT_PROXIMITY_WEIGHT = 0.25
DEFAULT_PROXIMITY_WINDOW = 5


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


class Ranker:

    def __init__(
        self,
        total_docs,
        field_weights=None,
        proximity_weight=DEFAULT_PROXIMITY_WEIGHT,
        proximity_window=DEFAULT_PROXIMITY_WINDOW,
    ):
        if total_docs <= 0:
            raise ValueError("total_docs must be positive")

        self.total_docs = total_docs
        self.field_weights = dict(field_weights or DEFAULT_FIELD_WEIGHTS)
        self.proximity_weight = proximity_weight
        self.proximity_window = proximity_window

    def idf(self, doc_freq):
        """
        Smoothed inverse document frequency.
        """

        return math.log((self.total_docs + 1) / (doc_freq + 1)) + 1

    def tf_weight(self, positions):
        """
        Sublinear, field-weight-free term frequency: 1 + ln(tf), or 0.
        """

        tf = len(positions)

        if tf == 0:
            return 0.0

        return 1 + math.log(tf)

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

            # Collect (term_id, positions) for terms present in this field
            field_terms = [
                (tid, term_matches[tid][field_name])
                for tid in term_ids
                if field_name in term_matches[tid] and term_matches[tid][field_name]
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

    def score_document(self, term_matches, doc_freqs, _idfs=None):
        """
        term_matches: term_id -> field_name -> positions   (one document)
        doc_freqs:    term_id -> document frequency
        """

        score = 0.0
        math_log = math.log
        field_weights = self.field_weights

        if _idfs is None:
            _idfs = {
                tid: self.idf(doc_freqs.get(tid, 0))
                for tid in term_matches
            }

        for term_id, fields in term_matches.items():
            idf = _idfs[term_id]
            field_score = 0.0

            for field_name, positions in fields.items():
                tf = len(positions)
                if tf > 0:
                    weight = field_weights.get(field_name, 0.0)
                    if weight > 0.0:
                        field_score += weight * (1.0 + math_log(tf))

            score += idf * field_score

        if len(term_matches) >= 2 and self.proximity_weight > 0.0:
            score += self._proximity_bonus(term_matches, _idfs)

        return score

    def rank(self, search_result, top_k=None):
        """
        Returns [(doc_id, score), ...] sorted best first.
        """
        matches = search_result.matches
        if not matches:
            return []

        doc_freqs = search_result.doc_freqs
        idfs = {
            tid: self.idf(df)
            for tid, df in doc_freqs.items()
        }

        scored = [
            (doc_id, self.score_document(term_matches, doc_freqs, _idfs=idfs))
            for doc_id, term_matches in matches.items()
        ]

        if top_k is not None and 0 <= top_k < len(scored):
            return heapq.nsmallest(top_k, scored, key=lambda item: (-item[1], item[0]))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored


def combine_hybrid_scores(lexical_results, semantic_scores, alpha=0.5, top_k=None):
    """
    Combines lexical TF-IDF results [(doc_id, score), ...] and semantic cosine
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

    if top_k is not None and 0 <= top_k < len(combined):
        return heapq.nsmallest(top_k, combined, key=lambda item: (-item[1], item[0]))

    combined.sort(key=lambda item: (-item[1], item[0]))
    return combined
