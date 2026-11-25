"""
TF-IDF ranking with field weights.

score(doc) = sum over query terms t of:
                 idf(t) * sum over fields f of: weight[f] * (1 + ln(tf_f))

    tf_f  = occurrences of t in field f (length of the positions list)
    idf   = ln((N + 1) / (df + 1)) + 1     (smoothed, always positive)

Title matches count more than content, which count more than context.
Ties are broken by lower doc_id so results are deterministic.
"""

import math

DEFAULT_FIELD_WEIGHTS = {
    "title": 3.0,
    "content": 1.0,
    "context": 0.5,
}


class Ranker:

    def __init__(self, total_docs, field_weights=None):
        if total_docs <= 0:
            raise ValueError("total_docs must be positive")

        self.total_docs = total_docs
        self.field_weights = dict(field_weights or DEFAULT_FIELD_WEIGHTS)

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

    def score_document(self, term_matches, doc_freqs):
        """
        term_matches: term_id -> field_name -> positions   (one document)
        doc_freqs:    term_id -> document frequency
        """

        score = 0.0

        for term_id, fields in term_matches.items():

            idf = self.idf(doc_freqs.get(term_id, 0))

            field_score = 0.0

            for field_name, positions in fields.items():
                weight = self.field_weights.get(field_name, 0.0)
                field_score += weight * self.tf_weight(positions)

            score += idf * field_score

        return score

    def rank(self, search_result, top_k=None):
        """
        Returns [(doc_id, score), ...] sorted best first.
        """

        scored = [
            (doc_id, self.score_document(term_matches, search_result.doc_freqs))
            for doc_id, term_matches in search_result.matches.items()
        ]

        scored.sort(key=lambda item: (-item[1], item[0]))

        if top_k is not None:
            scored = scored[:top_k]

        return scored
