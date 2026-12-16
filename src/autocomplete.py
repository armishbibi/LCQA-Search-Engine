
import json
import os
import re


class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end_of_word = False


class Autocomplete:

    def __init__(
        self,
        lexicon,
        searcher=None,
        stats_path="indexes/autocomplete_stats.json"
    ):
        self.lexicon = lexicon
        self.searcher = searcher

        self.root = TrieNode()
        self.term_count = 0

        # Load precomputed document frequencies once.
        if os.path.exists(stats_path):
            with open(stats_path, "r", encoding="utf-8") as file:
                self.frequency_cache = json.load(file)
        else:
            self.frequency_cache = {}

        self.build_trie()

    def build_trie(self):
        self.root = TrieNode()

        for term in self.lexicon.term_to_id:
            if re.fullmatch(r"[a-z]+", term.casefold()):
                self.insert(term)

        self.term_count = len(self.lexicon.term_to_id)

    def insert(self, word):
        word = word.casefold()
        node = self.root

        for character in word:
            if character not in node.children:
                node.children[character] = TrieNode()

            node = node.children[character]

        node.is_end_of_word = True

    def _refresh_if_needed(self):
        if len(self.lexicon.term_to_id) != self.term_count:
            self.build_trie()

    def _find_candidates(self, prefix, candidate_limit=200):
        node = self.root

        for character in prefix:
            if character not in node.children:
                return []

            node = node.children[character]

        candidates = []

        def collect(current_node, current_word):
            if len(candidates) >= candidate_limit:
                return

            if current_node.is_end_of_word and current_word != prefix:
                candidates.append(current_word)

            for character in sorted(current_node.children):
                if len(candidates) >= candidate_limit:
                    break

                collect(
                    current_node.children[character],
                    current_word + character
                )

        collect(node, prefix)
        return candidates

    def _get_document_frequency(self, word):
        term_id = self.lexicon.get_term_id(word)

        if term_id is None:
            return 0

        return self.frequency_cache.get(str(term_id), 0)

    def suggest(self, prefix, limit=5):
        self._refresh_if_needed()

        prefix = prefix.casefold().strip()

        if not prefix or not prefix.isalpha():
            return []

        limit = max(1, min(limit, 5))

        candidates = self._find_candidates(prefix)

        candidates.sort(
            key=lambda word: (
                -self._get_document_frequency(word),
                word
            )
        )

        return candidates[:limit]

    def suggest_last_word(self, query, limit=5):
        match = re.search(r"[a-zA-Z]+$", query)

        if not match:
            return []

        return self.suggest(match.group(), limit)
