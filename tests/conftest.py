"""
Shared fixtures: builds a small real index (Lexicon -> Forward -> Inverted ->
Barrels saved to disk) so tests exercise the actual indexing modules.
"""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.barrels import BarrelIndex
from src.forward_index import ForwardIndex
from src.inverted_index import InvertedIndex
from src.lexicon import Lexicon
from src.tokenizer import tokenize_document

DOCUMENTS = [
    {"doc_id": 1, "title": "Prayer in Islam",
     "content": "How to pray salat daily prayer",
     "context": "Quran prayer verses"},
    {"doc_id": 2, "title": "Fasting rules",
     "content": "Fasting in Ramadan and prayer",
     "context": "Hadith about fasting"},
    {"doc_id": 3, "title": "Charity zakat",
     "content": "Zakat is charity given yearly",
     "context": "Quran verse on charity"},
    {"doc_id": 4, "title": "Pilgrimage",
     "content": "Hajj pilgrimage to Mecca",
     "context": "Hadith hajj"},
]

TERMS_PER_BARREL = 3


@pytest.fixture
def index_env(tmp_path):
    lexicon = Lexicon()
    forward = ForwardIndex(lexicon)

    tokenized = [tokenize_document(doc) for doc in DOCUMENTS]

    for doc in tokenized:
        for name in ("title", "content", "context"):
            lexicon.add_terms(doc[name])

    for doc in tokenized:
        forward.add_document(doc)

    inverted = InvertedIndex()
    inverted.build(forward)

    builder = BarrelIndex(terms_per_barrel=TERMS_PER_BARREL)
    builder.build(inverted)

    barrel_dir = str(tmp_path / "barrels")
    builder.save(barrel_dir)

    return SimpleNamespace(
        lexicon=lexicon,
        inverted=inverted,
        built_barrels=builder,               # barrels held in memory
        barrel_dir=barrel_dir,
        total_docs=len(DOCUMENTS),
        num_barrels=len(builder.barrels),
        # fresh BarrelIndex that must read barrels from disk
        new_barrel_index=lambda: BarrelIndex(terms_per_barrel=TERMS_PER_BARREL),
    )
