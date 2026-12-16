import json
import os
import pytest

from src.barrels import BarrelIndex
from src.document_adder import DocumentAdder
from src.engine import SearchEngine
from src.forward_index import ForwardIndex
from src.inverted_index import InvertedIndex
from src.lexicon import Lexicon
from src.preprocessing import transform_record
from src.semantic import SemanticIndex
from src.tokenizer import tokenize_document
from frontend.document_store import DocumentStore


@pytest.fixture
def isolated_engine(tmp_path):
    """Builds a self-contained index + DocumentStore in tmp_path for testing."""
    index_dir = tmp_path / "indexes"
    barrel_dir = index_dir / "barrels"
    barrel_dir.mkdir(parents=True)
    docs_path = tmp_path / "documents.jsonl"

    seed = {
        "doc_id": 1,
        "title": "What are the pillars of Islam?",
        "content": "The five pillars are Shahada, Salah, Zakat, Sawm, and Hajj.",
        "context": "Foundational Sunni and Shia consensus summary.",
        "metadata": {"answer_length": 11, "context_length": 6},
    }
    docs_path.write_text(json.dumps(seed) + "\n", encoding="utf-8")

    lexicon = Lexicon()
    forward = ForwardIndex(lexicon)
    tokens = tokenize_document(seed)
    for field in ("title", "content", "context"):
        lexicon.add_terms(tokens[field])
    forward.add_document(tokens)

    inverted = InvertedIndex()
    inverted.build(forward)

    barrels = BarrelIndex(terms_per_barrel=5, max_positions_per_barrel=500)
    barrels.build(inverted)
    barrels.save(str(barrel_dir))
    lexicon.save(str(index_dir / "lexicon.json"))

    semantic = SemanticIndex()
    semantic.build([tokens])
    semantic.save(str(index_dir / "semantic_index.npz"))

    info = {
        "total_docs": 1,
        "unique_terms": len(lexicon.term_to_id),
        "num_barrels": len(barrels.barrel_starts),
        "terms_per_barrel": 5,
        "max_positions_per_barrel": 500,
    }
    (index_dir / "index_info.json").write_text(json.dumps(info), encoding="utf-8")

    engine = SearchEngine(str(index_dir))
    store = DocumentStore(str(docs_path))
    adder = DocumentAdder(engine, store, str(index_dir))
    return engine, store, adder, str(index_dir), str(docs_path)


def test_json_document_addition_processed_and_raw(isolated_engine, tmp_path):
    """Verifies adding both processed JSON and raw LCQA JSON records."""
    engine, store, adder, _, _ = isolated_engine

    # 1. Processed JSON schema file
    processed_file = tmp_path / "processed_doc.json"
    processed_file.write_text(
        json.dumps(
            {
                "title": "Nisab threshold for gold zakat",
                "content": "The nisab for gold is 87.48 grams of pure gold.",
                "context": "Classical Hanafi jurisprudence measurement.",
                "metadata": {"source": "json_upload"},
            }
        ),
        encoding="utf-8",
    )

    raw_json = json.loads(processed_file.read_text(encoding="utf-8"))
    res1 = adder.add_document(raw_json)
    assert res1["doc_id"] == 2
    assert any(doc_id == 2 for doc_id, _ in engine.search("nisab")["results"])

    # 2. Raw LCQA dataset JSON record transformed via preprocessing
    raw_lcqa_file = tmp_path / "raw_lcqa.json"
    raw_lcqa_file.write_text(
        json.dumps(
            {
                "Question": "Q: Ruling on travelling during Ramadan fasting?",
                "Answer": "A: A traveller may break the fast and make it up later.",
                "document": "Quran 2:184 permits concession for travellers.",
            }
        ),
        encoding="utf-8",
    )

    raw_record = json.loads(raw_lcqa_file.read_text(encoding="utf-8"))
    transformed = transform_record(raw_record, 1)
    assert transformed is not None
    transformed.pop("doc_id", None)

    res2 = adder.add_document(transformed)
    assert res2["doc_id"] == 3
    assert any(doc_id == 3 for doc_id, _ in engine.search("traveller")["results"])


def test_txt_document_addition(isolated_engine, tmp_path):
    """Verifies adding a document from a UTF-8 TXT file with title & context."""
    engine, store, adder, _, _ = isolated_engine

    txt_file = tmp_path / "sadaqah_notes.txt"
    txt_content = "Voluntary charity (Sadaqah) can be given at any time of the year."
    txt_file.write_text(txt_content, encoding="utf-8")

    answer = txt_file.read_text(encoding="utf-8")
    document = {
        "title": "Difference between Zakat and Sadaqah",
        "content": answer,
        "context": "General Islamic charity overview.",
        "metadata": {
            "answer_length": len(answer.split()),
            "context_length": len("General Islamic charity overview.".split()),
        },
    }

    res = adder.add_document(document)
    assert res["doc_id"] == 2
    retrieved = store.get_documents([2])[0]
    assert retrieved["title"] == "Difference between Zakat and Sadaqah"
    assert "Voluntary charity" in retrieved["content"]
    assert any(doc_id == 2 for doc_id, _ in engine.search("sadaqah")["results"])


def test_manual_document_addition_and_restart_persistence(isolated_engine):
    """Verifies manual document entry, validation errors, and persistence across restart."""
    engine, store, adder, index_dir, docs_path = isolated_engine

    # Empty fields must raise ValueError
    with pytest.raises(ValueError):
        adder.validate_document(
            {"title": "   ", "content": "Valid answer", "context": "Valid context", "metadata": {}}
        )

    manual_doc = {
        "title": "Conditions for valid Tayammum",
        "content": "Tayammum is performed with clean earth when water is unavailable.",
        "context": "Purification chapter in Fiqh.",
        "metadata": {"answer_length": 10, "context_length": 4},
    }

    res = adder.add_document(manual_doc)
    assert res["doc_id"] == 2

    # Reload engine & store from disk to verify persistence
    reloaded_engine = SearchEngine(index_dir)
    reloaded_store = DocumentStore(docs_path)

    assert reloaded_engine.info["total_docs"] == 2
    assert any(doc_id == 2 for doc_id, _ in reloaded_engine.search("tayammum")["results"])
    assert reloaded_store.get_documents([2])[0]["title"] == "Conditions for valid Tayammum"
