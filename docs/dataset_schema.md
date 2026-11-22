# Processed Dataset & Document Schema

## Overview
- Source Dataset: LCQA-Islamic (train.jsonl, valid.jsonl, test.jsonl)
- Output Location: data/processed/documents.jsonl (local, gitignored)
- Total Clean Records: 66,087 (out of 66,788 raw records; 701 incomplete records removed)
- Regeneration Command: python src/preprocessing.py

## Standardized JSONL Record Schema
Each line in data/processed/documents.jsonl is a UTF-8 JSON object with continuous doc_ids starting at 1:

    {
      "doc_id": 1,
      "title": "Question text (cleaned)",
      "content": "Answer text (cleaned)",
      "context": "Supporting Quran, Tafseer, or Hadith text (cleaned)",
      "metadata": {
        "answer_length": 20,
        "context_length": 899
      }
    }

## Field Usage for Indexing & Ranking
- doc_id (int): Sequential primary identifier (1 to 66087), used across the forward index and inverted index barrels.
- title (str): Indexed for title-weighted search and Trie autocomplete.
- content (str): Main searchable answer body and result preview.
- context (str): Supporting passage displayed as a snippet in search results and in full on the detail page.
- metadata.answer_length (int): Word count of content for supplementary ranking.
- metadata.context_length (int): Word count of context for supplementary ranking.

## Dynamic Document Addition
To add new documents at runtime using the exact same cleaning and metadata rules, import transform_record(raw_record, doc_id) from src/preprocessing.py.
