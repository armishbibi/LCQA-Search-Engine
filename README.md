# Islamic QA Search Engine

**Course:** CS-250 – Data Structures and Algorithms  
**Institution:** NUST SEECS  
**Project:** Islamic Question Answering Search Engine

## 1. Project Overview

The Islamic QA Search Engine is a search system built using the LCQA-Islamic dataset. It allows users to search Islamic question-answering documents using keywords.

The system uses data structures and information retrieval techniques to organize documents, find relevant matches, and rank search results.

## 2. Main Components

- **Preprocessing:** Cleans and standardizes the dataset.
- **Tokenizer:** Converts text into individual tokens.
- **Lexicon:** Assigns a unique integer ID to each distinct term.
- **Forward Index:** Stores the positions of terms in each document.
- **Inverted Index:** Maps terms to the documents and positions where they appear.
- **Barrel Index:** Divides the inverted index into smaller sections for efficient loading.
- **Query Processing:** Processes user queries and identifies matching terms.
- **Search:** Retrieves matching documents.
- **Ranking:** Scores and orders documents according to relevance.

## 3. Project Structure

```text
LCQA-Search-Engine/
│
├── data/
│   └── sample/
│       └── sample_documents.jsonl
│
├── docs/
│   └── dataset_schema.md
│
├── indexes/
│   └── (generated index files)
│
├── src/
│   ├── tokenizer.py
│   ├── lexicon.py
│   ├── forward_index.py
│   ├── inverted_index.py
│   ├── barrels.py
│   ├── preprocessing.py
│   ├── query_processor.py
│   ├── ranking.py
│   ├── search.py
│   └── build_index.py
│
├── tests/
│   ├── test_tokenizer.py
│   ├── test_lexicon.py
│   ├── test_forward_index.py
│   ├── test_inverted_index.py
│   ├── test_preprocessing.py
│   ├── test_query_processor.py
│   ├── test_ranking.py
│   └── test_search.py
│
├── requirements.txt
└── README.md
```

## 4. Dataset

The project uses the LCQA-Islamic dataset.

Each document follows a standardized JSON structure