"""
Writes indexes/autocomplete_stats.json (term ID -> document frequency).

build_index.py already writes this file; run this only to regenerate it:

    python -m src.build_autocomplete_stats
"""

import json
import os

import numpy as np

from src.barrels import DIRECTORY_FILE

BARREL_DIR = "indexes/barrels"
OUTPUT_FILE = "indexes/autocomplete_stats.json"


def build_stats():
    directory_path = os.path.join(BARREL_DIR, DIRECTORY_FILE)

    if not os.path.exists(directory_path):
        raise FileNotFoundError(
            f"{directory_path} not found. Build the index first: "
            "python -m src.build_index"
        )

    directory = np.load(directory_path)

    stats = {
        str(term_id): int(df)
        for term_id, df in enumerate(directory["df"].tolist())
        if df
    }

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(stats, file)

    print("Autocomplete statistics generated successfully.")
    print("Unique terms processed:", len(stats))
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    build_stats()
