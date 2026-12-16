
import json
import os
import glob
import re

BARREL_DIR = "indexes/barrels"
OUTPUT_FILE = "indexes/autocomplete_stats.json"


def build_stats():
    # Match only numbered barrel files, not barrel_ranges.json.
    files = glob.glob(os.path.join(BARREL_DIR, "barrel_*.json"))
    files = [
        path for path in files
        if re.fullmatch(r"barrel_\d+\.json", os.path.basename(path))
    ]

    if not files:
        raise FileNotFoundError("No numbered barrel files found.")

    stats = {}

    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as file:
            barrel = json.load(file)

        if not isinstance(barrel, dict):
            raise ValueError(f"Invalid barrel structure: {file_path}")

        for term_id, postings in barrel.items():

            if not isinstance(postings, dict):
                raise ValueError(
                    f"Invalid postings for term {term_id} in {file_path}"
                )

            if term_id in stats:
                raise ValueError(
                    f"Duplicate term ID {term_id} found in {file_path}"
                )

            stats[term_id] = len(postings)

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(stats, file)

    print("Autocomplete statistics generated successfully.")
    print("Numbered barrel files processed:", len(files))
    print("Unique terms processed:", len(stats))
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    build_stats()
