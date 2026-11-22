import glob
import json
import os
import re
from typing import Dict, Optional


def clean_text(text: Optional[str], strip_prefix: str = "") -> str:
    """Normalize whitespace, remove dataset marker artifacts, and strip optional Q:/A: prefixes."""
    if not isinstance(text, str):
        return ""
    cleaned = text.strip()
    if strip_prefix:
        cleaned = re.sub(rf"^{strip_prefix}\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    # Remove dataset boundary markers like '--T--' and empty parentheses '( )'
    cleaned = re.sub(r"--[A-Z]--", "", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def transform_record(raw_record: Dict, doc_id: int) -> Optional[Dict]:
    """
    Validate and convert a raw LCQA record into the standardized document schema.
    Returns None if any required field is empty after cleaning.
    """
    title = clean_text(raw_record.get("Question"), strip_prefix=r"(?:Q|Question)")
    content = clean_text(raw_record.get("Answer"), strip_prefix=r"(?:A|Answer)")
    context = clean_text(raw_record.get("document"))

    if not title or not content or not context:
        return None

    return {
        "doc_id": doc_id,
        "title": title,
        "content": content,
        "context": context,
        "metadata": {
            "answer_length": len(content.split()),
            "context_length": len(context.split()),
        },
    }


def preprocess_dataset(raw_dir: str = "data/raw", output_path: str = "data/processed/documents.jsonl") -> Dict[str, int]:
    """Read all raw JSONL files, clean records, assign sequential doc_ids, and write standardized JSONL."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    raw_files = sorted(glob.glob(os.path.join(raw_dir, "*.jsonl")))

    if not raw_files:
        raise FileNotFoundError(f"No .jsonl files found in {raw_dir}")

    stats = {
        "files_processed": len(raw_files),
        "total_read": 0,
        "dropped_invalid": 0,
        "total_saved": 0,
    }

    next_doc_id = 1

    with open(output_path, "w", encoding="utf-8") as outfile:
        for filepath in raw_files:
            print(f"Processing {filepath}...")
            with open(filepath, "r", encoding="utf-8") as infile:
                for line in infile:
                    line = line.strip()
                    if not line:
                        continue
                    stats["total_read"] += 1
                    try:
                        raw_record = json.loads(line)
                    except json.JSONDecodeError:
                        stats["dropped_invalid"] += 1
                        continue

                    doc = transform_record(raw_record, next_doc_id)
                    if doc is None:
                        stats["dropped_invalid"] += 1
                        continue

                    outfile.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    next_doc_id += 1
                    stats["total_saved"] += 1

    return stats


if __name__ == "__main__":
    summary = preprocess_dataset()
    print("\n--- Preprocessing Complete ---")
    for key, value in summary.items():
        print(f"{key}: {value}")
