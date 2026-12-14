from __future__ import annotations
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any


def normalize_problem(text: str) -> str:
    """Conservative Unicode/whitespace normalization used only for deduplication."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _prompt_id(normalized: str) -> str:
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_records(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}, got {type(data).__name__}")
    required = ("problem", "answer", "solution")
    unique: dict[str, dict[str, Any]] = {}
    duplicates = 0
    for source_index, row in enumerate(data):
        if not isinstance(row, dict) or any(not isinstance(row.get(k), str) for k in required):
            raise ValueError(f"Record {source_index} is missing string fields {required}")
        norm = normalize_problem(row["problem"])
        if not norm:
            raise ValueError(f"Record {source_index} has an empty normalized problem")
        key = _prompt_id(norm)
        if key in unique:
            duplicates += 1
            continue
        unique[key] = {
            "source_index": source_index,
            "prompt_id": key[:20],
            "problem_hash": key,
            "normalized_problem": norm,
            "problem": row["problem"],
            "answer": row["answer"],
            "solution": row["solution"],
        }
    manifest = {
        "path": str(path.resolve()),
        "format": "JSON array",
        "raw_records": len(data),
        "unique_problems": len(unique),
        "duplicate_problem_records_removed": duplicates,
        "fields": list(required),
    }
    return list(unique.values()), manifest


def freeze_splits(
    records: list[dict[str, Any]],
    seed: int = 42,
    candidate_count: int = 32,
    train_count: int = 24,
    retained_count: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    learning_count = candidate_count - train_count - retained_count
    if min(candidate_count, train_count, retained_count, learning_count) < 0:
        raise ValueError("Invalid candidate split sizes")
    ordered = sorted(
        records,
        key=lambda r: hashlib.sha256(f"{seed}\0{r['problem_hash']}".encode()).hexdigest(),
    )
    chosen = ordered[:candidate_count]
    if len(chosen) != candidate_count:
        raise ValueError(f"Need {candidate_count} unique problems; found {len(chosen)}")
    for i, row in enumerate(chosen):
        if i < train_count:
            split = "train"
        elif i < train_count + retained_count:
            split = "heldout_retained"
        else:
            split = "heldout_learning"
        row["split"] = split
        row["selection_seed"] = seed
        row["selection_rank"] = i
    split_hashes: dict[str, set[str]] = {}
    for row in chosen:
        split_hashes.setdefault(row["split"], set()).add(row["problem_hash"])
    names = list(split_hashes)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if split_hashes[a] & split_hashes[b]:
                raise AssertionError(f"Problem leakage between {a} and {b}")
    info = {
        "seed": seed,
        "selection": "stable SHA256 ordering over normalized problem text before any generation",
        "candidate_count": candidate_count,
        "train_count": train_count,
        "heldout_retained_count": retained_count,
        "heldout_learning_count": learning_count,
        "split_problem_leakage": False,
        "split_note": "heldout_retained/heldout_learning are P0 development roles assigned by deterministic hash; source dataset has no temporal old/new labels",
    }
    return chosen, info


def write_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
