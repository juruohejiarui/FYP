"""Reproducibly select new A-tier records without reusing selected_100."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

from .pipeline import read_jsonl, entry_id

ROLES = {"patient": "患者", "doctor": "医生", "patient_voice": "患者", "doctor_voice": "医生"}


def turns_from(record: dict, field: str | None = None) -> list[dict]:
    turns = record.get(field, []) if field else record.get("dialogue") or record.get("raw_turns") or record.get("original_turns") or []
    result = []
    for turn in turns:
        if isinstance(turn, dict):
            role = turn.get("speaker") or turn.get("role") or turn.get("voice_role")
            text = str(turn.get("text") or "").strip()
        elif isinstance(turn, (list, tuple)) and len(turn) >= 2:
            role, text = turn[:2]
        else:
            continue
        role = ROLES.get(role, role)
        if text and role in {"患者", "医生"}:
            result.append({"speaker": role, "text": text})
    return result


def content_hash(turns: list[dict]) -> str:
    parts = []
    for turn in turns:
        text = unicodedata.normalize("NFKC", turn["text"])
        text = re.sub(r"\([^()]*\d+\s*岁[^()]*\)", "", text)
        parts.append(turn["speaker"] + ":" + re.sub(r"[^\w]", "", text).lower())
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def clean_record(record: dict) -> dict:
    raw_meta = record.get("meta") or record.get("patient_profile") or {}
    age = raw_meta.get("age")
    if isinstance(age, str):
        match = re.fullmatch(r"\s*(\d+)\s*岁?\s*", age)
        age = int(match[1]) if match else None
    if type(age) is not int or age < 0:
        age = None
    sex = raw_meta.get("sex")
    return {"dialogue_id": record["dialogue_id"], "source": record.get("source") or Path(record.get("source_file", "")).stem, "meta": {"sex": sex if sex in {"男", "女"} else None, "age": age, "language": "Chinese"}, "dialogue": turns_from(record)}


def select(pool: list[dict], old: list[dict], count: int, seed: int) -> list[dict]:
    excluded_ids = {entry_id(row) for row in old}
    excluded_hashes = set()
    for row in old:
        for field in ("dialogue", "raw_turns", "original_turns", "recording_turns"):
            turns = turns_from(row, field)
            if turns:
                excluded_hashes.add(content_hash(turns))
    seen_ids = set()
    seen_hashes = set(excluded_hashes)
    candidates = []
    for row in sorted(pool, key=lambda r: str(r.get("source_uid", ""))):
        identifier = entry_id(row)
        turns = turns_from(row)
        digest = content_hash(turns)
        if not turns or identifier in excluded_ids or identifier in seen_ids or digest in seen_hashes:
            continue
        seen_ids.add(identifier)
        seen_hashes.add(digest)
        candidates.append(row)
    if len(candidates) < count:
        raise ValueError(f"Only {len(candidates)} eligible candidates")
    return random.Random(seed).sample(candidates, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paths = [root / "selected2.txt", root / "data/raw/selected2_10.jsonl", root / "data/clean/selected2_10.jsonl", root / "data/raw/selected2_10_selection.json"]
    if any(path.exists() for path in paths):
        raise SystemExit("Selection outputs already exist; refusing to resample/overwrite")
    pool = read_jsonl(root / "data/raw/A_initial_best.jsonl")
    old = read_jsonl(root / "data/raw/selected_100.jsonl") + read_jsonl(root / "data/clean/selected_100.jsonl")
    old += [{"dialogue_id": int(i)} for i in re.findall(r"\d+", (root / "selected.txt").read_text())]
    chosen = select(pool, old, args.count, args.seed)
    paths[0].write_text(",".join(entry_id(row) for row in chosen) + "\n", encoding="utf-8")
    for path, rows in ((paths[1], chosen), (paths[2], [clean_record(row) for row in chosen])):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    manifest = {"seed": args.seed, "pool": "A_initial_best.jsonl", "count": len(chosen), "excluded_id_count": len({entry_id(row) for row in old}), "samples": [{"dialogue_id": row["dialogue_id"], "source_uid": row.get("source_uid"), "source_file": row.get("source_file"), "content_sha256": content_hash(turns_from(row))} for row in chosen]}
    paths[3].write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Selected:", ",".join(entry_id(row) for row in chosen))


if __name__ == "__main__":
    main()
