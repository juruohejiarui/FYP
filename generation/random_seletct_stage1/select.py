"""Select stage1 blueprints locally, without changing the source corpus."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import random
import tempfile

from ..score_csv import CASES, SCORES, SCORE_KEYS, SELECTION, ScoreWriter, input_path, read_rows

ROOT = Path(__file__).resolve().parents[2]
QUOTAS = {4: 1250, 3: 1125, 2: 125}
SEED = 20261121
FIELDS = SCORE_KEYS


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def read_index(path, fingerprints, schema=None):
    path = input_path(path)
    data = path.read_bytes()
    fingerprints[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = digest(data)
    index = {}
    rows = (read_rows(path, schema) if schema else
            (json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()))
    for line_no, row in enumerate(rows, 1):
        identifier = row.get("dialogue_id")
        if type(identifier) is not int or identifier < 1 or identifier in index:
            raise ValueError(f"{path}:{line_no}: invalid or duplicate dialogue_id")
        index[identifier] = row
    return index


def load_inputs(input_dir):
    fingerprints = {}
    scores = read_index(input_dir / "scores.csv", fingerprints, SCORES)
    labels = read_index(input_dir / "disease_v1/labels.jsonl", fingerprints)
    for identifier, row in scores.items():
        values = row.get("scores", {})
        if any(type(values.get(f)) is not int or not 1 <= values[f] <= 5 for f in FIELDS):
            raise ValueError(f"Invalid scores: {identifier}")
    for identifier, label in labels.items():
        score = scores.get(identifier)
        if score is None or label.get("source_uid") != score.get("source_uid") or label.get("overall") != score["scores"]["overall"]:
            raise ValueError(f"Label/score association conflict: {identifier}")
        if not all(isinstance(label.get(f), str) and label[f].strip() for f in ("system", "topic", "status")):
            raise ValueError(f"Invalid label: {identifier}")
    records = {}
    for overall in QUOTAS:
        part = read_index(input_dir / f"score_{overall}.csv", fingerprints, CASES)
        for identifier, row in part.items():
            score = scores.get(identifier)
            if identifier in records or score is None or score["scores"]["overall"] != overall or row.get("source_uid") != score.get("source_uid"):
                raise ValueError(f"Dialogue/score association conflict: {identifier}")
            dialogue = row.get("dialogue")
            if not isinstance(dialogue, list) or not dialogue or any(not isinstance(t, dict) or not isinstance(t.get("speaker"), str) or not isinstance(t.get("text"), str) for t in dialogue):
                raise ValueError(f"Invalid dialogue structure: {identifier}")
            records[identifier] = row
    expected = {i for i, r in scores.items() if r["scores"]["overall"] in QUOTAS}
    if set(records) != expected:
        raise ValueError("Score files do not cover the complete 2/3/4-point pool")
    return records, scores, labels, fingerprints


def allocate(capacities, weights, count):
    """Capped proportional water filling, then deterministic largest remainder."""
    if type(count) is not int or count < 0 or count > sum(capacities.values()):
        raise ValueError("Insufficient capacity or invalid quota")
    if count == 0:
        return {key: 0 for key in capacities}
    if any(c < 0 or weights.get(k, 0) <= 0 or not math.isfinite(weights[k]) for k, c in capacities.items()):
        raise ValueError("Invalid capacities/weights")
    active = {k for k, c in capacities.items() if c > 0}
    ideals = {k: 0.0 for k in capacities}
    remaining = count
    while active:
        factor = remaining / sum(weights[k] for k in sorted(active))
        saturated = {k for k in active if factor * weights[k] >= capacities[k]}
        if not saturated:
            for k in active:
                ideals[k] = factor * weights[k]
            break
        for k in saturated:
            ideals[k] = float(capacities[k])
            remaining -= capacities[k]
        active -= saturated
    result = {k: min(capacities[k], math.floor(v)) for k, v in ideals.items()}
    missing = count - sum(result.values())
    order = sorted((k for k in capacities if result[k] < capacities[k]), key=lambda k: (-(ideals[k] - result[k]), k))
    for k in order[:missing]:
        result[k] += 1
    if sum(result.values()) != count:
        raise ValueError("Integer quota allocation failed")
    return result


def select(records, scores, labels, seed=SEED):
    groups = {s: defaultdict(list) for s in QUOTAS}
    totals = Counter()
    unknown = {s: [] for s in QUOTAS}
    for identifier in sorted(records):
        overall = scores[identifier]["scores"]["overall"]
        label = labels.get(identifier)
        if label is None:
            unknown[overall].append(identifier)
        else:
            key = (label["system"], label["topic"])
            groups[overall][key].append(identifier)
            totals[key] += 1
    weights = {k: math.sqrt(n) for k, n in totals.items()}
    rng = random.Random(seed)
    chosen, allocations = [], []
    for overall, target in QUOTAS.items():
        size = sum(map(len, groups[overall].values())) + len(unknown[overall])
        if size < target:
            raise ValueError(f"Insufficient score-{overall} pool: {size} < {target}")
        # Exact half-up rounding for positive integers, without float ambiguity.
        unknown_count = (2 * target * len(unknown[overall]) + size) // (2 * size)
        quotas = allocate({k: len(v) for k, v in groups[overall].items()}, weights, target - unknown_count)
        for key in sorted(quotas):
            chosen.extend(rng.sample(groups[overall][key], quotas[key]))
            allocations.append({"overall": overall, "system": key[0], "topic": key[1], "pool_count": len(groups[overall][key]), "weight": weights[key], "selected_count": quotas[key]})
        chosen.extend(rng.sample(unknown[overall], unknown_count))
        allocations.append({"overall": overall, "system": None, "topic": None, "pool_count": len(unknown[overall]), "weight": None, "selected_count": unknown_count})
    chosen.sort()
    if len(chosen) != sum(QUOTAS.values()) or len(set(chosen)) != len(chosen):
        raise ValueError("Selection count/uniqueness check failed")
    return chosen, allocations


def distribution(ids, scores, labels, field):
    if field == "overall":
        return Counter(str(scores[i]["scores"]["overall"]) for i in ids)
    return Counter(labels[i][field] if i in labels else "未知" for i in ids)


def report(records, scores, labels, chosen, allocations):
    before = sorted(records)
    lines = ["# Stage1 抽样报告", "", f"候选 {len(before)} 条；选中 {len(chosen)} 条。种子 `{SEED}`。", "", "病种权重为合并候选池类别数量的平方根，在每个分数档内封顶分配；未知标签按档内比例单列。不添加内容筛选。", ""]
    for field, title in (("overall", "总分"), ("system", "系统"), ("status", "状态")):
        a, b = distribution(before, scores, labels, field), distribution(chosen, scores, labels, field)
        lines += [f"## {title}", "", "| 类别 | 候选 | 选中 | 候选占比 | 选中占比 |", "|---|---:|---:|---:|---:|"]
        for key in sorted(a):
            lines.append(f"| {key} | {a[key]} | {b[key]} | {a[key]/len(before):.2%} | {b[key]/len(chosen):.2%} |")
        lines.append("")
    topics = sorted({(a["system"], a["topic"]) for a in allocations if a["system"] is not None})
    lookup = {(a["overall"], a["system"], a["topic"]): a for a in allocations}
    covered = sum(any(lookup.get((s, *key), {}).get("selected_count", 0) for s in QUOTAS) for key in topics)
    lines += ["## 固定病种类别", "", f"候选池实际出现 {len(topics)} 类，选中覆盖 {covered} 类。附加标签不重复计数。", "", "| 系统 | 类别 | 候选 | 选中 | 候选占比 | 选中占比 | 4分 | 3分 | 2分 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in topics:
        parts = [lookup.get((s, *key), {}) for s in QUOTAS]
        counts = [r.get("selected_count", 0) for r in parts]
        n, m = sum(r.get("pool_count", 0) for r in parts), sum(counts)
        lines.append(f"| {key[0]} | {key[1]} | {n} | {m} | {n/len(before):.2%} | {m/len(chosen):.2%} | {' | '.join(map(str, counts))} |")
    lines += ["", "## 对话长度", "", "字符数为所有轮次 text 的字符数之和，含标点；分位数使用排序后的 floor((n−1)×p) 位置。", "", "| 集合 | 指标 | 最小 | P10 | P50 | P90 | 最大 |", "|---|---|---:|---:|---:|---:|---:|"]
    for name, ids in (("全部候选", before), ("全部选中", chosen)):
        for metric in ("轮次", "字符数"):
            values = sorted(len(records[i]["dialogue"]) if metric == "轮次" else sum(len(t["text"]) for t in records[i]["dialogue"]) for i in ids)
            q = [values[math.floor((len(values)-1)*p)] for p in (0, .1, .5, .9, 1)]
            lines.append(f"| {name} | {metric} | {' | '.join(map(str, q))} |")
    return "\n".join(lines) + "\n"


def run(input_dir, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    records, scores, labels, fingerprints = load_inputs(input_dir)
    chosen, allocations = select(records, scores, labels)
    metadata = io.StringIO(newline="")
    writer = ScoreWriter(metadata, SELECTION)
    for identifier in chosen:
        label = labels.get(identifier)
        writer.write({"dialogue_id": identifier, "source_uid": records[identifier]["source_uid"],
                      "scores": scores[identifier]["scores"], "label": label,
                      "label_status": "available" if identifier in labels else "unknown"})
    payloads = {
        "selected.jsonl": "".join(encode(records[i]) + "\n" for i in chosen),
        "selection_metadata.csv": metadata.getvalue(),
        "report.md": report(records, scores, labels, chosen, allocations),
    }
    manifest = {
        "schema_version": 1, "algorithm": "per-score capped pooled-topic sqrt weights; largest remainder; integer half-up unknown allocation",
        "seed": SEED, "score_processing_order": list(QUOTAS), "score_quotas": QUOTAS,
        "input_sha256": fingerprints, "implementation_sha256": digest(Path(__file__).read_bytes()),
        "candidate_count": len(records), "selected_count": len(chosen), "selected_ids": chosen,
        "allocations": allocations, "output_sha256": {name: digest(value.encode()) for name, value in payloads.items()},
    }
    payloads["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    # Fully validate and prepare in memory before publishing the complete directory.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage1-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir()
        for name, content in payloads.items():
            (staging / name).write_text(content, encoding="utf-8")
        if output_dir.exists():
            raise FileExistsError(f"Output appeared during selection: {output_dir}")
        staging.rename(output_dir)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "generation/data/filtered/fp8_low1024_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generation/data/random_seletct_stage1")
    args = parser.parse_args()
    manifest = run(args.input_dir.resolve(), args.output_dir.resolve())
    print(f"Selected {manifest['selected_count']} dialogues -> {args.output_dir}")


if __name__ == "__main__":
    main()
