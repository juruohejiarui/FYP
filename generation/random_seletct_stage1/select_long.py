"""Select a long-conversation subset of the existing Stage1 candidate set."""
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, median

from .select import allocate

GENERATION = Path(__file__).resolve().parents[1]
SOURCE = GENERATION / "data" / "random_seletct_stage1"
OUTPUT = SOURCE.parent / "random_seletct_stage1_long1000"
EXAMPLES = GENERATION / "convert_stage1" / "prompts" / "v8_full_dialogue_examples.md"
SCORE_QUOTAS = {4: 500, 3: 450, 2: 50}
LOWER_SYSTEMS = {"妇科", "妊娠与生育咨询"}
LOWER_TOPICS = {"男性性功能与生育", "男性生殖器疾病", "妇科肿瘤"}


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def count_length(record):
    texts = [turn["text"] for turn in record["dialogue"]]
    return sum(bool(text.strip()) for text in texts), sum(char.isalnum() for text in texts for char in text)


def summary(values):
    values = sorted(values)
    return {"min": values[0], "p10": values[(len(values)-1)//10], "median": median(values),
            "mean": round(mean(values), 2), "p90": values[9*(len(values)-1)//10], "max": values[-1]}


def main(output=OUTPUT):
    data_path = SOURCE / "selected.jsonl"
    metadata_path = SOURCE / "selection_metadata.csv"
    with data_path.open(encoding="utf-8") as stream:
        source_rows = [json.loads(line) for line in stream if line.strip()]
    records = {row["dialogue_id"]: row for row in source_rows}
    with metadata_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        side_rows = list(reader)
    side = {int(row["dialogue_id"]): row for row in side_rows}
    if len(records) != len(side) or len(source_rows) != len(side_rows) or len(records) != len(source_rows) or len(records) != 2500:
        raise ValueError("Expected 2,500 unique data and metadata rows")
    if records.keys() != side.keys() or any(row["source_uid"] != side[i]["source_uid"] for i, row in records.items()):
        raise ValueError("Candidate records and metadata disagree")
    examples = {int(value) for value in re.findall(r"(?m)^<!-- dialogue_id: (\d+) -->$", EXAMPLES.read_text())}
    metrics = {i: count_length(row) for i, row in records.items()}
    labels = {i: json.loads(row["label"]) or {} for i, row in side.items()}
    systems = {i: label.get("system") or "未知" for i, label in labels.items()}
    topics = {i: label.get("topic") or "未知" for i, label in labels.items()}
    lowered = {i for i in records if systems[i] in LOWER_SYSTEMS or topics[i] in LOWER_TOPICS}
    turns, chars = (sorted(column) for column in zip(*metrics.values()))

    def length_rank(i):
        n, c = metrics[i]
        return (-(3 * bisect_right(chars, c) + 2 * bisect_right(turns, n)), -c, -n, i)

    groups = defaultdict(lambda: defaultdict(list))
    for i in records.keys() - examples:
        groups[int(side[i]["overall"]), i in lowered][systems[i]].append(i)
    chosen = []
    for score, quota in SCORE_QUOTAS.items():
        for downsampled, count in ((True, quota // 10), (False, quota - quota // 10)):
            buckets = groups[score, downsampled]
            capacities = {system: len(ids) for system, ids in buckets.items()}
            for system, take in allocate(capacities, capacities, count).items():
                chosen.extend(sorted(buckets[system], key=length_rank)[:take])
    chosen.sort()
    if len(chosen) != 1000 or len(set(chosen)) != 1000 or set(chosen) & examples or len(set(chosen) & lowered) != 100:
        raise ValueError("Selection failed size, uniqueness, example exclusion or downsampling checks")

    all_ids = list(records)
    lengths = {name: {metric: summary([metrics[i][column] for i in ids])
                      for column, metric in enumerate(("原始轮次", "正文字符"))}
               for name, ids in (("原 2500 条", all_ids), ("新 1000 条", chosen))}
    system_all = Counter(systems.values())
    system_new = Counter(systems[i] for i in chosen)
    topic_all = Counter((systems[i], topics[i]) for i in records)
    topic_new = Counter((systems[i], topics[i]) for i in chosen)

    lines = ["# Stage1 2,500 条候选与 1,000 条长对话子集", "",
             "保留原 2、3、4 分的比例，各档分别为 50、450、500 条。排除原候选里的完整 few-shot 病例，以便直接用于生成。每个分档内，妇科、生殖相关组固定占 10%，两组分别按原系统比例分配名额。",
             "", "生殖相关组包含妇科、妊娠与生育咨询，以及男性性功能与生育、男性生殖器疾病、妇科肿瘤。普通泌尿病例保留在常规组。以主标签分类，每条只计一次。",
             "", "在配额组内按长度选择。正文字符数的全池分位排名占 60%，原始轮次数占 40%。正文字符数统计原始轮次 text 中的汉字、字母和数字。原始轮次计非空 turn，保留平台消息原有的分轮。",
             "", "## 轮次与字数", "",
             "| 数据 | 指标 | 最小 | P10 | 中位数 | 均值 | P90 | 最大 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, stats in lengths.items():
        for metric, values in stats.items():
            lines.append(f"| {name} | {metric} | " + " | ".join(map(str, values.values())) + " |")
    lines += ["", "## 病种系统分布", "", "| 系统 | 原 2,500 条 | 占比 | 新 1,000 条 | 占比 |",
              "|---|---:|---:|---:|---:|"]
    for system in sorted(system_all, key=lambda key: (-system_all[key], key)):
        old, new = system_all[system], system_new[system]
        lines.append(f"| {system} | {old} | {old / 2500:.2%} | {new} | {new / 1000:.2%} |")
    lines += ["", "## 重点降低的病种", "", "| 分类 | 原 2,500 条 | 新 1,000 条 |", "|---|---:|---:|"]
    for system in sorted(LOWER_SYSTEMS):
        lines.append(f"| {system} | {system_all[system]} | {system_new[system]} |")
    for topic in sorted(LOWER_TOPICS):
        old = sum(n for (_, label), n in topic_all.items() if label == topic)
        new = sum(n for (_, label), n in topic_new.items() if label == topic)
        lines.append(f"| {topic} | {old} | {new} |")
    lines.append(f"| 合计 | {len(lowered)}（{len(lowered)/2500:.2%}） | 100（10.00%） |")
    lines += ["", f"## 病种细类分布（{len(topic_all) - 1} → {len(topic_new) - int(('未知', '未知') in topic_new)} 类，不含未知）",
              "", "| 系统 | 病种细类 | 原 2,500 条 | 新 1,000 条 |", "|---|---|---:|---:|"]
    for (system, topic), old in sorted(topic_all.items()):
        lines.append(f"| {system} | {topic} | {old} | {topic_new[system, topic]} |")

    output.mkdir(parents=True, exist_ok=False)
    with (output / "selected.jsonl").open("w", encoding="utf-8") as stream:
        for i in chosen:
            stream.write(json.dumps(records[i], ensure_ascii=False) + "\n")
    with (output / "selection_metadata.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*fields, "turn_count", "text_char_count", "downsampled_group"])
        writer.writeheader()
        for i in chosen:
            writer.writerow({**side[i], "turn_count": metrics[i][0], "text_char_count": metrics[i][1],
                             "downsampled_group": int(i in lowered)})
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {"input_sha256": {p.name: file_hash(p) for p in (data_path, metadata_path, EXAMPLES)},
                "implementation_sha256": file_hash(Path(__file__)), "score_quotas": SCORE_QUOTAS,
                "downsampled_share": 0.1, "downsampled_systems": sorted(LOWER_SYSTEMS),
                "downsampled_topics": sorted(LOWER_TOPICS), "excluded_fewshot_ids": sorted(examples & records.keys()),
                "length_ranking_weights": {"characters": 0.6, "turns": 0.4},
                "selected_ids": chosen, "lengths": lengths,
                "output_sha256": {name: file_hash(output / name) for name in ("selected.jsonl", "selection_metadata.csv", "report.md")}}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
