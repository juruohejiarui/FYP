"""Strict v7 dialogue/annotation parsing; offsets refer to untagged text."""

import re

TURN = re.compile(r"T([1-9]\d*)\|([PD])\|([^|\r\n]+)")
LEGACY_TURN = re.compile(r"T([1-9]\d*)\s+([PD])\s+(.+)")
TOKEN = re.compile(r"\{([^{}]+)\}")
OVERLAP = re.compile(r"ov:T([1-9]\d*)@([^{}#@\n]+)#([1-9]\d*)\+([0-9]+)")
EVENTS = {"sigh", "in", "out", "breath", "laugh"}


def validate_cell(text: str) -> None:
    if any(c == "|" or ord(c) < 32 or c in "\x7f\u2028\u2029" for c in text):
        raise ValueError("Dialogue cells cannot contain pipes or line/control characters")
    if "```" in text or any(sequence in text for sequence in (r"\n", r"\r", r"\t")):
        raise ValueError("Dialogue cells cannot contain fences or escaped line/control characters")


def parse_dialogue(text: str) -> list[dict]:
    turns = []
    for line in text.strip().splitlines():
        # Space-separated rows remain readable for existing v7 run logs.
        match = TURN.fullmatch(line.strip()) or LEGACY_TURN.fullmatch(line.strip())
        if not match or int(match[1]) != len(turns) + 1:
            raise ValueError(f"Expected sequential T{len(turns) + 1}|P/D|text with exactly three cells: {line}")
        utterance = match[3].strip()
        validate_cell(utterance)
        if any(c in utterance for c in "{}"):
            raise ValueError("B1 must contain spoken text only")
        if len(re.findall(r"[\u3400-\u9fff]", utterance)) > 60:
            raise ValueError(f"T{len(turns) + 1} exceeds 60 spoken Chinese characters; split the turn")
        turns.append({"speaker": {"P": "患者", "D": "医生"}[match[2]], "text": utterance})
    if not turns:
        raise ValueError("Empty dialogue")
    return turns


def plain_text(text: str) -> str:
    return TOKEN.sub("", text)


def anchor_span(text: str, anchor: str, occurrence: int) -> tuple[int, int]:
    matches = list(re.finditer(re.escape(anchor), text))
    if not anchor or occurrence < 1 or occurrence > len(matches):
        raise ValueError(f"Missing anchor {anchor!r} occurrence {occurrence}")
    found = matches[occurrence - 1]
    return found.start(), found.end()


def validate_dialogue(turns: list[dict]) -> None:
    for index, turn in enumerate(turns):
        text = turn["text"]
        validate_cell(text)
        if turn["speaker"] not in {"患者", "医生"} or not plain_text(text).strip():
            raise ValueError(f"Invalid speaker/empty spoken text at T{index + 1}")
        if "{" in plain_text(text) or "}" in plain_text(text):
            raise ValueError("Unbalanced tag braces")
        emphasis = False
        overlap_count = 0
        for token in TOKEN.finditer(text):
            tag = token[1]
            if tag == "em":
                if emphasis:
                    raise ValueError("Nested emphasis")
                emphasis = True
                emphasis_start = token.end()
            elif tag == "/em":
                if not emphasis or not plain_text(text[emphasis_start:token.start()]).strip():
                    raise ValueError("Unmatched/empty emphasis")
                emphasis = False
            elif tag in EVENTS:
                continue
            elif re.fullmatch(r"p:[1-9]\d*", tag):
                if int(tag[2:]) > 3000:
                    raise ValueError("Pause exceeds 3000 ms")
            elif (overlap := OVERLAP.fullmatch(tag)):
                target = int(overlap[1]) - 1
                if token.start() != 0 or overlap_count or target >= index:
                    raise ValueError("Overlap must occur once at turn start and reference an earlier turn")
                if turns[target]["speaker"] == turn["speaker"]:
                    raise ValueError("Overlap must reference another speaker")
                anchor_span(plain_text(turns[target]["text"]), overlap[2], int(overlap[3]))
                if int(overlap[4]) > 1000:
                    raise ValueError("Overlap offset exceeds 1000 ms")
                overlap_count += 1
            else:
                raise ValueError(f"Unsupported tag {{{tag}}}")
        if emphasis:
            raise ValueError("Unclosed emphasis")


def annotate(turns: list[dict], plan: str) -> list[dict]:
    """Compile sparse B2 edits without allowing any change to spoken words."""
    result = [dict(turn) for turn in turns]
    if plan.strip() == "NONE":
        validate_dialogue(result)
        return result
    edits: dict[int, list[tuple[int, int, str]]] = {}
    seen_lines = set()
    for line in plan.strip().splitlines():
        match = re.fullmatch(r"T([1-9]\d*)\s*\|\s*(.+)", line.strip())
        if not match:
            raise ValueError(f"Invalid annotation line: {line}")
        index = int(match[1]) - 1
        if index >= len(turns) or index in seen_lines:
            raise ValueError("Unknown or duplicate annotation turn")
        seen_lines.add(index)
        text = turns[index]["text"]
        for event in (part.strip() for part in match[2].split(";")):
            bucket = edits.setdefault(index, [])
            if (m := re.fullmatch(r"(sigh|in|out|breath|laugh)@start", event)):
                bucket.append((0, 1, "{" + m[1] + "}"))
            elif (m := re.fullmatch(r"(sigh|in|out|breath|laugh)@(before|after):(.+)#([1-9]\d*)", event)):
                start, end = anchor_span(text, m[3], int(m[4]))
                bucket.append((start if m[2] == "before" else end, 1, "{" + m[1] + "}"))
            elif (m := re.fullmatch(r"em@(.+)#([1-9]\d*)", event)):
                start, end = anchor_span(text, m[1], int(m[2]))
                bucket.extend([(start, 2, "{em}"), (end, 0, "{/em}")])
            elif (m := re.fullmatch(r"p@start=([1-9]\d*)", event)):
                bucket.append((0, 1, "{p:" + m[1] + "}"))
            elif (m := re.fullmatch(r"p@(before|after):(.+)#([1-9]\d*)=([1-9]\d*)", event)):
                start, end = anchor_span(text, m[2], int(m[3]))
                bucket.append((start if m[1] == "before" else end, 1, "{p:" + m[4] + "}"))
            elif (m := re.fullmatch(r"ov@T([1-9]\d*):([^#]+)#([1-9]\d*)\+([0-9]+)", event)):
                bucket.append((0, -1, "{ov:T" + m[1] + "@" + m[2] + "#" + m[3] + "+" + m[4] + "}"))
            else:
                raise ValueError(f"Unsupported annotation: {event}")
    for index, bucket in edits.items():
        if len(bucket) != len(set(bucket)):
            raise ValueError("Duplicate annotation")
        text = turns[index]["text"]
        # Sort closing tags before opening tags at shared boundaries.
        insertions: dict[int, list[str]] = {}
        for position, order, tag in sorted(bucket):
            insertions.setdefault(position, []).append(tag)
        result[index]["text"] = "".join("".join(insertions.get(i, [])) + (text[i] if i < len(text) else "") for i in range(len(text) + 1))
    validate_dialogue(result)
    assert all(plain_text(a["text"]) == b["text"] for a, b in zip(result, turns))
    return result
