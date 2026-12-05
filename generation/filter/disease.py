"""Independent, resumable disease-topic annotation; never alters quality scores."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import threading
import time

from .pipeline import HERE, ROOT, SCORES_FILE, api, atomic_json, directory_lock, dump, sha
from ..score_csv import CASES, SCORES, input_path, read_rows

STATUSES = ('established', 'suspected', 'symptom', 'general', 'nonclinical', 'unclear')
FIELDS = {'topic', 'disease', 'status', 'secondary', 'evidence'}


def load_inputs(directory):
    scores = {}
    for r in read_rows(directory / SCORES_FILE, SCORES):
        if r['dialogue_id'] in scores:
            raise ValueError('Duplicate score ID')
        scores[r['dialogue_id']] = r
    cases = []
    for grade in range(1, 6):
        for r in read_rows(directory / f'score_{grade}.csv', CASES):
            s = scores[r['dialogue_id']]
            if s['scores']['overall'] != grade or s['source_uid'] != r['source_uid']:
                raise ValueError('Score/source identity mismatch')
            cases.append(r)
    ids = [r['dialogue_id'] for r in cases]
    if len(ids) != len(set(ids)) or set(ids) != set(scores):
        raise ValueError('Corpus and scores do not match')
    return sorted(cases, key=lambda r: r['dialogue_id']), scores


def messages(case, prompt):
    # No IDs, quality scores, source tiers or other quality hints reach the model.
    return [{'role': 'system', 'content': prompt},
            {'role': 'user', 'content': dump({'meta': case['meta'], 'dialogue': case['dialogue']})}]


def validate(label, case, topics):
    if not isinstance(label, dict) or set(label) != FIELDS:
        raise ValueError('Invalid label fields')
    if label['topic'] not in topics or label['status'] not in STATUSES:
        raise ValueError('Invalid topic/status')
    if not isinstance(label['disease'], str) or not 1 <= len(label['disease']) <= 50:
        raise ValueError('Invalid disease name')
    secondary = label['secondary']
    if (not isinstance(secondary, list) or len(secondary) > 2
            or any(not isinstance(x, str) or x not in topics for x in secondary)
            or len(set(secondary)) != len(secondary) or label['topic'] in secondary):
        raise ValueError('Invalid secondary topics')
    evidence = label['evidence']
    if (not isinstance(evidence, str) or not 1 <= len(evidence) <= 80
            or not any(evidence in t['text'] for t in case['dialogue'])):
        raise ValueError('Evidence must be an exact dialogue substring')
    if (label['topic'] == '非医疗事务') != (label['status'] == 'nonclinical'):
        raise ValueError('Nonclinical topic/status mismatch')
    return label


def body(config, case, prompt, topics):
    props = {'topic': {'type': 'string', 'enum': list(topics)},
             'disease': {'type': 'string', 'minLength': 1, 'maxLength': 50},
             'status': {'type': 'string', 'enum': list(STATUSES)},
             'secondary': {'type': 'array', 'items': {'type': 'string', 'enum': list(topics)}, 'maxItems': 2},
             'evidence': {'type': 'string', 'minLength': 1, 'maxLength': 80}}
    return {'model': config['served_model_name'], 'messages': messages(case, prompt),
            'temperature': config['temperature'], 'top_p': config['top_p'], 'top_k': config['top_k'],
            'seed': config['seed'], 'max_tokens': config['max_tokens'],
            'reasoning_effort': config['reasoning_effort'],
            'thinking_token_budget': config['thinking_token_budget'], 'include_reasoning': True,
            'chat_template_kwargs': {'enable_thinking': True, 'preserve_thinking': False},
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'disease_annotation', 'strict': True,
                'schema': {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}}}}


def classify(config, case, prompt, topics, stop, post=api):
    row = {'dialogue_id': case['dialogue_id'], 'source_uid': case['source_uid'], 'status': 'error', 'content': None}
    for attempt in range(config['max_retries'] + 1):
        try:
            request = body(config, case, prompt, topics)
            request['seed'] += attempt
            result = post(config, '/v1/chat/completions', request)['choices'][0]
            row['content'] = result['message'].get('content')
            if result['finish_reason'] != 'stop' or not isinstance(row['content'], str) or not row['content'].strip():
                raise ValueError('Unfinished or empty final content')
            validate(json.loads(row['content']), case, topics)
            row['status'] = 'ok'; row.pop('error', None)
            return row
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'[:350]
        if attempt < config['max_retries'] and not stop.is_set():
            stop.wait(min(2 ** attempt, 4))
        else:
            break
    return row


def recover(path, by_id, topics):
    rows = {}
    if not path.exists():
        return rows
    with path.open('rb+') as stream:
        while True:
            offset = stream.tell(); line = stream.readline()
            if not line:
                break
            try:
                r = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if line.endswith(b'\n'):
                    raise ValueError(f'Corrupt checkpoint at {offset}')
                stream.truncate(offset); break
            case = by_id[r['dialogue_id']]
            if r['source_uid'] != case['source_uid'] or r['status'] not in ('ok', 'error'):
                raise ValueError('Checkpoint identity/status mismatch')
            if r['status'] == 'ok':
                validate(json.loads(r['content']), case, topics)
            rows[r['dialogue_id']] = r
            if not line.endswith(b'\n'):
                stream.seek(0, os.SEEK_END); stream.write(b'\n')
        stream.flush(); os.fsync(stream.fileno())
    return rows


def aggregate(cases, scores, outcomes, topics):
    counts = {name: Counter() for name in ('system', 'topic', 'disease_name', 'status', 'secondary_topic')}
    totals = Counter(); done = Counter(); grade_scores = {g: Counter() for g in range(1, 6)}
    for c in cases:
        g = scores[c['dialogue_id']]['scores']['overall']; totals[g] += 1
        row = outcomes.get(c['dialogue_id'], {})
        if row.get('status') != 'ok':
            continue
        label = json.loads(row['content']); done[g] += 1
        for key, value in scores[c['dialogue_id']]['scores'].items():
            grade_scores[g][key] += value
        for name, value in [('system', topics[label['topic']]), ('topic', label['topic']),
                            ('disease_name', label['disease']), ('status', label['status'])]:
            counts[name][value, g] += 1
        for value in label['secondary']:
            counts['secondary_topic'][value, g] += 1
    tables = {}
    for name, counter in counts.items():
        labels = sorted({v for v, g in counter}, key=lambda v: (-sum(counter[v, g] for g in range(1, 6)), v))
        tables[name] = [{'label': v, 'total': sum(counter[v, g] for g in range(1, 6)),
                        'by_score': {str(g): {'n': counter[v, g],
                            'pct_within_score': round(counter[v, g] / done[g] * 100, 3) if done[g] else None}
                            for g in range(1, 6)}} for v in labels]
    return {'total': len(cases), 'annotated': sum(done.values()),
            'coverage_by_score': {str(g): {'total': totals[g], 'annotated': done[g],
                'mean_quality_items': {k: round(v / done[g], 3) for k, v in grade_scores[g].items()} if done[g] else {}}
                for g in range(1, 6)}, 'tables': tables}


def write_exports(directory, cases, scores, outcomes, topics):
    # Compact retries to one final model output per case on clean exit/pause.
    with (directory / 'model_outputs.jsonl.tmp').open('w') as f:
        for case in cases:
            if case['dialogue_id'] in outcomes:
                f.write(dump(outcomes[case['dialogue_id']]) + '\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(directory / 'model_outputs.jsonl.tmp', directory / 'model_outputs.jsonl')
    with (directory / 'labels.jsonl.tmp').open('w') as f:
        for case in cases:
            r = outcomes.get(case['dialogue_id'], {})
            if r.get('status') == 'ok':
                label = json.loads(r['content'])
                f.write(dump({'dialogue_id': case['dialogue_id'], 'source_uid': case['source_uid'],
                    'overall': scores[case['dialogue_id']]['scores']['overall'],
                    'system': topics[label['topic']], **label}) + '\n')
    os.replace(directory / 'labels.jsonl.tmp', directory / 'labels.jsonl')
    summary = aggregate(cases, scores, outcomes, topics)
    atomic_json(directory / 'distribution.json', summary)
    lines = ['# 各质量分数的病种主题分布', '', f'已标注 {summary["annotated"]}/{summary["total"]} 条。', '',
             '每条按主要咨询主题计一次；百分比分母为该分数已成功标注的数量。5分无样本时显示“—”。',
             '病种主题包含科普咨询，不代表患者确诊；确诊/疑似/仅症状等由status单独区分。',
             '具体病名为模型提取名称，未经过医学编码统一；跨档比较以固定topic和system为准。',
             'secondary为附加主题，不与主主题相加作为病例总数。', '']
    for kind, title in [('system', '疾病系统'), ('topic', '固定病种类别'), ('status', '病例状态')]:
        lines += [f'## {title}', '', '| 类别 | 总计 | 1分 | 2分 | 3分 | 4分 | 5分 |', '|---|---:|---:|---:|---:|---:|---:|']
        for row in summary['tables'][kind]:
            cells = [row['label'], str(row['total'])]
            for g in range(1, 6):
                v = row['by_score'][str(g)]
                cells.append(f'{v["n"]} ({v["pct_within_score"]:.1f}%)' if v['pct_within_score'] is not None else '—')
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')
    for g in range(1, 6):
        count = summary['coverage_by_score'][str(g)]['annotated']
        lines += [f'## {g}分概况', '', f'成功标注：{count}条。', '']
        if count:
            clinical = sum(r['by_score'][str(g)]['n'] for r in summary['tables']['status'] if r['label'] in ('established', 'suspected'))
            diversity = sum(r['by_score'][str(g)]['n'] > 0 for r in summary['tables']['topic'])
            lines += [f'已有诊断或疑似病例：{clinical}条（{clinical/count*100:.1f}%）；覆盖固定病种类别{diversity}种。', '', '主要病种类别：', '']
        top = sorted(summary['tables']['topic'], key=lambda r: -r['by_score'][str(g)]['n'])[:10]
        for row in top:
            v = row['by_score'][str(g)]
            if v['n']:
                lines.append(f'- {row["label"]}：{v["n"]}条（{v["pct_within_score"]:.1f}%）')
        lines.append('')
        names = sorted(summary['tables']['disease_name'], key=lambda r: -r['by_score'][str(g)]['n'])[:10]
        if count:
            lines += ['常见提取病名/症状（名称尚未统一，包含一般知识咨询）：', '']
            for row in names:
                n = row['by_score'][str(g)]['n']
                if n:
                    lines.append(f'- {row["label"]}：{n}条')
            lines.append('')
    temp = directory / 'report.md.tmp'; temp.write_text('\n'.join(lines)); os.replace(temp, directory / 'report.md')
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=HERE / 'disease_config.json')
    parser.add_argument('--pilot', action='store_true', help='20 stratified cases, separate checkpoint')
    parser.add_argument('--prepare-only', action='store_true', help='Validate corpus/service and tokenize inputs without inference')
    args = parser.parse_args(); config = json.loads(args.config.read_text())
    if config['thinking_token_budget'] + 400 > config['max_tokens'] or config['input_limit'] + config['max_tokens'] > config['context_length']:
        raise ValueError('Insufficient final-output/context budget')
    taxonomy = json.loads((HERE / 'disease_taxonomy.json').read_text())
    topics = {topic: system for system, ts in taxonomy.items() for topic in ts}
    if len(topics) != sum(map(len, taxonomy.values())):
        raise ValueError('Duplicate taxonomy label')
    prompt = (HERE / 'disease_prompt.txt').read_text() + '\n'.join(f'{s}：' + '、'.join(ts) for s, ts in taxonomy.items())
    source = ROOT / config['input_dir']; cases, scores = load_inputs(source)
    if args.pilot:
        selected = []
        for g in range(1, 6):
            pool = [c for c in cases if scores[c['dialogue_id']]['scores']['overall'] == g]
            selected.extend(random.Random(config['seed'] + g).sample(pool, min(5, len(pool))))
        cases = sorted(selected, key=lambda c: c['dialogue_id'])
    directory = ROOT / (config['output_dir'] + ('_pilot' if args.pilot else ''))
    signature = hashlib.sha256(dump({'config': config, 'pilot': args.pilot,
        'assets': {n: sha(HERE / n) for n in ['disease.py', 'disease_taxonomy.json', 'disease_prompt.txt']},
        'inputs': {path.name: sha(path) for path in (input_path(source / n)
                   for n in [SCORES_FILE] + [f'score_{g}.csv' for g in range(1, 6)])},
        'model_config': sha(Path(config['model_path']) / 'config.json')}).encode()).hexdigest()
    with directory_lock(directory):
        path = directory / 'manifest.json'
        manifest = json.loads(path.read_text()) if path.exists() else {'signature': signature, 'config': config, 'total': len(cases)}
        if manifest['signature'] != signature:
            raise ValueError('Inputs/config/code changed; use a new output directory')
        by_id = {c['dialogue_id']: c for c in cases}
        outcomes = recover(directory / 'model_outputs.jsonl', by_id, topics)
        models = api(config, '/v1/models')['data']
        if not any(m['id'] == config['served_model_name'] and Path(m['root']).resolve() == Path(config['model_path']).resolve()
                   and m['max_model_len'] >= config['context_length'] for m in models):
            raise ValueError('API model/root/context mismatch')
        if 'max_input_tokens' not in manifest:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(config['model_path'], local_files_only=True)
            template = (HERE / 'chat_template.jinja').read_text()
            maximum = max(len(tokenizer.apply_chat_template(messages(c, prompt), chat_template=template, tokenize=True, return_dict=True,
                add_generation_prompt=True, enable_thinking=True, preserve_thinking=False,
                reasoning_effort=config['reasoning_effort'])['input_ids']) for c in cases)
            if maximum > config['input_limit']:
                raise ValueError('Input too long; no truncation performed')
            manifest['max_input_tokens'] = maximum
        if args.prepare_only:
            manifest.update(status='prepared', completed=sum(r['status'] == 'ok' for r in outcomes.values()),
                            failed=sum(r['status'] == 'error' for r in outcomes.values()),
                            pending=len(cases)-len(outcomes), pid=None)
            atomic_json(path, manifest)
            print(dump({k: manifest[k] for k in ['status', 'total', 'completed', 'failed', 'pending', 'max_input_tokens']}), flush=True)
            return
        stop = threading.Event()
        for sig in [signal.SIGINT, signal.SIGTERM]:
            signal.signal(sig, lambda *_: stop.set())
        def snapshot(status):
            success = sum(r['status'] == 'ok' for r in outcomes.values())
            errors = sum(r['status'] == 'error' for r in outcomes.values())
            manifest.update(status=status, completed=success, failed=errors, pending=len(cases)-success-errors,
                            pid=os.getpid() if status == 'running' else None, updated_at=time.time())
            atomic_json(path, manifest)
        snapshot('running')
        print(dump({'status': 'running', 'total': len(cases), 'already_valid': manifest['completed'],
                    'max_input_tokens': manifest['max_input_tokens'], 'topics': len(topics)}), flush=True)
        pending = iter(c for c in cases if outcomes.get(c['dialogue_id'], {}).get('status') != 'ok')
        consecutive = 0; fatal = None; handled = 0
        try:
            with (directory / 'model_outputs.jsonl').open('a') as journal, ThreadPoolExecutor(max_workers=config['concurrency']) as pool:
                futures = {}
                def submit():
                    if not stop.is_set():
                        c = next(pending, None)
                        if c is not None:
                            futures[pool.submit(classify, config, c, prompt, topics, stop)] = c
                for _ in range(config['concurrency']):
                    submit()
                while futures:
                    ready, _ = wait(futures, timeout=1, return_when=FIRST_COMPLETED)
                    for future in ready:
                        c = futures.pop(future); row = future.result(); outcomes[c['dialogue_id']] = row
                        journal.write(dump(row) + '\n'); journal.flush(); os.fsync(journal.fileno())
                        handled += 1; consecutive = consecutive + 1 if row['status'] == 'error' else 0
                        if consecutive >= 8:
                            fatal = 'Eight consecutive failures'; stop.set()
                        if handled % 100 == 0 or row['status'] == 'error':
                            snapshot('running')
                            print(dump({k: manifest[k] for k in ['completed', 'failed', 'pending']}), flush=True)
                        submit()
        except Exception as exc:
            fatal = f'{type(exc).__name__}: {exc}'[:350]
        finally:
            write_exports(directory, cases, scores, outcomes, topics)
            complete = len(outcomes) == len(cases) and all(r['status'] == 'ok' for r in outcomes.values())
            if fatal:
                manifest['error'] = fatal
            else:
                manifest.pop('error', None)
            snapshot('complete' if complete else ('error' if fatal else 'incomplete'))
        print(dump({k: manifest[k] for k in ['status', 'completed', 'failed', 'pending']}), flush=True)
        if not complete:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
