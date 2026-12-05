"""Stdlib-only scorer. Run on DGX; reasoning is never written to score files."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

# Preserve direct script execution from the experiment directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from generation.score_csv import TRIALS, TRIAL_SCORES, ScoreWriter, input_path, read_rows, write_rows
from generation.scoring_progress import scoring_progress

ROOT = Path(__file__).resolve().parent
KEYS = ['overall', 'information', 'disease_specificity', 'clarity', 'completeness', 'interaction', 'standalone']

def payload_record(r):
    # Never expose historical tier, score, heuristic labels or noisy action annotations.
    return {'meta': r.get('meta', {}), 'dialogue': [{'speaker': t['speaker'], 'text': t['text']} for t in r['raw_turns']]}

def post(base, route, body):
    req = urllib.request.Request(base + route, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=600) as f:
        return json.load(f)

def messages(r, fewshot=False):
    m = [{'role': 'system', 'content': (ROOT / 'prompt.txt').read_text()}]
    if fewshot:
        # Constructed anchors, distinct from the ten real evaluation cases.
        anchors = [
            ('患者：医生，上次那个片子呢？\n医生：和之前一样，继续。\n患者：哦。', [1, 1, 1, 1, 1, 2, 1]),
            ('患者：右手腕拇指侧疼两周，抱孩子用力时更疼，没有受伤。\n医生：肿吗？手指活动卡住吗？\n患者：不肿，也不卡，就是用力疼，没用过药。\n医生：考虑腱鞘炎可能，先减少反复用力，可以局部理疗；持续不缓解到骨科检查。\n患者：明白，谢谢。', [4, 4, 4, 5, 4, 4, 5]),
        ]
        for text, values in anchors:
            m += [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': json.dumps(dict(zip(KEYS, values)), ensure_ascii=False)}]
    m.append({'role': 'user', 'content': '请评审下面完整原始对话：\n' + json.dumps(payload_record(r), ensure_ascii=False, separators=(',', ':'))})
    return m

def score(base, r, mode, fewshot=False, repeat=0, structured=True):
    thinking = mode != 'off'
    budget = {'off': 0, 'low256': 256, 'low512': 512, 'low1024': 1024, 'medium1024': 1024}[mode]
    body = {'model': 'qwen3.8-27b', 'messages': messages(r, fewshot),
            'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'seed': 42 + repeat,
            'max_tokens': budget + 256,
            'chat_template_kwargs': {'enable_thinking': thinking, 'preserve_thinking': False}}
    if thinking:
        body.update(reasoning_effort='medium' if mode.startswith('medium') else 'low', thinking_token_budget=budget)
    if structured:
        body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'dialogue_scores', 'strict': True,
            'schema': {'type': 'object', 'properties': {k: {'type': 'integer', 'enum': [1,2,3,4,5]} for k in KEYS},
                       'required': KEYS, 'additionalProperties': False}}}
    result = {'source_uid': r['source_uid'], 'mode': mode, 'fewshot': fewshot, 'repeat': repeat, 'structured': structured}
    started = time.monotonic()
    try:
        tokenized = post(base, '/tokenize', {'model': body['model'], 'messages': body['messages'], 'add_generation_prompt': True,
                         'chat_template_kwargs': dict(body['chat_template_kwargs'], reasoning_effort=body.get('reasoning_effort', 'low'))})
        result['input_tokens'] = tokenized['count']
        if result['input_tokens'] > 28672:
            raise ValueError('Input exceeds 28672 tokens: route separately; never silently truncate')
        raw = post(base, '/v1/chat/completions', body)
        choice = raw['choices'][0]
        content = choice['message'].get('content') or ''
        result.update(seconds=round(time.monotonic()-started, 3), usage=raw.get('usage'), finish_reason=choice['finish_reason'], content=content)
        # Do not confuse a reasoning-only / truncated completion with a successful score.
        obj = json.loads(content)
        if choice['finish_reason'] != 'stop' or set(obj) != set(KEYS) or not all(type(v) is int and 1 <= v <= 5 for v in obj.values()):
            raise ValueError('Invalid score keys/range or unfinished completion')
        result['scores'] = obj
        reason = choice['message'].get('reasoning') or choice['message'].get('reasoning_content') or ''
        result['reasoning_chars'] = len(reason)
        if reason:
            result['reasoning_tokens_measured'] = post(base, '/tokenize', {'model': 'qwen3.8-27b', 'prompt': reason, 'add_special_tokens': False})['count']
    except Exception as exc:
        result['error'] = str(exc)
        result['seconds'] = round(time.monotonic()-started, 3)
    return result

def score_columns(row):
    fields = ('source_uid', 'mode', 'fewshot', 'budget', 'repeat', 'scores')
    return {key: row[key] for key in fields if key in row}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='http://127.0.0.1:19198')
    p.add_argument('--input', type=Path, default=ROOT/'samples_10.jsonl')
    p.add_argument('--output', type=Path, default=ROOT/'pilot_results.csv')
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--mode', choices=['off', 'low256', 'low512', 'low1024', 'medium1024'], default='off')
    p.add_argument('--fewshot', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    a.output = a.output.with_suffix('.csv')
    rows = [json.loads(x) for x in a.input.read_text().splitlines() if x.strip()]
    jobs = [(r, mode, False, 0) for mode in ['off', 'low256', 'low512'] for r in rows] if a.pilot else [(r, a.mode, a.fewshot, 0) for r in rows]
    if a.pilot:
        # Low, high, ambiguous and unfinished cases; identical prompts for effort comparison.
        jobs += [(rows[i], 'medium1024', False, 0) for i in [1, 4, 5, 8]]
        jobs += [(rows[i], 'low512', True, 0) for i in [1, 4, 5, 8]]
        jobs += [(rows[i], 'low512', False, 1) for i in [1, 4, 5, 8]]
    previous = []
    if input_path(a.output).exists():
        previous = list(read_rows(a.output, TRIALS, repair=True))
    done = {(r['source_uid'], r['mode'], r['fewshot'], r['repeat']) for r in previous if 'scores' in r and 'error' not in r}
    jobs = [j for j in jobs if (j[0]['source_uid'], *j[1:]) not in done]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    scores_path = a.output.with_suffix('.scores.csv')
    if not a.output.exists():
        write_rows(a.output, TRIALS, previous)
    write_rows(scores_path, TRIAL_SCORES, (score_columns(row) for row in previous
               if 'scores' in row and 'error' not in row))
    with (a.output.open('a', encoding='utf-8', newline='') as f,
          scores_path.open('a', encoding='utf-8', newline='') as sf,
          concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool,
          scoring_progress(a.output.parent / 'tensorboard' / a.output.stem,
                           total=len(done) + len(jobs), initial=len(done)) as (_, record)):
        details = ScoreWriter(f, TRIALS)
        scores = ScoreWriter(sf, TRIAL_SCORES)
        futures = [pool.submit(score, a.base, *job, structured=not a.pilot) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            details.write(result)
            f.flush()
            if 'scores' in result and 'error' not in result:
                scores.write(score_columns(result))
                sf.flush()
            record(result)
            print(json.dumps({k:v for k,v in result.items() if k not in ['content','usage']}, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
