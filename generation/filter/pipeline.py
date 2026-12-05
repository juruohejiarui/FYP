"""One model pass; final content is the only persisted model response."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import threading
import time
import urllib.error
import urllib.request

from tqdm import tqdm

from ..score_csv import CASES, DETAIL, SCORES, SCORE_KEYS, ScoreWriter, input_path, read_rows
from ..scoring_progress import scoring_progress

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEYS = SCORE_KEYS
DETAIL_FILE = 'model_outputs.csv'
SCORES_FILE = 'scores.csv'
EXPORTS = {DETAIL_FILE: DETAIL, SCORES_FILE: SCORES, **{f'score_{i}.csv': CASES for i in range(1, 6)}}


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


@contextmanager
def directory_lock(path):
    path.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another filter process owns this output directory') from exc
        yield
    finally:
        os.close(fd)


def load_config(path):
    config = json.loads(Path(path).read_text())
    if config['thinking_token_budget'] + 256 > config['max_tokens']:
        raise ValueError('Reserve at least 256 final-output tokens')
    if config['input_limit'] + config['max_tokens'] > config['context_length']:
        raise ValueError('Input and output limits exceed context')
    if not 1 <= config['concurrency'] <= 8:
        raise ValueError('Validated concurrency range is 1–8')
    return config


def corpus(paths):
    cases, origins, seen = [], [], {}
    total = 0
    for path in paths:
        with Path(path).open(encoding='utf-8') as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue
                r = json.loads(line); total += 1
                turns = r['raw_turns']
                if not turns or not isinstance(r.get('meta', {}), dict):
                    raise ValueError(f'Invalid record at {path}:{line_number}')
                dialogue = []
                for t in turns:
                    if not isinstance(t.get('text'), str) or not isinstance(t.get('speaker'), str) or not t['speaker']:
                        raise ValueError(f'Invalid turn at {path}:{line_number}')
                    dialogue.append({'speaker': t['speaker'], 'text': t['text']})
                if not any(t['text'].strip() for t in dialogue):
                    raise ValueError(f'Empty conversation at {path}:{line_number}')
                uid = r['source_uid']
                if not isinstance(uid, str) or not uid:
                    raise ValueError('Missing source_uid')
                key = hashlib.sha256(dump([(t['speaker'], ''.join(t['text'].split())) for t in dialogue]).encode()).hexdigest()
                ref = {'source_uid': uid, 'original_dialogue_id': r.get('dialogue_id'), 'input_file': Path(path).name, 'line': line_number}
                if key in seen:
                    origins[seen[key]]['origins'].append(ref)
                    continue
                seen[key] = len(cases)
                new_id = len(cases) + 1
                cases.append({'dialogue_id': new_id, 'source': Path(r.get('source_file') or uid.rsplit(':', 1)[0]).stem,
                              'source_uid': uid, 'original_dialogue_id': r.get('dialogue_id'),
                              'meta': r.get('meta', {}), 'dialogue': dialogue})
                origins.append({'dialogue_id': new_id, 'origins': [ref]})
    return cases, origins, total


def messages(case, prompt, examples):
    result = [{'role': 'system', 'content': prompt}]
    for example in examples:
        result.extend([{'role': 'user', 'content': example['input']},
                       {'role': 'assistant', 'content': json.dumps(example['scores'], ensure_ascii=False)}])
    payload = {'meta': case['meta'], 'dialogue': case['dialogue']}
    result.append({'role': 'user', 'content': '请评审下面完整原始对话：\n' + dump(payload)})
    return result


def validate_scores(content):
    obj = json.loads(content)
    if not isinstance(obj, dict) or set(obj) != set(KEYS) or not all(type(v) is int and 1 <= v <= 5 for v in obj.values()):
        raise ValueError('Expected exactly seven integer scores in [1,5]')
    return obj


def request_body(config, case, prompt, examples):
    return {'model': config['served_model_name'], 'messages': messages(case, prompt, examples),
            'temperature': config['temperature'], 'top_p': config['top_p'], 'top_k': config['top_k'],
            'seed': config['seed'], 'max_tokens': config['max_tokens'], 'reasoning_effort': config['reasoning_effort'],
            # vLLM 0.29 starts JSON grammar inside the open thinking block when
            # include_reasoning=False. Keep normal parsing; never persist that field.
            'thinking_token_budget': config['thinking_token_budget'], 'include_reasoning': True,
            'chat_template_kwargs': {'enable_thinking': True, 'preserve_thinking': False},
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'dialogue_scores', 'strict': True,
                'schema': {'type': 'object', 'properties': {k: {'type': 'integer', 'enum': [1, 2, 3, 4, 5]} for k in KEYS},
                           'required': list(KEYS), 'additionalProperties': False}}}}


def api(config, route, body=None):
    headers = {'Content-Type': 'application/json'}
    if os.environ.get('FYP_FILTER_API_KEY'):
        headers['Authorization'] = 'Bearer ' + os.environ['FYP_FILTER_API_KEY']
    req = urllib.request.Request(config['base_url'].rstrip('/') + route,
                                 data=None if body is None else dump(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=config['timeout_seconds']) as f:
        return json.load(f)


def grade(config, case, prompt, examples, stop, post=api):
    row = {'dialogue_id': case['dialogue_id'], 'source_uid': case['source_uid'], 'status': 'error', 'content': None}
    for attempt in range(config['max_retries'] + 1):
        try:
            body = request_body(config, case, prompt, examples)
            # A fresh, deterministic seed avoids repeating a malformed generation.
            body['seed'] = (config['seed'] + attempt) % (2 ** 32)
            row['content'] = None
            raw = post(config, '/v1/chat/completions', body)
            choice = raw['choices'][0]
            row['content'] = choice['message'].get('content')
            if choice['finish_reason'] != 'stop':
                raise ValueError('Unfinished model response')
            if not isinstance(row['content'], str) or not row['content'].strip():
                raise ValueError('Empty final content')
            validate_scores(row['content'])
            row['status'] = 'ok'
            row.pop('error', None)
            return row
        except urllib.error.HTTPError as exc:
            row['error'] = f'HTTP {exc.code}'
            if 400 <= exc.code < 500 and exc.code not in (408, 429):
                row['_fatal'] = True
                return row
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'[:500]
        if attempt < config['max_retries'] and not stop.is_set():
            if stop.wait(min(2 ** (attempt + 1), 8)):
                break
        else:
            break
    return row


def recover(path, cases):
    result = {}
    path = input_path(path)
    if not path.exists():
        return result
    by_id = {c['dialogue_id']: c for c in cases}
    for row in read_rows(path, DETAIL, repair=True):
        if row['dialogue_id'] not in by_id or row['source_uid'] != by_id[row['dialogue_id']]['source_uid']:
            raise ValueError('Checkpoint identity mismatch')
        if row['status'] not in ('ok', 'error'):
            raise ValueError('Invalid checkpoint status')
        if row['status'] == 'ok':
            scores = validate_scores(row['content'])
            if path.suffix == '.csv' and row.pop('scores', None) != scores:
                raise ValueError('Checkpoint scores do not match final content')
        result[row['dialogue_id']] = row
    return result


def score_row(row):
    return {'dialogue_id': row['dialogue_id'], 'source_uid': row['source_uid'], 'scores': validate_scores(row['content'])}


def write_outcome(writers, case, row):
    record = score_row(row) if row['status'] == 'ok' else None
    writers[DETAIL_FILE].write({**row, **({'scores': record['scores']} if record else {})})
    if record:
        value = record['scores']['overall']
        writers[SCORES_FILE].write(record)
        writers[f'score_{value}.csv'].write(case)
    return record


def export(directory, cases, outcomes):
    counts = {str(i): 0 for i in range(1, 6)}
    with ExitStack() as stack:
        streams = {name: stack.enter_context((directory / (name + '.tmp')).open('w', encoding='utf-8', newline=''))
                   for name in EXPORTS}
        writers = {name: ScoreWriter(stream, EXPORTS[name]) for name, stream in streams.items()}
        for case in cases:
            row = outcomes.get(case['dialogue_id'])
            if row is not None:
                scored = write_outcome(writers, case, row)
                if scored:
                    counts[str(scored['scores']['overall'])] += 1
        for stream in streams.values():
            stream.flush()
            os.fsync(stream.fileno())
    for name in EXPORTS:
        os.replace(directory / (name + '.tmp'), directory / name)
    return counts


def prepare(config, check_tokens=True):
    paths = [ROOT / x for x in config['inputs']]
    cases, origins, total = corpus(paths)
    prompt = (HERE / 'prompt.txt').read_text()
    examples = json.loads((HERE / 'fewshot.json').read_text())
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    assets = {name: sha(HERE / name) for name in ['prompt.txt', 'fewshot.json', 'chat_template.jinja']}
    model = Path(config['model_path'])
    model_hashes = {name: sha(model / name) for name in ['config.json', 'model.safetensors.index.json', 'tokenizer.json']}
    signature = hashlib.sha256(dump({'config': config, 'inputs': hashes, 'assets': assets, 'model': model_hashes}).encode()).hexdigest()
    directory = ROOT / config['output_dir']; directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['signature'] != signature:
            raise ValueError('Input/config/prompt/model changed; use a new output directory')
    else:
        if any(directory.iterdir()):
            raise ValueError('Output directory contains files but no manifest')
        manifest = {'signature': signature, 'config': config, 'input_hashes': hashes, 'asset_hashes': assets,
                    'model_hashes': model_hashes, 'input_count': total, 'unique_count': len(cases),
                    'duplicate_count': total - len(cases), 'id_map': origins, 'status': 'prepared'}
    if check_tokens and 'max_input_tokens' not in manifest:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        template = (HERE / 'chat_template.jinja').read_text()
        maximum = 0
        for case in tqdm(cases, desc='检查输入长度', ascii=True):
            encoded = tokenizer.apply_chat_template(messages(case, prompt, examples), chat_template=template,
                tokenize=True, return_dict=True, add_generation_prompt=True, enable_thinking=True,
                preserve_thinking=False, reasoning_effort=config['reasoning_effort'])
            maximum = max(maximum, len(encoded['input_ids']))
        if maximum > config['input_limit']:
            raise ValueError(f'Input {maximum} exceeds {config["input_limit"]}; no truncation performed')
        manifest['max_input_tokens'] = maximum
    atomic_json(manifest_path, manifest)
    return directory, cases, prompt, examples, manifest


def execute(config, directory, cases, prompt, examples, manifest, grader=grade, stop=None):
    stop = stop or threading.Event()
    outcomes = recover(directory / DETAIL_FILE, cases)
    export(directory, cases, outcomes)
    pending_cases = iter(c for c in cases if outcomes.get(c['dialogue_id'], {}).get('status') != 'ok')
    def snapshot(status):
        success = sum(r['status'] == 'ok' for r in outcomes.values())
        failed = sum(r['status'] == 'error' for r in outcomes.values())
        manifest.update(status=status, completed=success, failed=failed, pending=len(cases)-success-failed,
                        pid=os.getpid() if status == 'running' else None)
        if status in ('running', 'complete'):
            manifest.pop('error', None)
        atomic_json(directory / 'manifest.json', manifest)
    snapshot('running')
    fatal = None
    handled = 0
    consecutive_errors = 0
    try:
        with ExitStack() as stack:
            files = {name: stack.enter_context((directory / name).open('a', encoding='utf-8', newline=''))
                     for name in EXPORTS}
            writers = {name: ScoreWriter(stream, EXPORTS[name]) for name, stream in files.items()}
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=config['concurrency']))
            completed = sum(row['status'] == 'ok' for row in outcomes.values())
            progress, record = stack.enter_context(scoring_progress(
                directory / 'tensorboard', total=len(cases), initial=completed))
            futures = {}
            def submit():
                if stop.is_set():
                    return
                case = next(pending_cases, None)
                if case is not None:
                    futures[pool.submit(grader, config, case, prompt, examples, stop)] = case
            for _ in range(config['concurrency']):
                submit()
            while futures:
                ready, _ = wait(futures, timeout=1, return_when=FIRST_COMPLETED)
                for future in ready:
                    case = futures.pop(future)
                    try:
                        row = future.result()
                    except Exception as exc:
                        row = {'dialogue_id': case['dialogue_id'], 'source_uid': case['source_uid'], 'status': 'error', 'content': None, 'error': str(exc)[:500], '_fatal': True}
                    is_fatal = row.pop('_fatal', False)
                    handled += 1
                    consecutive_errors = consecutive_errors + 1 if row['status'] == 'error' else 0
                    if consecutive_errors >= 8:
                        is_fatal = True
                        row['error'] = 'Eight consecutive failed cases; stopped to prevent a corpus-wide failure. ' + row.get('error', '')
                    outcomes[case['dialogue_id']] = row
                    scored = write_outcome(writers, case, row)
                    files[DETAIL_FILE].flush()
                    os.fsync(files[DETAIL_FILE].fileno())
                    if scored:
                        value = scored['scores']['overall']
                        files[SCORES_FILE].flush()
                        files[f'score_{value}.csv'].flush()
                    record({**row, **(scored or {})})
                    if is_fatal:
                        fatal = row.get('error', 'API configuration failure'); stop.set()
                    if handled % 100 == 0 or row['status'] == 'error':
                        snapshot('running')
                        progress.set_postfix(failed=manifest['failed'])
                    submit()
    finally:
        manifest['score_counts'] = export(directory, cases, outcomes)
        complete = len(outcomes) == len(cases) and all(r['status'] == 'ok' for r in outcomes.values())
        snapshot('complete' if complete else ('error' if fatal else 'incomplete'))
    print(f'status={manifest["status"]} completed={manifest["completed"]}/{len(cases)} failed={manifest["failed"]}', flush=True)
    if fatal:
        raise RuntimeError(fatal)
    return manifest['status'] == 'complete'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=HERE / 'config.json')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(); config = load_config(args.config)
    directory = ROOT / config['output_dir']
    with directory_lock(directory):
        directory, cases, prompt, examples, manifest = prepare(config)
        if args.prepare_only:
            state = recover(directory / DETAIL_FILE, cases)
            manifest['score_counts'] = export(directory, cases, state)
            atomic_json(directory / 'manifest.json', manifest)
            print(dump({'status': manifest['status'], 'input_count': manifest['input_count'], 'unique_count': len(cases), 'duplicate_count': manifest['duplicate_count'], 'max_input_tokens': manifest.get('max_input_tokens'), 'output_dir': str(directory)}), flush=True)
            return
        try:
            models = api(config, '/v1/models')['data']
            if not any(m['id'] == config['served_model_name'] and Path(m['root']).resolve() == Path(config['model_path']).resolve() and m['max_model_len'] >= config['context_length'] for m in models):
                raise RuntimeError('API model/root/context does not match config')
            stop = threading.Event()
            for signum in [signal.SIGINT, signal.SIGTERM]:
                signal.signal(signum, lambda *_: stop.set())
            if not execute(config, directory, cases, prompt, examples, manifest, stop=stop):
                raise SystemExit(1)
        except Exception as exc:
            manifest.update(status='error', pid=None, error=str(exc)[:500])
            atomic_json(directory / 'manifest.json', manifest)
            raise


if __name__ == '__main__':
    main()
