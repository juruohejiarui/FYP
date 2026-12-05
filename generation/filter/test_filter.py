import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from . import pipeline as f
from ..score_csv import CASES, DETAIL, SCORES, read_rows


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def make_cases(self):
        def record(uid, text):
            return {'source_uid': uid, 'dialogue_id': 7, 'source_file': uid.split(':')[0] + '.json',
                    'meta': {'age': '20岁'}, 'raw_turns': [{'speaker': '患者', 'text': text}, {'speaker': '医生', 'text': '建议复诊。'}]}
        first = [record('file-a:7', '头疼  三天'), record('file-b:7', '腹痛一天')]
        second = [record('file-c:7', '头疼三天')]
        paths = []
        for name, rows in [('a', first), ('b', second)]:
            path = self.dir / (name + '.jsonl'); paths.append(path)
            path.write_text(''.join(f.dump(r) + '\n' for r in rows))
        return f.corpus(paths)

    def test_duplicate_old_ids_and_text_dedup(self):
        cases, origins, total = self.make_cases()
        self.assertEqual((total, len(cases)), (3, 2))
        self.assertEqual([c['dialogue_id'] for c in cases], [1, 2])
        self.assertEqual([c['original_dialogue_id'] for c in cases], [7, 7])
        self.assertEqual(len(origins[0]['origins']), 2)
        self.assertEqual(cases[0]['dialogue'][0]['text'], '头疼  三天')

    def test_format_rejects_boolean_missing_key_and_range(self):
        for bad in [dict.fromkeys(f.KEYS, True), {'overall': 4}, dict.fromkeys(f.KEYS, 6)]:
            with self.assertRaises(ValueError):f.validate_scores(f.dump(bad))

    def test_tail_recovery_and_identity_guard(self):
        cases, _, _ = self.make_cases(); path = self.dir / 'model_outputs.jsonl'
        row = {'dialogue_id': 1, 'source_uid': cases[0]['source_uid'], 'status': 'ok', 'content': f.dump(dict.fromkeys(f.KEYS, 4))}
        path.write_bytes((f.dump(row) + '\n{"broken":').encode())
        self.assertEqual(list(f.recover(path, cases)), [1])
        self.assertTrue(path.read_bytes().endswith(b'\n'))
        row['source_uid'] = 'wrong'; path.write_text(f.dump(row) + '\n')
        with self.assertRaises(ValueError):f.recover(path, cases)

    def test_csv_recovers_partial_checkpoint_and_preserves_multiline_fields(self):
        cases = self.make_cases()[0][:1]
        cases[0]['source_uid'] = '首行,中文\n"末行"'
        scores = dict.fromkeys(f.KEYS, 4)
        content = json.dumps(scores, ensure_ascii=False, indent=2)
        row = {'dialogue_id': 1, 'source_uid': cases[0]['source_uid'], 'status': 'ok', 'content': content}
        f.export(self.dir, cases, {1: row})
        checkpoint = self.dir / f.DETAIL_FILE
        original = checkpoint.read_bytes()
        checkpoint.write_bytes(original + b'1,"unterminated')
        self.assertEqual(f.recover(checkpoint, cases), {1: row})
        self.assertEqual(checkpoint.read_bytes(), original)
        self.assertEqual(list(read_rows(self.dir / f.DETAIL_FILE, DETAIL)), [{**row, 'scores': scores}])

    def test_resume_exports_keep_ids_text_and_no_reasoning(self):
        cases, _, _ = self.make_cases()
        done = {'dialogue_id': 1, 'source_uid': cases[0]['source_uid'], 'status': 'ok', 'content': f.dump(dict.fromkeys(f.KEYS, 5))}
        (self.dir / 'model_outputs.jsonl').write_text(f.dump(done) + '\n')
        called = []
        def grader(config, case, prompt, examples, stop):
            called.append(case['dialogue_id'])
            return {'dialogue_id': case['dialogue_id'], 'source_uid': case['source_uid'], 'status': 'ok', 'content': f.dump(dict.fromkeys(f.KEYS, 2))}
        config = {'concurrency': 2}
        self.assertTrue(f.execute(config, self.dir, cases, '', [], {}, grader))
        self.assertEqual(called, [2])
        exported = [next(read_rows(self.dir / f'score_{n}.csv', CASES)) for n in [5, 2]]
        self.assertEqual(exported, cases)
        self.assertEqual(len(list(read_rows(self.dir / 'scores.csv', SCORES))), 2)
        self.assertNotIn('reasoning', (self.dir / 'model_outputs.csv').read_text())
        self.assertTrue(f.execute(config, self.dir, cases, '', [], {}, grader))
        self.assertEqual(called, [2])

    def test_api_retry_drops_reasoning_usage_and_old_error(self):
        case = self.make_cases()[0][0]
        config = json.loads((f.HERE / 'config.json').read_text()); calls = []
        def post(config, route, body):
            calls.append(body)
            if len(calls) == 1:raise TimeoutError('temporary')
            return {'choices': [{'finish_reason': 'stop', 'message': {'content': f.dump(dict.fromkeys(f.KEYS, 3)), 'reasoning': 'PRIVATE_THINKING'}}], 'usage': {'tokens': 9}}
        row = f.grade(config, case, '', [], threading.Event(), post=post)
        self.assertEqual(row['status'], 'ok'); self.assertEqual(len(calls), 2)
        self.assertNotIn('PRIVATE_THINKING', f.dump(row)); self.assertNotIn('usage', row); self.assertNotIn('error', row)
        self.assertEqual(calls[0]['thinking_token_budget'], 1024)
        self.assertTrue(calls[0]['include_reasoning'])

    def test_empty_final_content_retries_with_fresh_seed_without_reasoning(self):
        case = self.make_cases()[0][0]
        config = json.loads((f.HERE / 'config.json').read_text()); calls = []
        def post(config, route, body):
            calls.append(body)
            content = None if len(calls) == 1 else f.dump(dict.fromkeys(f.KEYS, 4))
            return {'choices': [{'finish_reason': 'stop', 'message': {'content': content, 'reasoning': 'PRIVATE_THINKING'}}]}
        stop = threading.Event()
        with patch.object(stop, 'wait', return_value=False):
            row = f.grade(config, case, '', [], stop, post=post)
        self.assertEqual(len(calls), 2)
        self.assertEqual([c['seed'] for c in calls], [42, 43])
        self.assertEqual(row['status'], 'ok')
        self.assertNotIn('error', row)
        self.assertNotIn('_fatal', row)
        self.assertNotIn('PRIVATE_THINKING', f.dump(row))

    def test_persistent_empty_output_exhausts_retries_without_stopping_corpus(self):
        case = self.make_cases()[0][0]
        config = json.loads((f.HERE / 'config.json').read_text()); calls = []
        def post(config, route, body):
            calls.append(body)
            return {'choices': [{'finish_reason': 'stop', 'message': {'content': None, 'reasoning': 'PRIVATE_THINKING'}}]}
        stop = threading.Event()
        with patch.object(stop, 'wait', return_value=False):
            row = f.grade(config, case, '', [], stop, post=post)
        self.assertEqual([c['seed'] for c in calls], [42, 43, 44])
        self.assertEqual(row['status'], 'error')
        self.assertIn('Empty final content', row['error'])
        self.assertNotIn('_fatal', row)
        self.assertNotIn('PRIVATE_THINKING', f.dump(row))

    def test_isolated_empty_failure_does_not_block_following_case(self):
        cases, _, _ = self.make_cases(); called = []
        def grader(config, case, prompt, examples, stop):
            called.append(case['dialogue_id'])
            return {'dialogue_id': case['dialogue_id'], 'source_uid': case['source_uid'],
                    'status': 'error' if case['dialogue_id'] == 1 else 'ok',
                    'content': None if case['dialogue_id'] == 1 else f.dump(dict.fromkeys(f.KEYS, 4))}
        manifest = {'error': 'old fatal error'}
        self.assertFalse(f.execute({'concurrency': 1}, self.dir, cases, '', [], manifest, grader))
        self.assertEqual(called, [1, 2])
        self.assertNotIn('error', manifest)
        self.assertEqual(len(list(read_rows(self.dir / 'scores.csv', SCORES))), 1)

    def test_fatal_response_stops_scheduling_more_cases(self):
        cases, _, _ = self.make_cases(); calls = []
        def fatal(config, case, prompt, examples, stop):
            calls.append(case['dialogue_id'])
            return {'dialogue_id': case['dialogue_id'], 'source_uid': case['source_uid'], 'status': 'error', 'content': None, 'error': 'empty content', '_fatal': True}
        with self.assertRaises(RuntimeError):
            f.execute({'concurrency': 1}, self.dir, cases, '', [], {}, fatal)
        self.assertEqual(calls, [1])
        manifest = json.loads((self.dir / 'manifest.json').read_text())
        self.assertEqual(manifest['status'], 'error')
        self.assertEqual(manifest['pending'], 1)

    def test_screen_wrapper_is_not_mistaken_for_model_process(self):
        from .launch import is_vllm_server
        self.assertFalse(is_vllm_server(['SCREEN', '-dmS', 'qwen-filter-server', 'env', '/env/bin/vllm', 'serve', '/model']))
        self.assertTrue(is_vllm_server(['/env/bin/python', '/env/bin/vllm', 'serve', '/model']))

    def test_consecutive_failures_stop_before_entire_corpus(self):
        sample = self.make_cases()[0][0]
        cases = [dict(sample, dialogue_id=i, source_uid=f'source:{i}') for i in range(1, 13)]
        called = []
        def bad(config, case, prompt, examples, stop):
            called.append(case['dialogue_id'])
            return {'dialogue_id': case['dialogue_id'], 'source_uid': case['source_uid'], 'status': 'error', 'content': None, 'error': 'network failure'}
        with self.assertRaises(RuntimeError):f.execute({'concurrency': 1}, self.dir, cases, '', [], {}, bad)
        self.assertEqual(len(called), 8)

    def test_retrying_old_failures_still_updates_progress(self):
        sample = self.make_cases()[0][0]
        cases = [dict(sample, dialogue_id=i, source_uid=f'source:{i}') for i in range(1, 104)]
        (self.dir / 'model_outputs.jsonl').write_text(''.join(f.dump({'dialogue_id': c['dialogue_id'], 'source_uid': c['source_uid'], 'status': 'error', 'content': None, 'error': 'old failure'}) + '\n' for c in cases))
        snapshots = []
        original = f.atomic_json
        def save(path, value):
            snapshots.append((value.get('status'), value.get('completed'))); original(path, value)
        def good(config, case, prompt, examples, stop):
            return {'dialogue_id': case['dialogue_id'], 'source_uid': case['source_uid'], 'status': 'ok', 'content': f.dump(dict.fromkeys(f.KEYS, 3))}
        with patch.object(f, 'atomic_json', save):
            self.assertTrue(f.execute({'concurrency': 1}, self.dir, cases, '', [], {}, good))
        self.assertIn(('running', 100), snapshots)

    def test_lock_blocks_second_writer(self):
        with f.directory_lock(self.dir):
            with self.assertRaises(RuntimeError):
                with f.directory_lock(self.dir):pass

    def test_prompt_and_fewshot_match_frozen_experiment(self):
        path = f.ROOT / 'generation/selection_qwen27b/benchmark50_20261116/evaluate_frozen.py'
        spec = importlib.util.spec_from_file_location('old_frozen_filter', path)
        old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
        raw = {'meta': {}, 'raw_turns': [{'speaker': '患者', 'text': '头痛三天。'},
                                        {'speaker': '医生', 'text': '疼痛是间断的吗？'}]}
        case = {'meta': raw['meta'], 'dialogue': [{'speaker': t['speaker'], 'text': t['text']} for t in raw['raw_turns']]}
        actual = f.messages(case, (f.HERE / 'prompt.txt').read_text(), json.loads((f.HERE / 'fewshot.json').read_text()))
        self.assertEqual(actual, old.messages(raw, True))

    def test_changed_configuration_cannot_mix_old_output(self):
        self.make_cases()
        assets = self.dir / 'assets'; assets.mkdir()
        for name in ['prompt.txt', 'fewshot.json', 'chat_template.jinja']:
            (assets / name).write_bytes((f.HERE / name).read_bytes())
        model = self.dir / 'model'; model.mkdir()
        for name in ['config.json', 'model.safetensors.index.json', 'tokenizer.json']:
            (model / name).write_text('{}')
        config = {'inputs': ['a.jsonl', 'b.jsonl'], 'output_dir': 'out', 'model_path': str(model), 'seed': 42}
        with patch.object(f, 'ROOT', self.dir), patch.object(f, 'HERE', assets):
            f.prepare(config, check_tokens=False)
            config['seed'] = 43
            with self.assertRaises(ValueError):f.prepare(config, check_tokens=False)

    def test_failed_case_is_not_bucketed_and_can_resume(self):
        cases = self.make_cases()[0][:1]
        def bad(config, case, prompt, examples, stop):
            return {'dialogue_id': 1, 'source_uid': case['source_uid'], 'status': 'error', 'content': 'bad JSON', 'error': 'invalid output'}
        self.assertFalse(f.execute({'concurrency': 1}, self.dir, cases, '', [], {}, bad))
        self.assertEqual(list(read_rows(self.dir / 'scores.csv', SCORES)), [])
        self.assertTrue(all(not list(read_rows(self.dir / f'score_{n}.csv', CASES)) for n in range(1, 6)))
        def good(config, case, prompt, examples, stop):
            return {'dialogue_id': 1, 'source_uid': case['source_uid'], 'status': 'ok', 'content': f.dump(dict.fromkeys(f.KEYS, 4))}
        self.assertTrue(f.execute({'concurrency': 1}, self.dir, cases, '', [], {}, good))
        self.assertEqual(len(list(read_rows(self.dir / 'model_outputs.csv', DETAIL))), 1)
        self.assertEqual(next(read_rows(self.dir / 'score_4.csv', CASES)), cases[0])


if __name__ == '__main__':unittest.main()
