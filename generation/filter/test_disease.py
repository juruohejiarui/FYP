import json
from pathlib import Path
import tempfile
import unittest

from .disease import aggregate, classify, messages, recover, validate, write_exports


class DiseaseTests(unittest.TestCase):
    def setUp(self):
        self.case = {'dialogue_id': 7, 'source_uid': 'test:7', 'meta': {},
                     'dialogue': [{'speaker': '患者', 'text': '咳嗽一个月了'}]}
        self.label = {'topic': '呼吸系统其他', 'disease': '咳嗽', 'status': 'symptom',
                      'secondary': [], 'evidence': '咳嗽一个月'}
        self.topics = {'呼吸系统其他': '呼吸系统', '非医疗事务': '其他'}

    def test_exact_evidence_and_taxonomy(self):
        validate(self.label, self.case, self.topics)
        with self.assertRaises(ValueError):
            validate({**self.label, 'evidence': '发烧三天'}, self.case, self.topics)
        with self.assertRaises(ValueError):
            validate({**self.label, 'topic': '肺癌'}, self.case, self.topics)
        with self.assertRaises(ValueError):
            validate({**self.label, 'secondary': ['呼吸系统其他']}, self.case, self.topics)

    def test_no_quality_leak(self):
        payload = json.loads(messages({**self.case, 'scores': {'overall': 1}}, 'prompt')[1]['content'])
        self.assertEqual(set(payload), {'meta', 'dialogue'})

    def test_reasoning_discard_and_invalid_retry(self):
        config = {'max_retries': 1, 'served_model_name': 'model', 'temperature': .2,
                  'top_p': .95, 'top_k': 20, 'seed': 42, 'max_tokens': 1024,
                  'reasoning_effort': 'low', 'thinking_token_budget': 512}
        calls = []
        def post(config, route, body):
            calls.append(body['seed'])
            return {'choices': [{'finish_reason': 'stop', 'message': {
                'content': None if len(calls) == 1 else json.dumps(self.label), 'reasoning': 'SECRET'}}]}
        class NoDelay:
            def is_set(self): return False
            def wait(self, seconds): return False
        stop = NoDelay()
        row = classify(config, self.case, 'prompt', self.topics, stop, post=post)
        self.assertEqual(row['status'], 'ok')
        self.assertEqual(calls, [42, 43])
        self.assertNotIn('SECRET', json.dumps(row))

    def test_tail_recovery_and_identity(self):
        row = {'dialogue_id': 7, 'source_uid': 'test:7', 'status': 'ok', 'content': json.dumps(self.label)}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'output.jsonl'; valid = json.dumps(row) + '\n'
            p.write_text(valid + '{"dialogue_id":')
            self.assertEqual(recover(p, {7: self.case}, self.topics)[7], row)
            self.assertEqual(p.read_text(), valid)
            p.write_text(json.dumps({**row, 'source_uid': 'wrong'}) + '\n')
            with self.assertRaises(ValueError):
                recover(p, {7: self.case}, self.topics)

    def test_denominators_and_secondary_do_not_double_count(self):
        label = {**self.label, 'secondary': ['非医疗事务']}
        scores = {7: {'scores': {'overall': 3, 'information': 4}}}
        rows = {7: {'status': 'ok', 'content': json.dumps(label)}}
        report = aggregate([self.case], scores, rows, self.topics)
        self.assertEqual(report['annotated'], 1)
        self.assertEqual(sum(r['total'] for r in report['tables']['topic']), 1)
        self.assertEqual(report['tables']['topic'][0]['by_score']['3']['pct_within_score'], 100)
        self.assertIsNone(report['tables']['topic'][0]['by_score']['5']['pct_within_score'])

    def test_export_compacts_retries_and_preserves_join(self):
        row = {'dialogue_id': 7, 'source_uid': 'test:7', 'status': 'ok', 'content': json.dumps(self.label)}
        scores = {7: {'scores': {'overall': 3, 'information': 4}}}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'model_outputs.jsonl').write_text(json.dumps(row) + '\n' + json.dumps(row) + '\n')
            write_exports(p, [self.case], scores, {7: row}, self.topics)
            self.assertEqual(len((p / 'model_outputs.jsonl').read_text().splitlines()), 1)
            label = json.loads((p / 'labels.jsonl').read_text())
            self.assertEqual((label['dialogue_id'], label['overall'], label['system']), (7, 3, '呼吸系统'))
            report = json.loads((p / 'distribution.json').read_text())
            self.assertEqual(report['annotated'], 1)
            self.assertIn('3分概况', (p / 'report.md').read_text())


if __name__ == '__main__':
    unittest.main()
