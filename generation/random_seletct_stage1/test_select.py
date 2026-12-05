import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from ..score_csv import SELECTION, read_rows
from .select import ROOT, QUOTAS, allocate, load_inputs, run, select


class AllocationTests(unittest.TestCase):
    def test_capacity_redistribution_and_tie_break(self):
        self.assertEqual(allocate({"a": 1, "b": 10, "c": 10}, {"a": 100, "b": 1, "c": 1}, 8), {"a": 1, "b": 4, "c": 3})
        self.assertEqual(allocate({"a": 2}, {"a": 1}, 0), {"a": 0})
        self.assertEqual(allocate({"a": 2}, {"a": 1}, 2), {"a": 2})
        with self.assertRaises(ValueError):
            allocate({"a": 2}, {"a": 1}, 3)

    def test_many_capacity_and_rounding_cases(self):
        caps = {"a": 1, "b": 3, "c": 11, "d": 20}
        weights = {"a": 3, "b": 1.2, "c": 5, "d": 2}
        for count in range(sum(caps.values()) + 1):
            result = allocate(caps, weights, count)
            self.assertEqual(sum(result.values()), count)
            self.assertTrue(all(0 <= result[k] <= caps[k] for k in caps))


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.input_dir = ROOT / "generation/data/filtered/fp8_low1024_v1"
        if not any((cls.input_dir / name).is_file() for name in ("scores.csv", "scores.jsonl")):
            raise unittest.SkipTest("Local scoring outputs are required")
        cls.records, cls.scores, cls.labels, cls.hashes = load_inputs(cls.input_dir)

    def test_selection_and_unknown_eligibility(self):
        chosen, allocations = select(self.records, self.scores, self.labels)
        self.assertEqual(len(chosen), 2500)
        self.assertEqual(len(set(chosen)), 2500)
        self.assertEqual(chosen, sorted(chosen))
        for score, quota in QUOTAS.items():
            self.assertEqual(sum(self.scores[i]["scores"]["overall"] == score for i in chosen), quota)
        unknown = {a["overall"]: a["selected_count"] for a in allocations if a["system"] is None}
        self.assertEqual(unknown, {4: 2, 3: 3, 2: 0})
        self.assertEqual(sum(i not in self.labels for i in chosen), 5)
        # Input iteration order must not affect deterministic sampling.
        reverse_records = dict(reversed(list(self.records.items())))
        self.assertEqual(select(reverse_records, self.scores, self.labels), (chosen, allocations))
        self.assertNotEqual(select(self.records, self.scores, self.labels, seed=1)[0], chosen)

    def test_outputs_reproducibility_integrity_and_refusal(self):
        with tempfile.TemporaryDirectory() as temporary:
            a, b = Path(temporary) / "a", Path(temporary) / "b"
            manifest = run(self.input_dir, a)
            run(self.input_dir, b)
            for name in ("selected.jsonl", "selection_metadata.csv", "manifest.json", "report.md"):
                self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
            selected = [json.loads(line) for line in (a / "selected.jsonl").read_text().splitlines()]
            metadata = list(read_rows(a / "selection_metadata.csv", SELECTION))
            self.assertEqual([r["dialogue_id"] for r in selected], manifest["selected_ids"])
            for row, meta in zip(selected, metadata):
                identifier = row["dialogue_id"]
                self.assertEqual(row, self.records[identifier])
                self.assertEqual(meta["dialogue_id"], identifier)
                self.assertEqual(meta["scores"], self.scores[identifier]["scores"])
                self.assertEqual(meta["label"], self.labels.get(identifier))
                self.assertEqual(meta["label_status"], "available" if identifier in self.labels else "unknown")
            for name, sha in manifest["output_sha256"].items():
                self.assertEqual(hashlib.sha256((a / name).read_bytes()).hexdigest(), sha)
            with self.assertRaises(FileExistsError):
                run(self.input_dir, a)
            empty = Path(temporary) / "empty"
            empty.mkdir()
            with self.assertRaises(FileExistsError):
                run(self.input_dir, empty)
        for path, sha in self.hashes.items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), sha)

    def test_invalid_associations_and_duplicate_ids(self):
        # Tiny fixtures exercise fail-fast validation, never alter the real corpus.
        row = self.records[min(self.records)]
        identifier = row["dialogue_id"]
        overall = self.scores[identifier]["scores"]["overall"]
        with tempfile.TemporaryDirectory() as temporary:
            p = Path(temporary)
            (p / "disease_v1").mkdir()
            for score in QUOTAS:
                (p / f"score_{score}.jsonl").write_text(json.dumps(row) + "\n" if score == overall else "")
            (p / "scores.jsonl").write_text(json.dumps(self.scores[identifier]) + "\n")
            label = dict(self.labels[identifier], source_uid="wrong-source")
            (p / "disease_v1/labels.jsonl").write_text(json.dumps(label) + "\n")
            with self.assertRaisesRegex(ValueError, "association conflict"):
                load_inputs(p)
            (p / "disease_v1/labels.jsonl").write_text("")
            load_inputs(p)  # Missing labels are valid, not a rejection criterion.
            (p / f"score_{overall}.jsonl").write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "duplicate dialogue_id"):
                load_inputs(p)
            (p / f"score_{overall}.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "complete 2/3/4-point pool"):
                load_inputs(p)


if __name__ == "__main__":
    unittest.main()
