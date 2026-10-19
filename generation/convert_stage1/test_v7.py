"""Offline behavioral checks; no live provider calls."""

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace

from . import pipeline
from .config import PipelineConfig
from .richtext import annotate, parse_dialogue, plain_text, validate_dialogue
from .select_samples import select, clean_record
from .utils import async_call_llm, EmptyResponseError

FACTS = 'META {"sex":null,"age":null,"language":"Chinese"}\n[F]\nF1 夜间疼痛\n[/F]\n[M]\n医生倾听\n[/M]'
DIALOGUE = "T1 P 我晚上疼，晚上更疼。\nT2 D 嗯嗯。"


class RichTextTests(unittest.TestCase):
    def test_compact_tables_and_no_json_meta(self):
        turns = parse_dialogue("T1|P|晚上疼。\nT2|D|嗯嗯。")
        rich = annotate(turns, "T2|ov@T1:晚上#1+100")
        self.assertEqual(rich[1]["text"], "{ov:T1@晚上#1+100}嗯嗯。")
        compact = FACTS.replace('META {"sex":null,"age":null,"language":"Chinese"}', "META|男|25|Chinese")
        self.assertEqual(pipeline.parse_facts(compact, {})["age"], 25)
        self.assertEqual(pipeline.isolate_output(pipeline.STAGES[0], compact + "\n[B1]\n旧内容\n[/B1]"), compact)

    def test_table_delimiters_and_control_characters_are_rejected(self):
        for text in ("T1|P|一个|额外列", "T1|P|换\t行", "T1|P|解释\\n正文", "T1|P|正文\n续行", "|T1|P|正文|", "编号|角色|台词\nT1|P|正文", "T1 P 隐藏|列"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_dialogue(text)
        with self.assertRaises(ValueError):
            validate_dialogue([{"speaker": "患者", "text": "正文|额外内容"}])

    def test_sparse_merge_preserves_text_and_occurrence(self):
        plain = parse_dialogue(DIALOGUE)
        rich = annotate(plain, "T1 | sigh@start; em@晚上#2; p@after:我#1=300\nT2 | ov@T1:晚上#2+100")
        self.assertEqual([plain_text(t["text"]) for t in rich], [t["text"] for t in plain])
        self.assertIn("{em}晚上{/em}更疼", rich[0]["text"])
        self.assertTrue(rich[1]["text"].startswith("{ov:T1@晚上#2+100}"))

    def test_invalid_anchors_and_references(self):
        turns = parse_dialogue(DIALOGUE)
        for plan in ("T1 | em@夜间#1", "T1 | em@晚上#3", "T1 | ov@T2:嗯嗯#1+0", "T2 | ov@T2:嗯嗯#1+0", "T1 | p@start=4000", "T2 | ov@T1:晚上#1+-50", "T1 | em@晚上#1; em@晚上#1"):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                annotate(turns, plan)
        for text in ("{em}不闭合", "{cough}咳", "{em}{/em}嗯", "{p:0}嗯"):
            with self.assertRaises(ValueError):
                validate_dialogue([{"speaker": "患者", "text": text}])

    def test_same_speaker_overlap_rejected(self):
        with self.assertRaises(ValueError):
            annotate(parse_dialogue("T1 P 晚上疼。\nT2 P 嗯。"), "T2 | ov@T1:晚上#1+0")

    def test_selection_is_unique_and_excludes_old_content(self):
        def row(i, text):
            return {"dialogue_id": i, "source_uid": str(i), "raw_turns": [{"speaker": "患者", "text": text}]}
        pool = [row(1, "旧内容"), row(2, "新内容"), row(2, "另一条"), row(3, "重复内容"), row(4, "重复内容"), row(5, "旧内容")]
        chosen = select(pool, [row(1, "旧内容")], 2, 42)
        self.assertEqual(len({r["dialogue_id"] for r in chosen}), 2)
        self.assertFalse({1, 5} & {r["dialogue_id"] for r in chosen})
        self.assertEqual(chosen, select(pool, [row(1, "旧内容")], 2, 42))
        self.assertEqual(clean_record({**row(6, "头疼"), "meta": {"sex": "男", "age": "17岁"}})["meta"]["age"], 17)

    def test_b1_cannot_emit_tags_or_skip_ids(self):
        for text in ("T2 P 开头", "T1 P {sigh}嗯", "T1 X 嗯"):
            with self.assertRaises(ValueError):
                parse_dialogue(text)


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_reasoning_is_never_used_as_final_stage_output(self):
        response = SimpleNamespace(usage=None, choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="", reasoning_content=FACTS))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response))))
        with self.assertRaises(EmptyResponseError):
            await async_call_llm([], client=client, model="deepseek-flash", max_tokens=8192, temperature=0.15, thinking_enabled=True, thinking_effort="medium", provider="deepseek", output_kind="text")

    async def test_repair_regenerates_annotations_against_new_words(self):
        outputs = [FACTS, DIALOGUE, "T2 | ov@T1:晚上#1+100", "FIX B1|T1改措辞", "T1 P 夜间疼。\nT2 D 嗯嗯。", "T2 | ov@T1:夜间#1+100", "PASS"]
        mock = AsyncMock(side_effect=outputs)
        prompts = {key: key for key in (*pipeline.STAGES, "_preamble")}
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock):
            result = await pipeline.async_run_pipeline({"dialogue_id": 1, "dialogue": []}, PipelineConfig({}), prompts, Path(directory))
        self.assertTrue(result["passed"])
        self.assertIn("@夜间#1", result["row"]["dialogue"][1]["text"])
        self.assertEqual([call.args[0] for call in mock.call_args_list], [*pipeline.STAGES, *pipeline.STAGES[1:]])

    async def test_invalid_annotation_never_passes(self):
        mock = AsyncMock(side_effect=[FACTS, DIALOGUE, "T2 | em@不存在#1", "T2 | em@不存在#1", "T2 | em@不存在#1"])
        prompts = {key: key for key in (*pipeline.STAGES, "_preamble")}
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock):
            result = await pipeline.async_run_pipeline({"dialogue_id": 1, "dialogue": []}, PipelineConfig({}), prompts, Path(directory))
        self.assertFalse(result["passed"])

    async def test_extra_stages_never_leak_downstream(self):
        polluted = FACTS + "\n[B1]\nT1 P 这是旧的错误台词。\n[/B1]\n[B2]\nT1 | sigh@start\n[/B2]"
        mock = AsyncMock(side_effect=[polluted, "[B1]\n" + DIALOGUE + "\n[/B1]", "[B2]\nNONE\n[/B2]\n[C]\nPASS\n[/C]", "PASS"])
        prompts = {key: key for key in (*pipeline.STAGES, "_preamble")}
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock):
            result = await pipeline.async_run_pipeline({"dialogue_id": 1, "dialogue": []}, PipelineConfig({}), prompts, Path(directory))
        self.assertTrue(result["passed"])
        self.assertNotIn("这是旧的错误台词", mock.call_args_list[1].args[1])
        self.assertEqual(result["row"]["dialogue"][0]["text"], "我晚上疼，晚上更疼。")

    async def test_format_retry_does_not_consume_semantic_repairs(self):
        mock = AsyncMock(side_effect=[FACTS.replace("[/M]", ""), FACTS, DIALOGUE, "NONE", "FIX B1|T1改措辞", "T1 P 夜间疼。\nT2 D 嗯嗯。", "NONE", "PASS"])
        prompts = {key: key for key in (*pipeline.STAGES, "_preamble")}
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock):
            result = await pipeline.async_run_pipeline({"dialogue_id": 1, "dialogue": []}, PipelineConfig({}), prompts, Path(directory))
        self.assertTrue(result["passed"])

    async def test_batch_preserves_order_and_supplement_skips_success(self):
        async def fake(record, *args):
            await asyncio.sleep(0.01 if record["dialogue_id"] == 1 else 0)
            return {"row": record, "passed": True, "feedback": "PASS"}
        records = [{"dialogue_id": i, "source": "", "meta": {}, "dialogue": [{"speaker": "患者", "text": "嗯。"}]} for i in (1, 2)]
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_run_pipeline", side_effect=fake) as mock:
            output = Path(directory) / "result.jsonl"
            await pipeline.run_batch(records, PipelineConfig({}, concurrency=2), {}, output, Path(directory) / "logs", False)
            self.assertEqual([r["dialogue_id"] for r in pipeline.read_jsonl(output)], [1, 2])
            await pipeline.run_batch(records, PipelineConfig({}), {}, output, Path(directory) / "logs", True)
            self.assertEqual(mock.call_count, 2)


if __name__ == "__main__":
    unittest.main()
