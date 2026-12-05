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
from .utils import async_call_llm, async_call_llm_raw, EmptyResponseError

FACTS = 'META {"sex":null,"age":null,"language":"Chinese"}\n[F]\nF1 夜间疼痛\n[/F]\n[M]\n医生倾听\n[/M]'
SCRIPT_FACTS = FACTS.replace("[M]\n", "[M]\n剧本设定：朋友，普通话。\n开场所知：医生尚未听到主诉。\n")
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
    async def test_saved_draft_can_be_audited_without_regeneration(self):
        record = {"dialogue_id": 1, "dialogue": [{"speaker": "患者", "text": "昨天疼。"}]}
        prompts = {key: key for key in (*pipeline.STAGES, "_preamble")}
        review = AsyncMock(return_value="FIX B1|把旧问答改写为病史")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            draft = root / "saved"
            draft.mkdir()
            for stage, contents in zip(pipeline.STAGES, (FACTS, DIALOGUE, "NONE")):
                (draft / f"0_{stage}.txt").write_text(contents, encoding="utf-8")
            with patch.object(pipeline, "async_stage_llm_call", review):
                outcome = await pipeline.async_run_pipeline(
                    record, PipelineConfig({}), prompts, root / "audit", final_audit_only=True, draft_trace=draft,
                )
            self.assertFalse(outcome["passed"])
            self.assertEqual(outcome["feedback"], "FIX B1|把旧问答改写为病史")
            self.assertEqual((root / "audit" / f"0_{pipeline.STAGES[1]}.txt").read_text(), DIALOGUE)
        review.assert_awaited_once()
        self.assertEqual(review.call_args.args[0], pipeline.STAGES[3])

    async def test_source_reconciliation_keeps_source_separate_from_a_handoff(self):
        record = {"dialogue_id": 1, "dialogue": [
            {"speaker": "患者", "text": "昨天收到转发的资料。前一份是家里人的，我的还没拿到。"},
            {"speaker": "医生", "text": "查到哪一天的了？"},
            {"speaker": "医生", "text": "点击退出窗口。"},
        ]}
        selection = "S1|SPAN|昨天收到转发的资料。\nS2|KEEP\nS3|DROP"
        correction = "\n[CORRECT]\nS1｜迁移｜初筛漏选材料归属｜前一份属家人，患者自己的未到，S2 仍未答\n[/CORRECT]"
        draft = "T1|P|那份是家里人的，我那份还没拿到。\nT2|D|那查到哪一天的了？"
        audit = "\n".join(f"{key}|PASS|S1 A 已恢复归属；S2 问题未答" for key in (
            "FACT", "FLOW", "DELIVERY", "RESPONSE", "AUDIO",
        ))
        audit = """COVER|SOURCE|S1|OK|T1 是家人材料，自己的未到
COVER|SOURCE|S2|OK|T2 询问日期且未答
COVER|SOURCE|S3|OK|页面操作已排除
COVER|TARGET|T1|OK|S1 的材料归属与可用性
COVER|TARGET|T2|OK|S2 的日期询问
COVER|FLOW|T1|OK|无问；说明材料情况
COVER|FLOW|T2|OK|->-；来源没有答复日期
COVER|DELIVERY|T1|OK|直接说明两份材料的状态
COVER|DELIVERY|T2|OK|问日期后结束
""" + audit
        plan = "\n[PLAN]\nNONE\n[/PLAN]"
        response = AsyncMock(side_effect=[selection, SCRIPT_FACTS + correction + plan, draft, "NONE", audit])
        if not (pipeline.MODULE_DIR / "prompts/v8_volunteer.md").exists():
            self.skipTest("Local V8 prompt material is required")
        prompt = pipeline.load_prompt_book(pipeline.MODULE_DIR / "prompts/v8_volunteer.md")
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", response):
            result = await pipeline.async_run_pipeline(
                record, PipelineConfig({}), prompt, Path(directory), final_audit_only=True, repair_after_audit=True,
            )
        self.assertTrue(result["passed"])
        a_input = response.call_args_list[1].args[1]
        raw, projected = a_input.split("[ELIGIBLE_SOURCE]")
        self.assertIn("前一份是家里人的", raw)
        self.assertNotIn("前一份是家里人的", projected)
        self.assertIn("S1 患者 昨天收到转发的资料。", projected)
        a_prompt = response.call_args_list[1].kwargs["system_prompt"]
        self.assertIn(prompt[pipeline.SOURCE_RECONCILIATION], a_prompt)
        self.assertIn(pipeline.script_draw("1", pipeline.DEFAULT_SCRIPT_SEED), a_input)
        self.assertNotEqual(pipeline.script_draw("1", 42), pipeline.script_draw("1", 43))
        b1_input = response.call_args_list[2].args[1]
        self.assertIn("初筛漏选材料归属", b1_input)
        self.assertIn("剧本设定：朋友", b1_input)
        self.assertNotIn("[SCRIPT_DRAW]", b1_input)
        original_b1, _, handoff = b1_input.partition("[A_HANDOFF]")
        self.assertIn("点击退出窗口", original_b1)
        self.assertNotIn("点击退出窗口", handoff)
        self.assertEqual(original_b1.strip(), pipeline.source_block(record))
        c_input = response.call_args_list[4].args[1]
        self.assertIn("点击退出窗口", c_input)
        self.assertIn("初筛漏选材料归属", c_input)
        self.assertIn("开场所知：医生尚未听到主诉", c_input)
        self.assertIn("[ELIGIBLE_SOURCE]", c_input)

    async def test_every_call_gets_one_original_during_format_and_semantic_retries(self):
        record = {"dialogue_id": 1, "dialogue": [
            {"speaker": "患者", "text": "报告找不到了。"},
            {"speaker": "医生", "text": "分享按钮"},
        ]}
        source = pipeline.source_block(record)
        selected = "S1|KEEP\nS2|DROP"
        draft = "T1|P|报告我找不到了。\nT2|D|哦。"
        edit = "[NOTES]\nT1直接交代\n[/NOTES]\n[EDITS]\nNONE\n[/EDITS]"
        book = {key: key for key in (*pipeline.STAGES, "_preamble", pipeline.SOURCE_SELECTION,
                                    pipeline.SPOKEN_EDITS, pipeline.SOURCE_ACCESS)}
        for destinations in (("A", "B1"), ("B2",)):
            inputs = ["无效筛选", selected, "无效事实表", FACTS, "无效台词", draft,
                      "无效复写", edit, "无效声音标签", "NONE", "无效结论"]
            histories = {
                "A": [selected, FACTS, draft, edit, "NONE"],
                "B1": [edit, "NONE"],
                "B2": ["NONE"],
            }
            for destination in destinations:
                inputs.extend([f"FIX {destination}|重查", *histories[destination]])
            mock = AsyncMock(side_effect=[*inputs, "PASS"])
            with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock):
                result = await pipeline.async_run_pipeline(record, PipelineConfig({}), book, Path(directory))
            self.assertTrue(result["passed"])
            self.assertEqual(mock.await_count, len(inputs) + 1)
            for call in mock.call_args_list:
                context = call.args[1]
                self.assertTrue(context.startswith(source))
                self.assertEqual(context.count("[SOURCE]"), 1)
                self.assertEqual(context.count("[/SOURCE]"), 1)
                self.assertIn(book[pipeline.SOURCE_ACCESS], call.kwargs["system_prompt"])

    async def test_source_projection_isolates_capture_metadata_and_is_reviewable(self):
        record = {
            "dialogue_id": 1,
            "dialogue": [
                {"speaker": "患者", "text": "下次挂哪个科？"},
                {"speaker": "医生", "text": "发布者履历。挂复诊号就行。页面分享入口。"},
                {"speaker": "医生", "text": "自动签名"},
            ],
        }
        selection = "S1|KEEP\nS2|SPAN|挂复诊号就行。\nS3|DROP"
        draft = "T1|P|下次挂哪个科？\nT2|D|挂复诊号就行。"
        mock = AsyncMock(side_effect=[selection, FACTS, draft, "NONE", "PASS"])
        prompts = {key: key for key in (*pipeline.STAGES, "_preamble", pipeline.SOURCE_SELECTION)}
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock):
            result = await pipeline.async_run_pipeline(record, PipelineConfig({}), prompts, Path(directory))
            projected = (Path(directory) / "0_eligible_source.txt").read_text()
        self.assertTrue(result["passed"])
        self.assertIn("S2 医生 挂复诊号就行。", projected)
        self.assertNotIn("S3", projected)
        for call in mock.call_args_list[1:4]:
            self.assertNotIn("发布者履历", call.args[1])
            self.assertNotIn("页面分享入口", call.args[1])
        audit_input = mock.call_args_list[4].args[1]
        self.assertIn("发布者履历", audit_input)
        self.assertIn("[ELIGIBLE_SOURCE]", audit_input)
        for broken in (selection.replace("S3|DROP", ""), selection.replace("挂复诊号就行。", "挂普通号。")):
            with self.assertRaises(ValueError):
                pipeline.select_source_content(pipeline.source_block(record), broken)

    def test_v8_example_library_uses_stage_specific_rotating_material(self):
        if not (pipeline.MODULE_DIR / "prompts/v8_volunteer.md").exists():
            self.skipTest("Local V8 prompt material is required")
        book = pipeline.load_prompt_book(pipeline.MODULE_DIR / "prompts/v8_volunteer.md")
        b1 = pipeline.optional_examples(book, "B1", "4802", 0)
        self.assertEqual(b1.count("\n- "), 50)
        self.assertIn("中国大陆普通话口语材料", b1)
        self.assertIn("长回答的独立对话示范", b1)
        self.assertNotRegex(book[pipeline.EXAMPLE_LIBRARY], r"旧稿|原稿|失败稿|来源|https?://")
        self.assertNotIn("定位和声音", b1)
        self.assertNotEqual(b1, pipeline.optional_examples(book, "B1", "4802", 1))
        edit = pipeline.optional_examples(book, "EDIT", "4802", 0)
        self.assertEqual(edit.count("\n- "), 36)
        for examples in (b1, edit):
            self.assertEqual(examples.count("### B1 改写台词"), 2)
            self.assertNotIn("<!-- dialogue_id:", examples)
        for stage in ("A", "B2", "C"):
            self.assertNotIn("### B1 改写台词", pipeline.optional_examples(book, stage, "4802", 0))
        self.assertEqual(pipeline.optional_examples(book, "B2", "4802", 0).count("\n- "), 8)
        self.assertEqual(pipeline.optional_examples({}, "B1", "4802", 0), "")

    async def test_c_format_retry_and_b1_repair_keep_existing_draft(self):
        draft = "T1|P|我晚上疼。\nT2|D|先看看。"
        unchanged = "[NOTES]\nT1–T2 保留\n[EDITS]\nNONE"
        edited = "[NOTES]\nT2 补回适用条件\n[EDITS]\nREPLACE T2-T2\nD|有空可以先看看。"
        passed = "FACT|PASS|保留条件\nFLOW|PASS|保留问答\nDELIVERY|PASS|原有接话\nAUDIO|PASS|无标注"
        feedback = passed.replace("FACT|PASS|保留条件", "FACT|FIX B1|T2 补回有空时这一条件")
        mock = AsyncMock(side_effect=[FACTS, draft, unchanged, "NONE", "PASS", feedback, edited, "NONE", passed])
        prompts = {key: key for key in (*pipeline.STAGES, "_preamble", pipeline.SPOKEN_EDITS, pipeline.REVIEW_CHECKS)}
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock):
            log_dir = Path(directory)
            result = await pipeline.async_run_pipeline({"dialogue_id": 1, "dialogue": []}, PipelineConfig({}), prompts, log_dir)
            self.assertTrue((log_dir / "0_stage_c_judge_format_error.txt").exists())
            self.assertTrue((log_dir / "1_stage_b1_dialogue.txt").exists())
            self.assertFalse((log_dir / "1_stage_b1_dialogue_raw.txt").exists())
        self.assertTrue(result["passed"])
        self.assertIn(draft, mock.call_args_list[6].args[1])
        self.assertIn("T2 补回有空时这一条件", mock.call_args_list[8].args[1])
        self.assertEqual([t["text"] for t in result["row"]["dialogue"]], ["我晚上疼。", "有空可以先看看。"])

    async def test_final_audit_only_can_repair_after_first_verdict(self):
        draft = "T1|P|我晚上疼。\nT2|D|先看看。"
        edited = "[NOTES]\nT2 补回适用条件\n[EDITS]\nREPLACE T2-T2\nD|有空可以先看看。"
        mock = AsyncMock(side_effect=[FACTS, draft, "NONE", "FIX B1|T2 补回适用条件", edited, "NONE", "PASS"])
        prompts = {key: key for key in (*pipeline.STAGES, "_preamble", pipeline.SPOKEN_EDITS)}
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock):
            result = await pipeline.async_run_pipeline(
                {"dialogue_id": 1, "dialogue": []}, PipelineConfig({}), prompts, Path(directory),
                final_audit_only=True, repair_after_audit=True,
            )
        self.assertTrue(result["passed"])
        self.assertEqual([call.args[0] for call in mock.call_args_list], list(pipeline.STAGES) + list(pipeline.STAGES[1:]))
        self.assertIn(draft, mock.call_args_list[4].args[1])
        self.assertEqual(result["row"]["dialogue"][1]["text"], "有空可以先看看。")

    async def test_local_spoken_edits_and_checked_judge(self):
        draft = "T1|D|先看一下。\nT2|P|好。\nT3|D|下周复测。\nT4|D|有单子就带来。"
        patch_text = (
            "[NOTES]\nT3–T4 说完安排后回补材料。\n[/NOTES]\n[EDITS]\n"
            "REPLACE T3-T4\nD|下周复测。啊，有单子的话一块儿带过来。\n[/EDITS]"
        )
        checks = "FACT|PASS|条件保留\nFLOW|PASS|T2 答复可辨\nDELIVERY|PASS|T3 回补材料\nAUDIO|PASS|无标注"
        mock = AsyncMock(side_effect=[FACTS, draft, patch_text, "NONE", checks])
        prompts = {key: key for key in (*pipeline.STAGES, "_preamble", pipeline.SPOKEN_EDITS, pipeline.REVIEW_CHECKS)}
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock):
            result = await pipeline.async_run_pipeline({"dialogue_id": 1, "dialogue": []}, PipelineConfig({}), prompts, Path(directory))
            self.assertEqual((Path(directory) / "0_stage_c_review_checks.txt").read_text(), checks)
        self.assertTrue(result["passed"])
        self.assertIn("医生 T3–T4 (12字符) 本角色最长，优先核查", mock.call_args_list[2].args[1])
        self.assertEqual([t["text"] for t in result["row"]["dialogue"]], ["先看一下。", "好。", "下周复测。啊，有单子的话一块儿带过来。"])
        self.assertEqual(
            pipeline.checked_verdict(checks.replace("DELIVERY|PASS|T3 回补材料", "DELIVERY|FIX B1|T3 仍连念两项")),
            "FIX B1|T3 仍连念两项",
        )
        self.assertEqual(pipeline.checked_verdict(checks.replace("\n", "\n\n")), "PASS")
        with self.assertRaises(ValueError):
            pipeline.checked_verdict("PASS")
        with self.assertRaises(ValueError):
            pipeline.apply_spoken_edits(parse_dialogue(draft), "REPLACE T1-T2\nD|好。\nREPLACE T2-T3\nD|好。")

    async def test_v8_response_check_requires_separate_verdict_and_plain_dialogue(self):
        if not (pipeline.MODULE_DIR / "prompts/v8_volunteer.md").exists():
            self.skipTest("Local V8 prompt material is required")
        prompts = pipeline.load_prompt_book(pipeline.MODULE_DIR / "prompts/v8_volunteer.md")
        draft = "T1|P|我晚上疼。\nT2|D|嗯。"
        edit = "[NOTES]\nT1 直接陈述。\n[/NOTES]\n[EDITS]\nNONE\n[/EDITS]"
        four_checks = "FACT|PASS|保留事实\nFLOW|PASS|保留问答\nDELIVERY|PASS|T1 是一个报告\nAUDIO|PASS|T1 标注时间"
        five_checks = four_checks.replace("AUDIO|", "RESPONSE|PASS|T2 承接 T1\nAUDIO|")
        coverage = """COVER|SOURCE|S1|OK|T1 保留晚上疼
COVER|TARGET|T1|OK|S1 晚上疼
COVER|TARGET|T2|OK|现场短应，没有新增事实
COVER|FLOW|T1|OK|无问；报告疼痛时间
COVER|FLOW|T2|OK|无问；接收报告
COVER|DELIVERY|T1|OK|直接报告
COVER|DELIVERY|T2|OK|短应
"""
        plan = "[PLAN]\n患者已说清时间，可先收到。\n[/PLAN]"
        correction = "[CORRECT]\nNONE\n[/CORRECT]"
        mock = AsyncMock(side_effect=["S1|KEEP", SCRIPT_FACTS + "\n\n" + correction + "\n\n" + plan,
                                      draft, edit, "T1|em@晚上#1", four_checks, coverage + five_checks])
        record = {"dialogue_id": 1, "dialogue": [{"speaker": "患者", "text": "我晚上疼。"}]}
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock):
            log_dir = Path(directory)
            result = await pipeline.async_run_pipeline(record, PipelineConfig({}), prompts, log_dir)
            self.assertIn("RESPONSE", (log_dir / "0_stage_c_judge_format_error.txt").read_text())
        self.assertTrue(result["passed"])
        audit_input = mock.call_args_list[5].args[1]
        for call_index in (1, 2, 3, 5):
            self.assertIn(prompts[pipeline.CONTENT_CONTRACT], mock.call_args_list[call_index].kwargs["system_prompt"])
        self.assertNotIn(prompts[pipeline.CONTENT_CONTRACT], mock.call_args_list[4].kwargs["system_prompt"])
        self.assertIn(plan, mock.call_args_list[2].args[1])
        self.assertIn(plan, mock.call_args_list[3].args[1])
        self.assertIn(correction, mock.call_args_list[2].args[1])
        self.assertIn(correction, mock.call_args_list[3].args[1])
        self.assertIn(correction, audit_input)
        self.assertNotIn("[PLAN]", mock.call_args_list[4].args[1])
        self.assertNotIn("[PLAN]", audit_input)
        self.assertIn("[INTERACTION_CANDIDATES]", audit_input)
        self.assertIn("[COVERAGE_INDEX]", audit_input)
        self.assertIn("[INTERACTION_CANDIDATES]", mock.call_args_list[3].args[1])
        self.assertIn(f"[DIALOGUE]\n{draft}\n[/DIALOGUE]", audit_input)
        self.assertIn("[AUDIO_DIALOGUE]\nT1|P|我{em}晚上{/em}疼。", audit_input)
        response_fix = five_checks.replace(
            "RESPONSE|PASS|T2 承接 T1", "RESPONSE|FIX B1|P2|S1|T2|没接住核心关切",
        )
        self.assertEqual(
            pipeline.checked_verdict(response_fix, check_response=True, graded=True),
            "FIX B1|[RESPONSE P2] S1 → T2：没接住核心关切",
        )

    def test_graded_audit_preserves_all_independent_findings(self):
        rest = "\nFLOW|PASS|核对问答\nDELIVERY|PASS|核对长段\nAUDIO|PASS|核对锚点"
        findings = "\n".join(f"FACT|FIX B1|P1|S{i}|T{i}|漏掉第{i}项" for i in range(1, 8))
        verdict = pipeline.checked_verdict(findings + rest, graded=True)
        self.assertEqual(len(pipeline.parse_verdict(verdict)[1]), 7)
        with self.assertRaises(ValueError):
            pipeline.checked_verdict((findings + rest).replace("P1", "P4", 1), graded=True)
        block = findings.replace("FIX B1|P1|S1|", "BLOCK|P0|S1|", 1)
        verdict = pipeline.checked_verdict(block + rest, graded=True)
        self.assertEqual(pipeline.parse_verdict(verdict)[0], "fail")
        self.assertIn("漏掉第7项", verdict)

    def test_coverage_requires_each_speech_boundary_even_when_other_errors_exist(self):
        source = "[SOURCE]\nS1 患者 现在能登记吗？\n[/SOURCE]"
        turns = parse_dialogue("T1|P|现在能登记吗？\nT2|D|可以。\nT3|D|只登记姓名。\nT4|D|位置就在门口。")
        slots = pipeline.coverage_slots(source, turns)
        self.assertEqual(slots["DELIVERY"], ["T2-T4", "T2-T3", "T3-T4", "T1"])
        checks = "\n".join(f"{kind}|PASS|具体依据" for kind in ("FACT", "FLOW", "DELIVERY", "AUDIO"))
        coverage = [
            f"COVER|{kind}|{location}|OK|{detail}"
            for kind, locations in slots.items()
            for location in locations
            for detail in ["T2>T2；T2 确认可登记" if kind == "FLOW" and location == "T1"
                           else "无问；陈述" if kind == "FLOW"
                           else "并列；两条可以分别听懂" if kind == "DELIVERY" and "-" in location
                           else "对应内容"]
        ]
        raw = "\n".join([checks, *coverage])
        self.assertEqual(pipeline.checked_verdict(raw, graded=True, coverage=slots), "PASS")
        with self.assertRaisesRegex(ValueError, "不能 PASS"):
            pipeline.checked_verdict(raw.replace("DELIVERY|T3-T4|OK", "DELIVERY|T3-T4|FIX"),
                                     graded=True, coverage=slots)
        with self.assertRaisesRegex(ValueError, "T3-T4"):
            pipeline.checked_verdict(
                raw.replace("FACT|PASS|具体依据", "FACT|FIX B1|P1|S1|T2|答复范围错误")
                .replace("\nCOVER|DELIVERY|T3-T4|OK|并列；两条可以分别听懂", ""),
                graded=True, coverage=slots,
            )
        with self.assertRaisesRegex(ValueError, "无效或重复"):
            pipeline.checked_verdict(raw.replace("COVER|FLOW|T2", "COVER|FLOW|T8"),
                                     graded=True, coverage=slots)
        missing_question = raw.replace("SOURCE|S1|OK", "SOURCE|S1|FIX FLOW").replace(
            "FLOW|PASS|具体依据", "FLOW|FIX B1|P1|S1|T1|原问缺失")
        self.assertIn("[FLOW P1]", pipeline.checked_verdict(missing_question, graded=True, coverage=slots))
        with self.assertRaisesRegex(ValueError, "FLOW 不能 PASS"):
            pipeline.checked_verdict(raw.replace("SOURCE|S1|OK", "SOURCE|S1|FIX FLOW"),
                                     graded=True, coverage=slots)

    def test_interaction_candidates_track_speech_across_short_replies(self):
        turns = parse_dialogue(
            "T1|D|刚才提到的两份材料都在桌上。\n"
            "T2|P|啊。\n"
            "T3|D|日期呢，写在这张表的第一栏。\n"
            "T4|P|哦。\n"
            "T5|D|有旧的那一份，也可以带一份来。\n"
            "T6|P|手头没有旧的还能办吗？电子版能给吗？\n"
            "T7|D|可以。"
        )
        spans = []
        candidates = pipeline.interaction_candidates(turns, coverage_spans=spans)
        self.assertIn("T1-T5", pipeline.coverage_slots("", turns, interaction_spans=tuple(spans))["DELIVERY"])
        self.assertIn("隔短轮的同人发言 T1–T5", candidates)
        self.assertNotIn("隔短轮的同人发言 T1–T3", candidates)
        self.assertIn("多个问句候选 T6–T6", candidates)
        self.assertIn("简短问答候选 T6–T6 → T7–T7", candidates)

    async def test_reasoning_is_never_used_as_final_stage_output(self):
        response = SimpleNamespace(usage=None, choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="", reasoning_content=FACTS))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response))))
        with self.assertRaises(EmptyResponseError):
            await async_call_llm([], client=client, model="deepseek-flash", max_tokens=8192, temperature=0.15, thinking_enabled=True, thinking_effort="medium", provider="deepseek", output_kind="text")

    async def test_neon_stream_requires_finished_response(self):
        from google.genai import types

        for final_reason in ("STOP", None):
            async def chunks():
                yield SimpleNamespace(text="答", candidates=[], usage_metadata=None)
                yield SimpleNamespace(text="复", candidates=[SimpleNamespace(finish_reason=final_reason)],
                                      usage_metadata=None)

            create = AsyncMock(return_value=chunks())
            client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=create)))
            call = async_call_llm(
                [], client=client, model="gemini-4-neon", max_tokens=8192, temperature=0.15,
                thinking_enabled=True, thinking_effort="max", provider="gemini", output_kind="text",
            )
            if final_reason:
                self.assertEqual(await call, "答复")
            else:
                with self.assertRaises(EmptyResponseError):
                    await call
            self.assertEqual(create.call_args.kwargs["config"].thinking_config.thinking_level, types.ThinkingLevel.XHIGH)

    async def test_deepseek_retries_keep_requested_reasoning_effort(self):
        for model, effort in (("deepseek-v4-pro", "high"), ("deepseek-flash", "medium")):
            call = AsyncMock(side_effect=[EmptyResponseError("empty"), "NONE"])
            with patch("generation.convert_stage1.utils.async_call_llm", call), patch("asyncio.sleep", AsyncMock()):
                result = await async_call_llm_raw(
                    [], client=None, model=model, max_tokens=8192, temperature=0.15, thinking_enabled=True,
                    thinking_effort=effort, provider="deepseek", max_retries=2, stage_label="test", output_kind="text",
                )
            self.assertEqual(result, "NONE")
            self.assertEqual([attempt.kwargs["thinking_effort"] for attempt in call.call_args_list], [effort, effort])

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

    async def test_optional_spoken_revision_feeds_both_annotation_and_judge(self):
        draft = "T1|P|晚上疼。\nT2|D|嗯。\nT3|D|我再问一句。"
        revised = draft.replace("晚上疼。", "就晚上……晚上更疼。")
        wrapped = f"[NOTES]\nT1 | 复写 | 强调出现的时间\n[B1]\n{revised}"
        mock = AsyncMock(side_effect=[FACTS, draft, revised, wrapped, "NONE", "PASS"])
        prompts = {key: key for key in (*pipeline.STAGES, "_preamble", pipeline.SPOKEN_REVISION)}
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock):
            log_dir = Path(directory)
            result = await pipeline.async_run_pipeline({"dialogue_id": 1, "dialogue": []}, PipelineConfig({}), prompts, log_dir)
            self.assertTrue((log_dir / "0_stage_b1_spoken_revision_0_format_error.txt").exists())
            self.assertEqual((log_dir / "0_stage_b1_dialogue.txt").read_text(), revised)
        self.assertTrue(result["passed"])
        self.assertIn("患者 T1–T1\n医生 T2–T3", mock.call_args_list[2].args[1])
        self.assertIn(revised, mock.call_args_list[4].args[1])
        self.assertIn("就晚上……晚上更疼。", mock.call_args_list[5].args[1])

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

    async def test_unlimited_mode_retries_provider_and_format_failures_past_three(self):
        class Unavailable(Exception):
            code = 503

        call = AsyncMock(side_effect=[Unavailable()] * 4 + ["NONE"])
        with patch("generation.convert_stage1.utils.async_call_llm", call), patch("asyncio.sleep", AsyncMock()):
            result = await async_call_llm_raw(
                [], client=None, model="gemini-4-neon", max_tokens=8192, temperature=0.15, thinking_enabled=True,
                thinking_effort="high", provider="gemini", max_retries=0, stage_label="test", output_kind="text",
            )
        self.assertEqual(result, "NONE")
        self.assertEqual(call.await_count, 5)
        mock = AsyncMock(side_effect=["错"] * 4 + [FACTS, DIALOGUE, "NONE"] + ["错"] * 4 + ["PASS"])
        book = {key: key for key in (*pipeline.STAGES, "_preamble")}
        with tempfile.TemporaryDirectory() as directory, patch.object(pipeline, "async_stage_llm_call", mock), patch("asyncio.sleep", AsyncMock()):
            result = await pipeline.async_run_pipeline({"dialogue_id": 1, "dialogue": []}, PipelineConfig({}, max_retries=0), book, Path(directory))
        self.assertTrue(result["passed"])
        self.assertEqual(mock.await_count, 12)

    async def test_batch_only_writes_validated_rejections_to_invalid(self):
        record = {"dialogue_id": 1, "dialogue": []}
        rejection = {"row": record, "passed": False, "verdict": "repair", "feedback": "FIX B1|保留原事实"}
        pending = {"row": record, "passed": False, "verdict": "pending", "feedback": "FORMAT judge"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "result.jsonl"
            invalid = root / "result_invalid.jsonl"
            with patch.object(pipeline, "async_run_pipeline", new=AsyncMock(return_value=pending)):
                with self.assertRaises(ExceptionGroup):
                    await pipeline.run_batch([record], PipelineConfig({}), {}, output, root / "logs", False)
            self.assertEqual(pipeline.read_jsonl(invalid), [])
            with patch.object(pipeline, "async_run_pipeline", new=AsyncMock(return_value=rejection)):
                await pipeline.run_batch([record], PipelineConfig({}), {}, output, root / "logs", False)
            self.assertEqual(pipeline.read_jsonl(invalid), [record])

    async def test_batch_preserves_order_and_supplement_skips_success(self):
        async def fake(record, *args, **kwargs):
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
