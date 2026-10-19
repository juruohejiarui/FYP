# convert_stage1 v7

四次正常 LLM 调用：A事实与场景 → B1交互台词 → B2稀疏发声标注 → C审查。
唯一运行入口为 `python -m generation.convert_stage1.pipeline`；旧八阶段入口已移除。
详细 prompt 位于 `prompts/v7_complete.md`，`v6_complete.md` 仅保留作历史参考。

## 输入与输出

输入与旧版相同：每行一个含 `dialogue_id/source/meta/dialogue` 的 JSON。
输出仍使用相同字段，每轮仅包含 `speaker/text`；富文本标记内嵌 `text`。
JSONL由程序序列化，模型无需输出JSON：A用 `META|男|25|Chinese` 加[F]/[M]列表，B1用 `T1|P|台词`，B2用 `T1|操作; 操作`，C用短判定。
行表无表头、无Markdown分隔线、无外层竖线；台词禁止竖线、换行、制表符和控制字符。非法行拒绝解析并触发格式重试。
解析器可以读取本次早期生成日志中的空格分列T行与旧META JSON，后续提示词统一输出紧凑行表。
角色限患者、医生。标签是项目内部的渲染意图，不能作为 MOSS-TTSD 原生控制符直接送入模型。

```text
T1 P {sigh}我、我就是{em}晚上{/em}疼，白天还好。
T2 D {ov:T1@晚上疼#1+100}嗯嗯。
```

- `{sigh}`、`{in}`、`{out}`、`{breath}`、`{laugh}`：对应位置的非语言声音。
- `{p:300}`：三百毫秒目标静音；允许一至三千毫秒。
- `{em}文字{/em}`：强调范围，不允许嵌套或空范围。
- `{ov:T1@晚上疼#1+100}`：当前轮在第一轮首次“晚上疼”的发音起点后一百毫秒进入。
- `Tn` 是最终 `dialogue` 数组的一基序号，不增加最终 JSON 字段；重叠仅引用先前另一说话人。
- `#n` 在去标签的目标轮文字中计数，按从左到右不重叠的精确子串匹配，不做同义替换。
- 正偏移是进入时间，不是重叠时长；生成真实音频后才能确定实际重叠区间。
- 结巴、词块重复、填充、自我修正直接写出实际发音文本；不能用声音标签取代这些字。

B2只输出稀疏操作，`richtext.annotate` 确定性编译标签并验证文字完全不变。
缺失锚点、未来轮次/同说话人重叠、未知标签均触发修复；未通过不能写入主结果。
真正打断的台词结构由B1负责，B2仅安排时间与发声方式。
渲染端需解析标签、调用合适的事件素材/模型、对齐并混音；本入口不生成音频。

## 运行

```bash
conda run --no-capture-output -n fyp-generate python -u -m generation.convert_stage1.pipeline \
  --config generation/convert_stage1/config-ds+gemini.json \
  --input generation/data/clean/selected2_10.jsonl \
  --output generation/data/convert/selected2_10-v7-ds+gemini.jsonl \
  --concurrency 4
```

已有结果需要 `--supplement`，不覆盖已通过ID；`--limit 1` 可先验证首条。
输出按输入顺序保存；不通过的样本在同名 `_invalid.jsonl`，每次执行最多两轮内容修复。
单阶段格式错误按 `max_retry` 独立重试；代码只传递该阶段的合法区块，防止模型代写后续阶段污染输入。
阶段日志默认在 `data/convert/intermediates/<结果名>/<ID>/`，含输出、修复反馈与提供方返回的usage；不保存API密钥。
同名 `_summary.json` 汇总通过/失败、标签数量与可用token统计。
复跑时旧阶段日志保留在原处，新日志写入对应ID的 `rerun_*` 子目录；token统计包含已有日志的返回用量。
不通过样本不会自动换样、删掉关键事实或放宽审查。

ds+gemini 将A/C交给DeepSeek、B1/B2交给Gemini；ds、gemini、example配置同步使用四阶段键。
API认证沿用模块旁 `.env` 中的 `FYP_CONVERT_API_KEY` 和 `FYP_GEMINI_API_KEY`。

## 新增样本与检查

```bash
conda run -n fyp-generate python -m generation.convert_stage1.select_samples
conda run -n fyp-generate python -m unittest generation.convert_stage1.test_v7 -v
```

抽样种子为 `20261019`，从A档排除旧selected_100的ID及规范化重复内容后抽十条。
保存 `generation/selected2.txt`、raw/clean `selected2_10.jsonl` 以及来源和内容哈希清单。
抽样输出已存在时拒绝覆盖，避免续跑时悄悄改变样本。
