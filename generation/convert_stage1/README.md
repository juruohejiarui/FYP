# convert_stage1 志愿者演绎蓝本

默认入口为 `python -m generation.convert_stage1.pipeline`，使用全 DeepSeek Flash 的 `config-ds.json` 和 `prompts/v8_volunteer.md`。A 提取事实与场景，B1 生成台词并局部复写，B2 添加稀疏发声标注，C 对照原文分项审查。现有数据、目标和验收见 [Stage1 主文档](../docs/stage1.md)及[蓝本生成要求](../docs/stage1_generation_requirements.md)。

历史 v7 是 TTS/ASR 压力测试路线，复现时可显式指定 `--prompt generation/convert_stage1/prompts/v7_complete.md` 和相应历史配置。Gemini 混合配置继续可显式指定。

## 输入与输出

输入与旧版相同：每行一个含 `dialogue_id/source/meta/dialogue` 的 JSON。
输出仍使用相同字段，每轮仅包含 `speaker/text`；富文本标记内嵌 `text`。
JSONL由程序序列化，模型无需输出JSON：A用 `META|男|25|Chinese` 加[F]/[M]列表，B1用 `T1|P|台词`，B2用 `T1|操作; 操作`，C 用四项判定和简短证据。B1 局部复写额外用有原台词编号的替换表。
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

## 固定十条试验

```bash
conda run --no-capture-output -n fyp-generate python -u -m generation.convert_stage1.pipeline \
  --input generation/data/convert/stage1_pilot10/input_v7.jsonl \
  --output generation/data/convert/stage1_pilot10/deepseek_v8/results.jsonl \
  --concurrency 5
```

已有结果需要 `--supplement`，不覆盖已通过ID；`--limit 1` 可先验证首条。
`--input` 可读取对话 JSONL 或筛选生成的 `score_1.csv` 至 `score_5.csv`。输出按输入顺序保存；不通过的样本在同名 `_invalid.jsonl`，每次执行最多两轮内容修复。
单阶段格式错误按 `max_retry` 独立重试；代码只传递该阶段的合法区块，防止模型代写后续阶段污染输入。
阶段日志默认在输出文件所在目录下的 `intermediates/<结果名>/<ID>/`，含最终响应内容、复写依据、分项审查、修复反馈和用量。DeepSeek 的思考用量可见，响应中的思考文本未写入日志。
同名 `_summary.json` 汇总通过/失败、标签数量与可用token统计。
复跑时旧阶段日志保留在原处，新日志写入对应ID的 `rerun_*` 子目录；token统计包含已有日志的返回用量。
不通过样本不会自动换样、删掉关键事实或放宽审查。

全 DeepSeek 使用 `FYP_CONVERT_API_KEY`。历史混合配置 `config-ds+gemini.json` 用 DeepSeek 作 A/C、Gemini 作 B1/B2。
API认证沿用模块旁 `.env` 中的 `FYP_CONVERT_API_KEY` 和 `FYP_GEMINI_API_KEY`。

## 抽样与检查

当前抽样入口为 `generation.random_seletct_stage1.select`，从已评分的 2/3/4 分池抽取 2,500 条，详见 [抽样模块](../random_seletct_stage1/README.md)。旧 `select_samples.py` 为从原始 A 档抽十条的历史工具，不用于当前 stage1 数据准备。

```bash
conda run -n fyp-generate python -m unittest generation.convert_stage1.test_v7 -v
```

V8 提示词及其示例库放在本地 `prompts/v8_*.md`。命令默认优先使用本地 V8 提示词，新检出时默认使用仓库内的 V7。V8 完整对话示例库存在时会加载，并排除其中已保留的样本 ID。
