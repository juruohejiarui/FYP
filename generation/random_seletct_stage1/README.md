# Stage1 分层随机抽样

当前流程与用途见 [stage1 主文档](../docs/stage1.md)。模块目录保留用户指定的 `random_seletct_stage1` 拼写。仅使用 Python 标准库，本地运行，不调用模型或远程服务。

在项目根目录执行：

```bash
python3 -m generation.random_seletct_stage1.select
python3 -m unittest generation.random_seletct_stage1.test_select -v
```

默认从 `generation/data/filtered/fp8_low1024_v1/` 抽取 2,500 条，保存到 `generation/data/random_seletct_stage1/`。支持 `--input-dir` 和 `--output-dir`；已有结果目录（包括空目录）拒绝覆盖。种子及分数配额固定在代码中，新方案应另存结果，不能覆盖本次清单。

`selected.jsonl` 保持源记录结构与内容，按全局整数 `dialogue_id` 排序；`selection_metadata.csv` 保存评分、完整标签及未知状态；`manifest.json` 保存指纹、算法、配额与选中 ID；`report.md` 展示前后分布。manifest 中的输入路径相对于项目根目录，项目外输入使用绝对路径。

严格校验输入的唯一 ID、评分范围、分数档归属、来源关联及候选池完整性。缺病种标签合法。所有配额计算、抽取和序列化先在内存完成，再暂存并发布完整结果目录；不就地修改任何输入。
