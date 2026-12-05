# 50条 × 三精度 × 三思考预算实验

已全部完成：450次主调用＋15次重复调用，无失败。先看[结果判断与病例复核](REVIEW_zh.md)，再看[完整统计报告](REPORT_zh.md)和[50×9总分矩阵](scores_matrix.md)。当前建议FP8＋low＋1024思考上限；具体依据与筛选边界问题见结果判断。

实验结束后已恢复原来的`qwen27b-fp8-score`服务（4并发），见`service_restoration.json`。本轮所有比较均为8并发，恢复服务不会改动试验记录。上一级通用评分脚本已补充`--mode low1024`；冻结评分设置和 prompt 沿用原实验。

本轮重新抽取50例，排除上一轮10例及其规范化重复，来源A/B/C=17/17/16，来源内再按长度三分位分层。固定种子20261116，样本不按旧分数筛选。原文见`samples_50.md`，身份/来源/hash见`sample_manifest.json`。

主实验450次：BF16、官方FP8、NVIDIA混合NVFP4/FP8，各自对50例测试256、512、1024的thinking预算。全部使用low effort，控制强度不变，单独观察预算影响。每个精度另对固定5例以seed43重复512预算，共15次重复；主实验seed42。总计465次；预热8次/精度关闭thinking，仅用于内核/格式预热，不计入主实验。

所有条件固定：32k上下文，输入上限28672，8并发，4096分块prefill，24GiB缓存，模型dtype=BF16/缓存auto（KV仍BF16），不启用推测解码。缓存实际容量需以各模型启动日志确认；单卡顺序装载，避免两份权重同时占内存。

三份权重均检查分片文件头和长度；完整输入按共同Qwen3.8 chat template渲染，50例的实际token ID在三模型间逐条相同。使用冻结的prompt、few-shot和JSON schema，仅输出总分和六项1–5整数，不保存thinking正文。max_tokens=thinking预算+256。

## 查看结果

- `state.json`：当前实验阶段；`controller.log`记录装载和完成状态。
- `performance.md`：每条件成功数、耗时、实际思考量、接近预算比例和暂定质量门槛入围数。
- `scores_matrix.md`：50条 × 9条件的总分表。
- `scores_matrix.csv`：每个病例在各实验条件下的七项评分及分差。
- `scores_only.csv`：每行保存实验条件、source_uid 和七项分数。
- `summary.json`：同预算精度对照、同精度预算对照、Spearman平均并列名次相关、绝对分差、暂定入围判断变化、seed敏感度、内存。
- `disagreement_review.md`：分歧较大的12例原文及分数，供内容核对。
- `human_observations.md`：结果完成前读完50例的内容观察，不是人工数值金标准。
- `experiment_manifest.json`：模型目录、量化来源/参数、权重分片长度、输入一致性与脚本/hash。

分析脚本支持部分结果，数据未齐时不能把当前统计当作完整结论。接近预算比例用返回reasoning重新分词后≥预算−4估计；不等同服务端精确计数。没有人工数值金标准，因此一致性不直接表示医学质量；应结合人工观察、模型内seed波动及实际入围变化评估。

## 启动与恢复

远端路径：`/home/hjr/Documents/Projects/FYP/generation/selection_qwen27b/benchmark50_20261116`。

```bash
ssh Dgx-e
cd /home/hjr/Documents/Projects/FYP/generation/selection_qwen27b/benchmark50_20261116
screen -dmS qwen50-benchmark bash -c \
  'exec /home/hjr/miniconda3/envs/vllm/bin/python -u controller.py > controller.log 2>&1'
```

控制器运行时有`controller.lock`防重复启动。它按NVFP4→FP8→BF16逐个装载，完成精度跳过；每次调用追加写入，恢复时跳过成功的UID/budget/repeat组合，失败最多自动重试一轮。异常检查`state.json`与对应vllm日志；不得只因格式失败把样本静默删掉。controller对本轮启动时已有FP8 screen的引用是一次性启动留痕，不操作下载screen。

手动汇总（也可在实验进行中运行）：

```bash
/home/hjr/miniconda3/envs/vllm/bin/python analyze.py
```

8并发的速度只能在本轮同设置内比较，不与上一轮4并发直接计算精度加速比。单请求耗时包含输入、API和decode；有效输出tokens/s也不等于纯decode内核速度。原始调用usage、时间戳与显式内存快照保留在每精度JSONL中。
