# Qwen3.8-27B 原始对话重新筛选

2026-11-16最新：已完成[50条三精度三预算实验](benchmark50_20261116/REVIEW_zh.md)，共465次合法调用。[全部50条分数矩阵](benchmark50_20261116/scores_matrix.md)与[完整统计/图表](benchmark50_20261116/REPORT_zh.md)已保存；当前建议官方FP8＋low＋1024思考tokens上限，正式全库筛选尚未启动。

最新状态：已完成[FP8开启thinking测试](fp8_comparison/REPORT_zh.md)。当前19198端口服务为官方FP8，screen名`qwen27b-fp8-score`，配置见`serve_fp8.sh`；BF16配置与此前非思考实验记录保留在下文。FP8的10条low512和4条medium1024均完成，分数及配对比较见该报告。

本目录是本次抽样、评分定标、服务配置和运行验证的交付目录。原始三份文件不修改。正式1k尚未生成；本轮先完成用户要求的观察、模型确认、prompt与thinking定标和资源验证，筛选门槛仍待全库分布校准。

## 数据和观察

- `samples_10.jsonl`：固定随机种子的A/B/C=4/3/3原文样本。
- `observations.md`：逐条人工内容观察、问题与完整1k组集步骤。
- `corpus_stats.json`、`token_stats.json`：全库条数、字符长度和实际模型tokenizer统计。
- `pilot_results.csv`：对照实验诊断日志，含耗时/usage/分数；不含模型thinking文本。
- `pilot_table.md`：10例总分对照；`scores_off.csv`、`scores_low512.csv`：只有UID映射和分数的独立文件。
- `memory_budget.md`：共享128G预算计算，区分实测与32k配置估算。

## DGX-e 服务

远端目录与本机一致：`/home/hjr/Documents/Projects/FYP/generation/selection_qwen27b`。

模型 `/home/hjr/Documents/Resources/Models/Chats/Qwen3.8-27B`，18个权重分片均存在且已加载成功；模型卡写明Qwen3.8，使用Qwen3.5架构，不能只根据config中的架构名误判为3.5。

环境：`/home/hjr/miniconda3/envs/vllm`；vLLM 0.29.0 / Transformers 5.15.0 / PyTorch 2.13.0+cu130 / GB10。

启动命令（服务运行时不用重复启动）：

```bash
ssh Dgx-e
cd /home/hjr/Documents/Projects/FYP
screen -dmS qwen27b-score bash -lc \
  'exec bash generation/selection_qwen27b/serve.sh > generation/selection_qwen27b/vllm_32k.log 2>&1'
screen -r qwen27b-score
```

screen内用 Ctrl-A D 脱离，服务继续运行。`serve.sh`内是完整vLLM命令：32k上下文、4并发、4096分块prefill、BF16、24GiB显式缓存、纯文本、qwen3 reasoning parser。未沿用旧9B服务的全网卡监听与历史API认证信息。

从本机访问：

```bash
ssh -N -L 19198:127.0.0.1:19198 Dgx-e
# 另开一个本机终端
curl http://127.0.0.1:19198/v1/models
```

## 评分输入与输出

`prompt.txt`给出1–5粗粒度语义评分规则，整体分不做机械平均。字段：overall、information、disease_specificity、clarity、completeness、interaction、standalone。疾病明确程度不等于确诊要求；没有用药或没有实际治愈不等于过程不完整。病种覆盖分布由后续组集单独处理。

每次一个完整病例，仅发送meta和speaker/text；历史tier/score/reasons/actions不送模型。完整请求含system、fewshot与模板后上限28,672 tokens，超限显式报错，不能静默截断。当前全库零样本最长仅1,447 tokens。

模型响应通过 JSON Schema 强制七项 1–5 整数，模型不输出理由、标签或计数。调用日志与主分数分开。详细 CSV 保留调用参数、模型最终响应、耗时和错误，配套的 `*.scores.csv` 保存有效评分。评分各占一列，使用 `source_uid` 追踪样本。

## 运行与恢复

在DGX准备去重池（本轮已完成；需要重建时才运行）：

```bash
cd /home/hjr/Documents/Projects/FYP/generation/selection_qwen27b
/home/hjr/miniconda3/envs/vllm/bin/python prepare.py
```

生成`pool_unique.jsonl`、token统计、来源/内容哈希manifest与重复清单。原始A/B/C文件已放在该远端目录供prepare读取。

正式门槛确定后，在远端screen中进行全库评分：

```bash
screen -S qwen27b-batch
cd /home/hjr/Documents/Projects/FYP/generation/selection_qwen27b
/home/hjr/miniconda3/envs/vllm/bin/python evaluate.py \
  --input pool_unique.jsonl --output corpus_scores.csv \
  --mode low1024 --fewshot --workers 4
```

相同命令可恢复，成功记录跳过，失败记录重新尝试；原始失败日志保留。未通过格式或因长度终止的输出不进入主分数文件。全库评分耗时应根据真实批次吞吐估算；当前10条测试中4并发关闭thinking单请求约10.7秒，low512约108秒，不能用思考模式批量默认参数低估总时间。

边界候选、不同设置评分差异明显者，可单独放入`boundary.jsonl`进行有界复审：

```bash
/home/hjr/miniconda3/envs/vllm/bin/python evaluate.py \
  --input boundary.jsonl --output boundary_scores.csv \
  --mode low512 --fewshot --workers 4
```

若使用OpenAI Python SDK，`thinking_token_budget`、`top_k`和`chat_template_kwargs`放在`extra_body`；`reasoning_effort='low'`作为调用参数；本目录使用直接HTTP JSON，所以它们在HTTP请求根对象中。low512总输出上限768，medium1024总输出上限1280；max_tokens包含thinking和最终分数。不能仅设置max_tokens而不限制thinking。

vLLM的思考预算机制与参数说明见[官方文档](https://docs.vllm.ai/en/stable/features/reasoning_outputs/#thinking-budget-control)。本次还直接核对了远端安装版本的协议字段与模型chat template，确认3.8的有效effort为low/medium/xhigh，默认xhigh。

病种标签另用`labels_prompt.txt`，只对入围池做提取，单独保存侧表。正式1k组集流程和建议质量门槛见`observations.md`。

## 重跑对照试验

`evaluate.py --pilot --output 新文件.csv`会运行10例三档、4例medium、4例fewshot和4例换seed，共42次未约束格式的原始对照，用于复现本轮观察到的格式失败；正式评分默认启用JSON schema。`summarize.py`读取固定`pilot_results.csv`。

`verify.py`在32k服务上验证正式JSON schema、10条非thinking fewshot、1条low512 fewshot，以及1条合成约28k输入。合成输入只检验服务上下文/资源，不进入医疗质量评价或数据池。

`finish_validation.sh`是本次会话的一次性编排脚本，包含本次旧engine PID，仅供运行留痕；后续启动使用上面的serve.sh命令。
