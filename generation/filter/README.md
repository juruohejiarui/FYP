# 完整对话筛选

当前 stage1 流程见 [stage1 主文档](../docs/stage1.md)。全库一次评分已完成，17,148 条清理后的对话和评分已校验传回本机；本次直接使用已有结果，不重新评分。下文启动、恢复和服务操作为 DGX-e 历史运行说明，不是当前数据准备步骤。本机未同步下文提到的模型输出和恢复 manifest。

2026-11-19修复：单条空输出改为最多重试两次，每次重试使用新随机种子；首次请求和思考/输出预算保持不变。空输出耗尽重试后只记录该case失败并继续，连续8条失败仍停止任务。已有有效评分和ID保持不变，续跑仅处理未成功项。

单模型、单次评分：官方Qwen3.8-27B-FP8，thinking开启，low effort，预算1024，总输出1280。沿用50例实验的prompt和两个few-shot，七项1–5整数，总分由模型直接判断，不做机械平均。全部按总分保存，本轮不自动凑1k。

## 历史运行：启动与恢复

在DGX-e项目根目录执行：

```bash
bash generation/filter/start.sh
```

启动screen `fyp-filter`：先检查输入与恢复状态，再将已托管FP8服务切换为配置中的32k、8并发、4096分块prefill、24GiB缓存。服务screen为`qwen-filter-server`；不操作下载screen。服务初次加载需要几分钟，API就绪后自动开始/恢复全部评分。

该启动流程仅等待服务就绪，不进行结果监控。无额外watcher或详细日志文件，服务关闭access log和性能统计日志。控制台在 screen 中显示输入检查和评分进度。评分指标写入输出目录的 `tensorboard/`；运行环境需安装 `tensorboard`。

已启动后即可退出终端或结束对话。需要查看时再使用`screen -r fyp-filter`；Ctrl-A D脱离。不要重复启动另一个筛选进程。停止时可向manifest中的筛选PID发送SIGTERM，当前在途请求完成后保存并退出；启动命令可恢复任务。

如果服务已经按配置运行，可直接使用：

```bash
/home/hjr/miniconda3/envs/vllm/bin/python -u -m generation.filter \
  --config generation/filter/config.json
```

配置中的路径相对项目根目录解释。认证如有需要通过`FYP_FILTER_API_KEY`环境变量提供，不写入文件。

## 数据和ID

输入为`generation/data/raw`下A_initial_best、B_initial_convertible、C_followup_convertible三份JSONL，固定按A→B→C和行号读取。按说话人及去空白后的全文去重，仅用于指纹；模型输入和导出的原始文字、轮序不变。不做近似去重或医学内容修正。

去重后先统一分配1起始的全局整数`dialogue_id`，然后评分。五档文件共享同一套ID，不各自重新编号；续跑不改变ID。每条导出保留`source_uid`和`original_dialogue_id`，manifest记录合并的原始来源与输入行号。`meta`保留原样，不猜测或改写年龄。病例的旧分数、旧档位、actions均不传给模型。

## 仅保存必要结果

位置：`generation/data/filtered/fp8_low1024_v1/`。

- `model_outputs.csv`：case ID、来源、状态、七项评分及模型最终content；失败时保留最后一次content及短错误。绝不保存reasoning、usage或HTTP完整响应。
- `scores.csv`：有效case的ID、来源及七项分数，每项独立一列。失败case没有伪造分数，可在model_outputs中定位。
- `score_1.csv`～`score_5.csv`：对应overall的完整对话，结构为`dialogue_id/source/source_uid/original_dialogue_id/meta/dialogue`，其中 `meta` 和 `dialogue` 列保存 JSON，按档位读回后可用于后续转换。每轮仅保留 speaker 和 text。
- `manifest.json`：配置/文件指纹、ID来源映射、总数、当前运行状态及完成/失败/待处理数量。运行中数量每100条刷新，结束时精确刷新。

每条完成后立即追加并持久化model_outputs，同时更新分数和档位文件。model_outputs是唯一恢复依据；恢复时重建派生文件，跳过成功项，重试失败项。结束时各文件按ID排序，model_outputs整理为每个已完成case一条最终记录。硬中断留下的不完整尾行可恢复，文件中部损坏则明确报错。

配置、prompt、few-shot、模板、模型配置/索引/tokenizer或输入文件发生变化时，不允许混入旧结果，需选择新输出目录。模型网络/格式错误最多重试两次；配置类HTTP错误停止任务。未解决的失败不会被分到任何分数档，任务状态保持incomplete/error。

接口请求保留`include_reasoning=true`，让vLLM 0.29正常处理思考与JSON约束的分界；客户端只提取最终content，不提取或保存reasoning。该版本不能通过`include_reasoning=false`实现这里的“不保存思考”。收到stop但content为空时进入有限重试，不从reasoning中提取或猜测分数；重试种子依次为配置seed、seed+1、seed+2（按32位取模），不改变预算。连续8条case重试后仍失败才停止，避免把系统性问题扩散到全库。重试旧失败case时按本次处理数量每100条更新进度。

输入在启动前用本地模型tokenizer检查，包含system/few-shot/template后最多28672 tokens，超限不截断。`--prepare-only`可只做输入与ID准备，不调用模型。输出目录使用进程锁，防止两个写入者并发破坏文件。

## 验证

```bash
python3 -m unittest generation.filter.test_filter -v
```

覆盖原ID冲突、跨文件重复、原文保持、格式范围、reasoning丢弃、重试、成功项跳过、失败项恢复、残缺尾行恢复、身份校验、配置指纹冲突、目录互斥，以及与50例实验完全相同的prompt/few-shot消息。
