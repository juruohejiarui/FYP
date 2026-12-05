# 病种分布标注

当前 stage1 流程见 [stage1 主文档](../docs/stage1.md)。本轮已取得 17,106 条通过校验的标签并传回本机，42 条缺标签的对话保留为病种未知，本次不补跑。下文服务、启动和恢复说明记录 DGX-e 当时的标注实现，不是当前数据准备步骤；本机仅同步 `labels.jsonl`，未同步模型输出、恢复 manifest 或远程派生统计。

本轮标注曾复用FP8服务，对已评分的全部17148条对话尝试增加病种主题标签，不改动质量评分或原文。代码、配置、prompt和114个固定类别位于本目录的`disease*`文件。

模型目录名称为Qwen3.8-27B-FP8；实际模型配置为`qwen3_5` / `Qwen3_5ForConditionalGeneration`，FP8。模型配置声明最大位置数262144，当时API的`max_model_len`为32768，服务使用32k上下文、8并发、24GiB KV缓存。

标注请求：thinking开启，low，思考上限512 tokens，总输出1024 tokens，温度0.2。输入限制28672 tokens；启动时用本地tokenizer检查完整prompt和对话，不截断。质量分数及来源层级不进入模型输入。主类别单选，最多两个附加类别；病名为自由提取名称，额外保留已有诊断、疑似、症状、一般咨询、行政咨询和无法判断的状态。证据必须为对话内连续原文。病种统计不表示临床诊断或医学正确性认证。

在DGX-e项目根目录执行：

```bash
bash generation/filter/start_disease.sh
```

启动screen `fyp-disease`，复用已运行的19198端口服务；若模型服务已关闭，先恢复相同FP8配置，等待API就绪后自动续跑病种标注，不重跑质量评分。已有端口或模型不匹配时明确退出，不停止其他服务。脚本不启动结果监控。只需脱离screen可按Ctrl-A D；暂停标注可向下列manifest中的PID发送SIGTERM，会等待在途请求保存后退出，不关闭共享模型服务。用同一启动命令恢复，成功case跳过，失败项重试，每条最多重试两次。8次连续最终失败停止任务。SIGKILL可能丢失在途case，未完成尾行可自动恢复。

输出在`generation/data/filtered/fp8_low1024_v1/disease_v1/`：

- `model_outputs.jsonl`：ID、来源、状态、最终模型content；不保存reasoning、完整HTTP响应或调用日志。
- `labels.jsonl`：完成后导出的主系统/类别/病名/状态/附加类别/原文证据，以及原始overall和ID。
- `distribution.json`：各分数的覆盖量、各系统/固定病种/提取病名/状态/附加类别计数与档内占比。
- `report.md`：完整系统和类别交叉表、各档主要类别和提取病名、诊断/疑似病例占比。
- `manifest.json`：指纹、输入token最大值、运行PID、成功/失败/待处理计数；每100条刷新，退出时精确刷新。

统计以主类别每条一次为口径，各档百分比分母为该档成功标注数；附加类别单列，不能与主类别相加。5分0条时不计算占比。主类别包含一般科普咨询，必须结合status理解。跨档稳定比较使用固定类别，提取病名可能有同义词和不同粒度，不当作统一医学编码。失败case不会伪造标签或计入成功分母。

`--pilot`使用独立输出目录`disease_v1_pilot`，从每个非空分数档随机抽取5条，共20条。全量执行不混用pilot结果。结束或暂停时生成派生文件；恢复以逐条持久化的model_outputs为准。配置、prompt、类别表、输入、模型配置或标注代码改变后需要新输出目录，防止混合口径。

验证：

```bash
python3 -m unittest generation.filter.test_disease -v
```
