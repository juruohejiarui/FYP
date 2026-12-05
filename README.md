# FYP
Final Year Project

当前医疗对话数据准备流程见 [Stage1：候选抽样、蓝本与人工演绎](generation/docs/stage1.md)。本轮从已评分的 2/3/4 分对话中分层抽取 2,500 条；转换蓝本与志愿者演绎在后续阶段开展。


## 生成与评测产物

筛选结果放在 `generation/data/filtered/`，抽样结果放在 `generation/data/random_seletct_stage1*/`，生成结果与断点放在 `generation/data/convert/`，生成音频放在 `generation/data/audio/`。Qwen 历史实验产物保留在对应的实验目录。上述产物、运行日志与 TensorBoard 数据由 Git 忽略。

仓库保留代码、配置和运行说明。可公开的汇总统计发布到 [GitHub Releases](https://github.com/juruohejiarui/FYP/releases)，逐条对话与推理记录保存在本地结果目录。
