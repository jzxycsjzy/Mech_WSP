# 数据说明

仓库只包含曾用于人工归因研究的 **21 条 IFEval 样本**及轻量历史标注。样本、标注、来源说明和许可证合计约 35 KiB；完整训练集、测试集和模型权重由使用者另行下载。

| 路径 | 内容 |
| --- | --- |
| [`data/ifeval_manual21/input_data.jsonl`](../data/ifeval_manual21/input_data.jsonl) | 21 条官方格式样本，保留原始行字节 |
| [`data/ifeval_manual21/annotations.jsonl`](../data/ifeval_manual21/annotations.jsonl) | 与这 21 条样本一一对应的轻量历史标注 |
| [`data/ifeval_manual21/provenance.json`](../data/ifeval_manual21/provenance.json) | 样本 ID、来源版本、文件 SHA-256、字段含义和排除范围 |
| [`data/ifeval_manual21/LICENSE`](../data/ifeval_manual21/LICENSE) | 上游 IFEval 的 Apache-2.0 许可证文本 |

21 个样本 ID 为：

```text
16, 152, 301, 332, 337, 374, 1001, 1012, 1098, 1147, 1242,
1300, 1508, 1516, 1580, 1627, 1944, 1954, 3204, 3256, 3272
```

每条样本只含 `key`、`prompt`、`instruction_id_list`、`kwargs` 四个官方字段。`instruction_id_list` 和 `kwargs` 按位置对应；空字典和参数值保留原样。输入文件共 9,727 字节，SHA-256 为 `92d93e39b50c5956d0b885e28fbd48f19b5e39bccd09100476d8d7bfbd67da94`。

轻量标注保留人工归因记录中的指令短语、对比 token 原串、错误前缀的字符数与哈希，以及原归因文件哈希和模型信息。它们用于说明当时关注的约束和归因目标，不直接决定当前模型的编辑位置：**现场 LRP 必须使用当前权重和当前生成结果重新计算**。

`instruction_phrases` 是自然语言指令片段，不是官方约束 ID。`contrast_token_raw` 完整保留源字符串，包括其中可能存在的引号，不应未经解析直接当作 tokenizer 的 token ID。`failure_prefix_char_count` 是 Python `len()` 计算的 Unicode 字符数，不是字节数或 token 位置；对应的前缀文本和旧回答没有打包，不能据此恢复完整旧轨迹。

原始 21 个归因 JSON 共 155,627,822 字节，包含多个模型的图、热图和生成结果；这些大文件仍保留在原实验工程的 `ifeval_attributions_21/` 中。本仓库不包含历史图或矩阵、图片、完整旧回答、top-k rollout、缓存、checkpoint，以及原迁移清单中的机器名或绝对路径。

## 与历史实验的关系

这 21 条样本与早期 2026-11-07／2026-11-10 evolution 实验的 21 条训练样本集合相同。当时 `batch_size=3`，每个 epoch 为 7 批。

**它们与后来的 `typed_edit_v9` 和 2026-12-02 分层实验中的“7 批 × 3 条”训练集不同。** 后者使用 `1001622`、`1000497` 等 ID 的另一组合成样本，两个训练样本集合的 ID 交集为零。不能用本目录的 21 条样本冒充该轮分层实验的训练数据；这些合成样本的正文未纳入仓库。

本目录的 21 条样本中，`337`、`1001`、`1098`、`1147`、`1516` 同时属于历史固定的 162 题测试集合。它们已经被人工查看和分析，因此本目录是研究示例集，不是新的盲测集。若保留其他实验的 split ID 列表，它们只是划分协议，不代表仓库另含对应题目正文或回答。

## 重建完整 IFEval 数据

当前 full-history／recent10 实验使用的 541 条输入，与 Google Research 固定版本的文件逐字节相同：

- 版本：`0eebfd403ba438bfd14cb70b9b24a7745c997083`
- [固定版本下载地址](https://raw.githubusercontent.com/google-research/google-research/0eebfd403ba438bfd14cb70b9b24a7745c997083/instruction_following_eval/data/input_data.jsonl)
- 字节数：`207111`，文件末尾有换行
- SHA-256：`67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`

这 541 个唯一 ID 与现有 379 TRAIN／162 TEST 划分的并集完全相同，两个划分互不重叠。下载文件应放在被 Git 忽略的缓存或数据目录中；依据固定 split ID 和顺序生成运行输入，不要把完整数据提交进仓库。

HF `google/IFEval` 的版本 `966cd89545d6b6acfd7638bc708b98261ca58e84` 与上述历史文件有一处题目正文差异：case `2785` 将“至少 3 个占位符”改成“至少一个占位符”，检查器参数仍要求 3 个。其文件 SHA-256 为 `6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2`，不能当作历史协议的相同输入。复现实验时应使用上面的 Google Research 固定文件，避免静默切换版本。

IFEval 上游采用 Apache-2.0，许可证已随样本保留。轻量标注来自本项目的归因研究，并非 Google 发布的标注；原归因目录没有单独的标注许可证声明，本文不为其另行指定许可。
