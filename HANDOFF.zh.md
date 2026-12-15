# Mech_WSP 项目交接

交接日期：2026-12-15。服务器交付目录：`/data/rongyuan/Mech_WSP`；Git 仓库：<https://github.com/jzxycsjzy/Mech_WSP>。

## 1. 先理解项目在做什么

项目研究的是：能否借助模型内部归因，让编辑代理直接修改少量参数，修复指令遵循错误，并控制对已有能力的损伤。这里的训练不是传统的梯度微调。Astra 分析输出与归因、调用参数工具；AutoSaddler 管理候选与分支；官方 IFEval 检查器决定通过与否。

当前方法逐题处理。原本通过的题直接跳过并进入历史记录；失败题触发编辑。新题修好后检查历史保护范围，发现退化则累积返修约束。同一候选满足目标和历史阈值才接受，失败则保留正式 checkpoint。当前没有 DEV 验收；历史池失败总数容忍 1 题。详见 [METHODS](docs/METHODS.zh.md)，不要把早期 DEV 模式与当前规则混用。

## 2. 交付内容与代码地图

| 路径 | 职责 |
| --- | --- |
| `src/lrp_editing/cli.py`、`config.py` | 命令入口及通用模型、数据、工具配置 |
| `src/lrp_editing/evolution/` | Astra 接入、在线归因、累积返修、持久预算、评估与演化集成 |
| `src/lrp_editing/templates/` | 编辑、机制分析、LRP 回溯提示 |
| `src/lrp_editing/hybrid_backend.py`、`vllm_*` | 共享 Transformers 编辑模型与独立 vLLM 批量生成 |
| `src/lrp_editing/weights.py`、`numeric.py` | 参数权限、切片、低秩修改与隔离数值执行 |
| `src/lrp_editing/evaluation.py`、`bootstrap.py` | 官方检查器封装与固定版本数据准备 |
| `external/AutoSaddler/` | 实际使用并扩展的 V2 引擎、DAG、策略、存储和提供者源码子集 |
| `external/debug_xai/` | 当前权重上的 AttnLRP、共享模型归因、选择性图重建、LXT 源码子集 |
| `external/mit_weight_space_prompt/` | 原始权重空间编程提示及来源声明 |
| `experiments/` | 固定协议 ID/顺序、历史编排与57份研究源码（分层、有无LRP、噪声、取反、随机列及迁移分析）；参考代码适配要求见各 README |
| `scripts/` | 本仓库环境与下载、配置准备入口 |
| `tests/` | 原项目的预算、保护、候选、共享模型和数值等测试 |
| `data/ifeval_manual21/` | 唯一随仓库发布的真实题目正文及轻量历史标注 |

实现以最新被冻结的 recent10 代码为准。它以可选参数支持全历史及最近窗口，不能用早期项目根目录旧 README 判断当前能力。来源哈希见 [source_snapshot.json](docs/provenance/source_snapshot.json)；交接改动和验证见 [VALIDATION.zh.md](docs/VALIDATION.zh.md)。

## 3. 数据和模型如何获得

先读 [DATA](docs/DATA.zh.md)。完整输入为 541 条，当前划分 379 TRAIN、162 TEST；ID/顺序清单随代码保存，题目正文重新下载。应使用 Google Research commit `0eebfd403ba438bfd14cb70b9b24a7745c997083`。不同 HF 快照中同一个 ID 的题目可能不同，不能只比较数量。

本包的人工 21 条来自最早人工归因流程，与后来 0.6B 分层实验的合成 21 条完全不同；人工 21 与固定 TEST 有 5 条重叠。因此它是诊断示例和人工信息保存包，不是可直接使用的独立训练/测试划分。标注记录原始对比 token 等信息，训练时仍须针对当前权重重新计算 LRP。155 MB 旧归因图和矩阵未上传。

Qwen3-1.7B 原权重从 HF 获取到本仓库内的忽略目录。权重下载与数据下载的具体参数以 `python scripts/prepare_assets.py --help` 和环境说明为准。保存下载 revision、模型/tokenizer 文件哈希以及生成配置。没有任何候选权重随 Git 发布。

## 4. 重建环境并开始一个新运行

完整命令在 [ENVIRONMENT](docs/ENVIRONMENT.zh.md)。主程序和 LRP 使用一个 Transformers 环境，vLLM 使用另一个环境，数值工具另有 CPU 沙箱。不要把三个环境的 torch 版本混装。

1. 在 Linux 服务器 clone 本仓库，进入仓库根目录。
2. 执行 `bash scripts/bootstrap.sh --gpu`，随后 `source scripts/env.sh`。所有虚拟环境和缓存均留在仓库中。
3. 按环境说明准备 Copilot CLI/SDK 的登录。认证由操作者配置，仓库不携带 token、SSH 私钥或登录缓存。
4. 下载固定数据、检查器、NLTK 和 HF 模型；先核对哈希，再生成新运行的配置。
5. 用 `lrp-edit evolution prepare` / `check` 验证数据清单、模型路径、可写层及保护策略；具体配置入口见 `scripts/prepare_run.py --help`。
6. 先运行 CPU 单元测试与小范围预检。GPU、vLLM 与 Copilot 的联调需在单独空闲设备上完成，不要复用正在训练的 GPU 直接启动第二份实验。
7. 通过预检后把命令交给服务器后台会话或服务，日志写进本仓库忽略目录。通用 CLI 提供内部预算；如果要求当前历史协议的每题 900 秒硬截止，必须接入并验证外部监督器，不能把会话超时参数视作等价替代。

本仓库提供可启动新研究运行的配置生成入口，以及真实 campaign 编排代码作为参考。后者绑定原运行的 readiness、事件、数据协议和保护种子，须按其 README 适配；**不能复制一次性恢复命令来初始化新实验，也不能直接运行历史控制器去接管原实验。**

## 5. 恢复既有实验与新运行的区别

当前历史比较不是从空白状态直接扫完 379 题：它保留了种子 `45d47`（case 3041）及五题前缀，从 case 2386 开始重放。full 与 recent10 使用同一历史起点和顺序。这些权重和事件不在 Git 中。

因此，仅 clone 本仓库可以重建工具链、输入和方法，并从 HF 基座开始一个新实验；**不能逐位复现 `751b` 等历史 checkpoint，不能直接恢复原实验进度。** 恢复历史运行还需原服务器的候选 manifest、tensor blobs、事件日志、预算、控制器状态、readiness/锁身份与对应配置。Astra 的搜索也不保证确定性重放。

要交接现有运行，先只读核对事件闭合边界、正式 incumbent、预算、operator pause、PID 的 boot/start 身份和原期限，再由授权操作者制定一次性恢复。不要重置预算、覆盖人工暂停、在已闭合 case 上重新编辑、借 TEST 选择模型，或跳过磁盘停止保护。原目录当前状态见 [STATUS](docs/STATUS.zh.md)。

## 6. 结果应该如何阅读

历史线索及证据限制在 [EXPERIMENTS](docs/EXPERIMENTS.zh.md)。0.6B 中间三层曾出现 83→90/162 的结果，但不能据此认定稳定泛化或直接预测 1.7B 扩展训练的收益。必须区分目标规则改善、非目标格式变化、随机扰动/反向/随机列对照、检查器边界和 checkpoint 选择效应。

Strict 按官方原答案检查；Loose 使用官方规定的若干清理版本再检查。两者都是形式约束指标，并非内容正确性评估。正式模型由训练接受策略决定，TEST 用来报告，不用来挑选候选。正在运行组尚未完成时，不把暂停期间的测试分数当最终结果。

## 7. 移交前后的日常工作

- 运行后检查事件是否前进、最新正式接受数、失败原因与预算是否正确闭合；正常超时拒绝不等于程序崩溃。
- 区分模型搜索失败与网络/认证/磁盘/评估缺失等基础设施故障。后者需保留证据后修复，不能用新预算掩盖旧事务。
- 分析接受率时同时记录跳过、进入编辑、目标修复、保护拒绝、超时、外层拒绝及成功接受；不要只数总 case。
- 每个比较条件固定模型、输入、顺序、可写层、预算、解码和评分版本。改变窗口或接受规则应作为新条件记录。
- 不自动清理原服务器数据。仓库忽略规则阻止常见大资产进入 Git，但每次提交仍应核对文件清单。

SSH key `id_ed25519_jzxycsjzy` 只用于本次仓库推送，不是项目运行依赖，不应复制到仓库或分享给接手者。
