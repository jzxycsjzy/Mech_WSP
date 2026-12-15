# 新实验的资源与配置入口

这里提供从公开原始 Qwen3-1.7B 启动新实验的入口。历史实验的配置和结果位于 [`../reference/`](../reference/)，两者不能直接等同：新入口从第 1 题开始，保护池为空，不导入历史 seed checkpoint，也不跳过前 5 题。

## 固定协议

| 项目 | 新入口的设置 |
| --- | --- |
| 模型 | `Qwen/Qwen3-1.7B`，固定 revision，7 个必要文件逐一校验 SHA-256 |
| 数据 | 官方固定版本 IFEval 541 题；固定 TRAIN 379、DEV 0、TEST 162 |
| 顺序 | `ifeval_379_162.json` 的完整训练顺序，batch=1，默认 1 epoch |
| 可编辑层 | 从 0 开始计数的 12、13、14 层 |
| 验收 | 新目标通过；当前历史保护范围内总失败数 ≤1；不用 DEV |
| 保护对象 | 已处理且通过的题，包括原本通过而跳过编辑的题 |
| 历史范围 | 默认全部历史；可指定最近 N 题，如 3、5、10、20、30 |
| 推理与归因 | vLLM 批量生成；共享 Transformers/Attn-LRP 用于编辑内推理与现场归因 |
| 父节点选择 | 事件触发；当前正式 checkpoint（incumbent）累计 5 次有效失败触发选择 |

`--history-window full` 和 `--history-window 10` 分别生成全部历史保护与 recent10 保护设置。窗口值是方法变量；两个新实验均从相同原始模型和空保护池开始，方便比较。固定 TEST 不参与编辑或验收。

**预算差异需明确报告：**新入口保留 canonical runner 的共享内部预算（7200 秒、200 rounds、300 tool calls、50 forward passes），初修与返修共用；它没有安装历史实验使用的外部每题编辑 900 秒 supervisor。`fresh_protocol.json` 会明确记录 `editing_wall_900_seconds_enforced: false`。若研究设计要求 15 分钟上限，须先实现并验证独立 supervisor，再开始训练；不能将本入口直接称作历史 15 分钟协议的复现。

## 1. 重建公开资源

先按 [`docs/ENVIRONMENT.zh.md`](../../docs/ENVIRONMENT.zh.md) 建好三个环境。以下命令从仓库根执行，默认主环境为 `.venv`，数值环境为 `.venv-cpu`，vLLM 环境为 `.venv-infer`。

只准备完整原题、官方检查器、NLTK 英文分词资源，不下载模型：

```bash
source scripts/env.sh
.venv/bin/python scripts/prepare_assets.py
.venv/bin/python scripts/prepare_assets.py --check-only
```

需要完整原始模型时：

```bash
.venv/bin/python scripts/prepare_assets.py --model
.venv/bin/python scripts/prepare_assets.py --model --check-only
```

默认写入 `temp/assets/`，下载及库缓存留在仓库 `temp/`。`--assets-dir` 只能指向仓库 `temp/` 内的目录。`--model` 是显式下载开关，不会加载模型或开始训练；`--check-only` 只检查已有文件，不下载或写文件。已有文件与锁定内容不符时直接失败，不静默覆盖。准备阶段将本资源目录内的 4 个 NLTK 英文文件设为 `0644`、对应 4 级目录设为 `0755`；POSIX 检查会拒绝 group/world-writable 的文件或目录，以满足 NLTK 的安全加载要求。检查失败时重新运行准备命令修复这些资源权限，`--check-only` 本身不会修改权限，也不会触碰用户目录中的其他 NLTK 资源。

资源版本和哈希保存在 [`assets.lock.json`](assets.lock.json)：

- IFEval 和官方检查器来自 Google Research revision `0eebfd403ba438bfd14cb70b9b24a7745c997083`。完整原题 SHA-256 为 `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`。不要用内容不同的 HF 数据副本替代。
- 原始 Qwen3-1.7B revision 为 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`；模型分片、配置和 tokenizer 共 7 个文件全部校验。
- NLTK `punkt_tab` 由内容 SHA-256 锁定，只展开清单中的 4 个英文文件。其下载 URL 本身不是固定 Git revision；上游内容变化会导致检查失败，需要人工核实，不能自动更新清单。

仓库内的 21 条人工归因数据不代替完整 IFEval，也不用于自动推断本协议的训练/测试划分。其来源和范围见 [`docs/DATA.zh.md`](../../docs/DATA.zh.md)。

## 2. 创建、校验配置

生成两份独立的新实验配置；这些命令不启动训练：

```bash
.venv/bin/python scripts/prepare_run.py --name fresh_full --history-window full --prepare-manifest
.venv/bin/python scripts/prepare_run.py --name fresh_recent10 --history-window 10 --prepare-manifest
```

脚本先校验资源和原始模型的全部哈希，再调用项目真正的 `load_settings`；`--prepare-manifest` 还调用 canonical `prepare`，冻结源码、模型、数据、检查器与数值运行时信息。这是配置/资产检查，不会把模型加载到 GPU，也不生成答案或调用编辑器。

每个目录包含 `editing.json`、`evolution.json`、`run_env.sh`、`fresh_protocol.json`、`commands.json`；使用 `--prepare-manifest` 时还包含 `manifest.json`。再次使用相同 `--name` 会失败，避免覆盖已有实验。

进一步用正式 CLI 校验 manifest：

```bash
source runs/fresh_full/run_env.sh
.venv/bin/python -m lrp_editing.cli evolution check --config runs/fresh_full/evolution.json

source runs/fresh_recent10/run_env.sh
.venv/bin/python -m lrp_editing.cli evolution check --config runs/fresh_recent10/evolution.json
```

没有使用 `--prepare-manifest` 时，应先执行：

```bash
source runs/fresh_full/run_env.sh
.venv/bin/python -m lrp_editing.cli evolution prepare --config runs/fresh_full/evolution.json
```

`check` 通过证明冻结的配置与本地资产匹配，不证明 GPU 解码、LRP 数值等价、Copilot 登录或目标 Astra 模型访问已通过真实运行验证。编辑器模型可用 `--editor-model` 显式指定；默认值为 `gpt-6-astra`，目标账号需能访问该模型。

### 可选：仅为验证复用外部只读输入

为避免在配置验证阶段重复下载模型或安装已有环境，可以显式指定外部模型和解释器，并启用 `--allow-external-inputs-for-validation`。这是 **validation-only** 模式，只用于 `prepare/check`；完整 LRP 运行仍要求模型和各解释器位于当前仓库内。

```bash
/path/to/existing/main-env/bin/python scripts/prepare_run.py \
  --name fresh_full_reuse \
  --history-window full \
  --model-dir /path/to/existing/Qwen3-1.7B \
  --numeric-python /path/to/existing/cpu-env/bin/python \
  --vllm-python /path/to/existing/vllm-env/bin/python \
  --allow-external-inputs-for-validation \
  --prepare-manifest
```

脚本检查模型、数值解释器、vLLM 解释器以及实际执行脚本的主解释器；虚拟环境的 Python 符号链接保留其 venv 路径。任一输入位于仓库外而没有上述开关时，配置生成会被拒绝。启用该开关后，`fresh_protocol.json` 记录 `validation_only: true`，`commands.json` 只提供准备和检查命令，不提供训练命令。

这些外部路径是只读输入，模型仍逐文件校验固定哈希；不会修改模型或向外部环境安装包。所有新配置、输出和缓存仍留在本 checkout 的 `runs/` 与 `temp/`，输出目录的符号链接不能逃逸仓库。这个选项不放宽 `lazy_graph.validate_replay_paths` 等主运行时的路径边界：通过配置检查不能承诺外部路径可用于完整 LRP。正式训练须在仓库内建立环境、下载模型，并以新的 run 名称重新生成正常配置。移植不依赖旧服务器目录。

## 3. 显式启动后台实验

完成 GPU、账号和预算配置检查，并确认 `fresh_protocol.json` 中 `validation_only: false` 后，才执行 `evolution run`。以下仅示范启动使用仓库内模型及解释器的 `fresh_full`；`prepare_assets` 和 `prepare_run` 均不会替用户执行这一操作。

```bash
nohup bash -c 'source runs/fresh_full/run_env.sh; exec .venv/bin/python -m lrp_editing.cli evolution run --config runs/fresh_full/evolution.json --run-id epoch1' \
  > runs/fresh_full/controller.log 2>&1 < /dev/null &
echo "$!" > runs/fresh_full/controller.pid
```

这使进程脱离当前终端输入，并忽略终端断开产生的 HUP。它不是自动重启或 900 秒限时 supervisor；服务器重启、进程异常或作业调度限制仍需单独管理。一次只启动预期的 runner；不要因为断开连接就再次运行启动命令而产生重复进程。

检查本地进程与日志：

```bash
ps -p "$(cat runs/fresh_full/controller.pid)" -o pid,ppid,lstart,etime,args
tail -n 40 runs/fresh_full/controller.log
```

接续已有 run、修改冻结配置或调整历史保护规则时，应按源码和事件账本完成一致性检查，不能复用本脚本的“新实验”入口覆盖运行目录。
