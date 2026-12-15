# 环境安装与重建

主编辑程序、vLLM 和数值沙箱使用三个独立的 Python 环境。这样可保留原实验中不同的 PyTorch/Transformers 版本，并确保数值工具无法使用 GPU。不要将三个 requirements 合并安装。

## 已核实的版本

2026-12-15 读取现有环境的包元数据和 `torch/version.py`，未修改正在训练的环境：

| 用途 | 本仓库目录 | PyTorch | Transformers | NumPy |
| --- | --- | --- | --- | --- |
| 主编辑、Transformers 推理、Attn-LRP | `.venv` | `2.10.0+cu128` | `4.57.6` | `2.5.4` |
| 批量生成、历史保护集及 TEST 生成 | `.venv-infer` | `2.9.0+cu128` | `4.57.3` | `2.2.6` |
| 数值编辑沙箱 | `.venv-cpu` | `2.15.0+cpu` | 不需要 | `2.5.4` |

vLLM 固定为 `0.11.2`，Copilot Python SDK 固定为 `1.0.2`。原服务器主环境使用 Python 3.12.3，另两个解释器使用 Python 3.12.12；新 bootstrap 统一要求 Python **3.12**，具体补丁版本会在环境检查中打印。

数值沙箱的硬性要求是 **CPU-only PyTorch + NumPy**。`2.15.0+cpu` 确实存在于原运行环境，但不是算法最低版本；这里固定它是为了保留已观察到的环境。它独立于主项目，因此不会与主项目的 `torch==2.10.0` 冲突。不要在 `.venv-cpu` 或 `.venv-infer` 中安装主项目。

`requirements/main.txt`、`vllm.txt` 等是可安装的核心版本约束。`requirements/observed_versions.json` 记录原三个环境的完整包版本，供排查差异使用，**不是 pip 输入文件或包含文件哈希的完整锁文件**。其余传递依赖由 pip 解析并通过 `pip check` 检查。旧项目的 CPU `uv.lock` 不代表当前训练环境，未沿用。

## Linux CPU 验证

准备 Linux x86_64 和带 `venv` 模块的 Python 3.12。在仓库根执行：

```bash
bash scripts/bootstrap.sh --cpu
source scripts/env.sh
```

可通过 `MECH_WSP_PYTHON=/path/to/python3.12` 指定基础解释器。脚本只在当前仓库创建 `.venv` 和 `.venv-cpu`，安装依赖、检查版本，并运行无需模型、数据或账号的合成 smoke。CPU 验证环境使用 `torch==2.10.0+cpu`；它检查代码和依赖，不证明 GPU 解码或数值结果与历史实验相同。此模式不安装 vLLM，不下载模型或完整 IFEval，也不启动训练。

已有环境只做检查：

```bash
bash scripts/bootstrap.sh --check
```

不要对正在执行实验的同一环境运行安装命令；为新交付使用独立 checkout。bootstrap 不安装系统 Python、GPU 驱动或系统软件包。

## CUDA / vLLM 环境

确认机器具有兼容 CUDA 12.8 wheel 的 NVIDIA 驱动，能正常运行 `nvidia-smi`。然后显式安装 GPU profile：

```bash
bash scripts/bootstrap.sh --gpu
source scripts/env.sh
bash scripts/bootstrap.sh --check
```

脚本从 PyTorch 官方 `cu128` 索引安装主环境和 vLLM 环境各自的 Torch，从官方 CPU 索引安装数值环境。必要时可用 `MECH_WSP_TORCH_CUDA_INDEX` / `MECH_WSP_TORCH_CPU_INDEX` 指向可用镜像；不要把镜像凭据写进仓库。wheel 不可用时安装会报错，不会静默换版本。

GPU 模式检查安装和 CUDA build 信息，**不会加载模型、启动 vLLM 引擎或占用显存做实验**。首次真实 GPU 运行仍需检查模型加载、greedy 生成和 LRP 的实际行为。原服务器曾使用特定 NVML 兼容目录；仓库不会复制驱动库或设置旧服务器的 `LD_LIBRARY_PATH`。驱动问题应在目标机器确认，不能把旧目录写入新配置。

不要执行旧 `external/debug_xai/requirements.txt` 来覆盖主环境；该文件是早期 Transformers 4.57.3 的参考记录。当前主安装入口以 `requirements/main.txt` 为准。

## 路径和缓存

`source scripts/env.sh` 从脚本位置确定仓库根，不依赖当前 shell 目录，也不读取 `.env` 或登录凭据。主要变量：

| 变量 | 位置 |
| --- | --- |
| `MECH_WSP_ROOT` | 当前仓库根 |
| `MECH_WSP_MAIN_PYTHON` | `.venv/bin/python` |
| `MECH_WSP_VLLM_PYTHON` | `.venv-infer/bin/python` |
| `LRP_NUMERIC_PYTHON` | `.venv-cpu/bin/python` |
| `HF_HOME` / `HF_HUB_CACHE` | `temp/huggingface/` / `temp/huggingface/hub/` |
| `TMPDIR`、pip、uv、Torch、Triton、CUDA 缓存 | `temp/` 下对应子目录 |
| `VLLM_CONFIG_ROOT` | `runtime/vllm_config/` |
| `NLTK_DATA` | `temp/assets/nltk/` |

生成配置时应使用 `scripts/prepare_run.py`，不要复制旧服务器的绝对路径：

```bash
.venv/bin/python scripts/prepare_run.py --help
```

正式训练要求模型和三个环境位于本 checkout，以满足 LRP 重建的路径边界。配置生成器允许用 `--model-dir`、`--numeric-python`、`--vllm-python` 配合 `--allow-external-inputs-for-validation` 复用本机已存在的外部只读输入，仅做 prepare/check；此模式记录 `validation_only=true` 并省略训练命令。输出、`vllm_work_dir`、数据/检查器下载及缓存仍保存在本 checkout。venv 不能直接搬运：解释器链接、脚本 shebang 和安装记录可能带有旧绝对路径，应重新创建。

主编辑代码依赖源码 checkout 中的 `external/AutoSaddler/src` 和 `external/debug_xai`。`env.sh` 已设置对应 `PYTHONPATH`。不要单独 pip 安装精简后的 AutoSaddler 目录，也不要用 PyPI 的另一个 `lxt` 覆盖仓库内的分支。

## 数据、权重与 HF

仓库只携带获准保留的 21 条人工归因样本及对应资料；模型、完整数据、运行输出和下载缓存由本地生成。统一资源入口：

```bash
.venv/bin/python scripts/prepare_assets.py --help
```

使用资源清单锁定的模型版本和数据文件：

```bash
.venv/bin/python scripts/prepare_assets.py --model
.venv/bin/python scripts/prepare_assets.py --model --check-only
```

`--model` 下载清单中固定 revision 的 Qwen3-1.7B；默认资源目录为仓库内的 `temp/assets/`，NLTK 对应 `temp/assets/nltk/`。脚本校验既有文件，不把可变的 HF `main` 当成冻结版本。

本轮 full-history / recent10 的实际 541 条原题及官方检查器均来自 Google Research 固定 revision `0eebfd403ba438bfd14cb70b9b24a7745c997083`。完整原题 SHA-256 为 `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`，已与该 revision 的下载内容逐字节核对。早期迁移文档提到的 HF `google/IFEval` revision `966cd895...` 不代表本轮实际训练文件；本仓库使用资源清单中核实的 Google 固定文件重建，不混用两版原题。

`env.sh` 不强制联网或离线。已设置 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` 时，下载前需显式关闭；正式推理可配置 `local_files_only=true`。vLLM worker 使用本地模型，并自行开启离线加载。下载数据与 NLTK `punkt_tab` 不应产生新的 Git 跟踪文件。

## 数值沙箱和 Copilot

环境脚本默认 `LRP_NUMERIC_SANDBOX=landlock`，与现有服务器一致。目标 Linux 需要支持所用的 Landlock/seccomp 限制；不支持时实现会拒绝执行。可在来源文件前设置 `LRP_NUMERIC_SANDBOX=bwrap` 使用已安装的 bubblewrap。bootstrap 不通过 sudo 安装系统工具。可运行已有沙箱测试检查该主机：

```bash
source scripts/env.sh
.venv/bin/python -m pytest -q tests/test_numeric_landlock.py
```

Copilot SDK 与 Copilot CLI 是两个组件。安装兼容的 GitHub Copilot CLI 后，由用户自己在交互终端运行 `copilot` 并用 `/login` 完成认证，确认账号能访问所配置的 Astra 模型。认证由 CLI 管理；不要复制旧服务器的登录目录、token、`.env` 或私钥进入仓库。`env.sh` 不改写 `HOME`、认证目录或认证变量，安装和 smoke 也不会尝试登录。

如选择可选的 OpenAI 兼容传输，在运行终端设置配置所引用的环境变量，例如 `ASTRA_API_KEY`；不要把值写进 JSON 配置、脚本或提交记录。未配置编辑账号时，数据准备、代码测试和合成 smoke 仍可执行。

## 可选 neurotrace

独立 neurotrace 工具不是主流程的运行时依赖，本次未纳入仓库。主流程使用保留在 `external/debug_xai/` 中的 Attn-LRP 分支。neurotrace 原环境要求 Transformers 5.22.2，且其来源副本没有确定的发布许可证；不能把它的依赖混装进主流程，也不因同一工作目录中曾存在该工具而假定它是运行所需组件。
