# Mech_WSP

用 Astra / AutoSaddler 在权重空间编辑 Qwen3，以当前权重上的 Debug-XAI / AttnLRP 归因辅助诊断，并用 IFEval 官方检查器验收。

**交接入口：[HANDOFF.zh.md](HANDOFF.zh.md)。** 它说明方法、代码地图、数据来源、环境重建、运行步骤与历史实验的复现边界。

| 内容 | 入口 |
| --- | --- |
| 完整方法与验收规则 | [docs/METHODS.zh.md](docs/METHODS.zh.md) |
| 实验沿革、对照与结论边界 | [docs/EXPERIMENTS.zh.md](docs/EXPERIMENTS.zh.md) |
| 21 条人工归因数据与完整数据重建 | [docs/DATA.zh.md](docs/DATA.zh.md) |
| 安装、CUDA、vLLM、Copilot | [docs/ENVIRONMENT.zh.md](docs/ENVIRONMENT.zh.md) |
| 交接时的运行状态 | [docs/STATUS.zh.md](docs/STATUS.zh.md) |
| 第三方来源与许可证 | [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |

本包主实现取自最新冻结的 recent10 release，支持全历史保护和可配置历史窗口。移植只调整包名、环境版本与工作根路径等交接事项，未改动正在运行的原实验。原始源码 SHA 清单在 [docs/provenance/source_snapshot.json](docs/provenance/source_snapshot.json)。

Git 中仅保留 21 条人工归因样本和轻量标注、协议 ID/顺序、代码和文档。模型权重、其他样本正文、历史回答、张量补丁、归因矩阵和运行日志均不包含。完整 IFEval 与模型通过下载脚本重建；**下载数据应使用记录的 Google Research 固定版本，不能直接用内容不同的 HF 版本替换。**

当前历史实验的条件为 Qwen3-1.7B FP32、batch=1、379 TRAIN、固定 162 TEST、无 DEV、只可写零基 L12/13/14；目标 strict 通过且保护范围内总失败数 ≤1 才接受。完整 900 秒墙钟限制由历史 campaign 的外部监督器实现；通用 CLI 单独运行不等价于这个完整协议。

Linux 下先阅读环境说明，再执行：

```bash
bash scripts/bootstrap.sh --gpu
source scripts/env.sh
python scripts/prepare_assets.py --help
python scripts/prepare_run.py --help
lrp-edit --help
```

`--cpu` 仅用于轻量检查，不代表能在 CPU 上经济地运行当前实验。安装和资产下载不会自动开始训练；现有服务器实验继续在原目录运行。
