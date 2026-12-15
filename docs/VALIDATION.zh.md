# 交接验证记录

日期：2026-12-15。验证对象为新 `/data/rongyuan/Mech_WSP`，运行中的旧实验未被改动。

## 来源和移植改动

主实现来自 recent10 的已冻结 release。175 份原始来源文件均在包内；原始 SHA 见 [source_snapshot.json](provenance/source_snapshot.json)，交接修改的 SHA 见 [handoff_changes.json](provenance/handoff_changes.json)。

交接仅调整：包名、主 Transformers 版本记录、根据本 checkout 确定 vLLM/LRP 工作根、独立测试的引用路径，以及历史 GPU 预检需要显式传入根目录。旧独立 Debug-XAI requirements 加了历史用途说明。编辑逻辑、权重权限、官方评分和接受策略没有因交接而修改。

另保留57份历史实验/分析源码及正常后台编排参考，每份有来源哈希。它们只做语法与内容校验，未作为可移植默认入口运行。`.gitattributes` 保留冻结文件的原始换行字节，避免 Git 自动换行破坏来源 SHA。

## 已执行的验证

- 主程序明确从新目录导入；工作根解析为新目录。使用原服务器已安装的主环境只读执行，版本为 Torch 2.10.0+cu128、Transformers 4.57.6；`CUDA_VISIBLE_DEVICES` 为空，并限制 CPU 线程。
- 对 `tests/` 与 `external/debug_xai/tests/` 执行完整 pytest。首次有效完整运行为 **533 passed、1 failed、140 subtests passed**；唯一失败为新下载 NLTK 文件受服务器 umask 影响具有组写权限，被 NLTK 3.10.4 拒绝。下载器修正自己生成的四个资源文件权限后，官方检查器两项测试重跑为 **2 passed**；因此原534项测试均已有通过结果。没有修改检查器规则、跳过失败测试或调整全局 NLTK 设置。
- 执行数据下载脚本及只读复核：541 条输入、固定官方检查器、四份 NLTK 英文资源均按锁定 SHA 验证；完整输入 SHA 为 `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`。运行资产在 Git 忽略目录中。
- full 和 recent10 两种配置均通过真正的 `load_settings`、manifest `prepare` 与 CLI `check`：379/0/162、379 个新事务、空初始保护池、无历史种子导入。复用本机旧基座的七个文件仅做只读哈希校验，不加载模型。最终入口明确把这种外部输入模式标为 validation-only，不输出训练命令。
- 合成编辑 smoke 通过，涵盖参数修改及配对验收；它是合成工具测试，不是 IFEval 成绩。
- Python 源码语法、两个 Bash 脚本语法、协议划分唯一性/不相交、21条输入与标注对应及来源 SHA 均检查；另验证新入口的路径限制和损坏资产拒绝行为。
- 打包清单只允许 `data/ifeval_manual21/` 的四个数据文件；检查无模型张量、其他真实数据正文、日志、缓存、虚拟环境和已知私钥/token 格式。检查 canonical 的 `external/**/models/` 源码没有被权重目录忽略规则误排除。

## 验证范围

本次未重新安装三套完整环境，未在新仓库加载 GPU 模型、启动真实 vLLM 服务或调用 Copilot 编辑器，也未启动新的训练。bootstrap 的安装步骤经过语法和版本审计，完整从零安装仍需接手者在目标机器执行。当前环境的完整包版本供核对，不能视作带全部 wheel 哈希的锁文件。

下载入口不默认下载模型；本次使用旧基座七文件与公开固定 revision 的清单进行核对。实际模型下载与 GPU 联调是重建实验的后续步骤。

通用 CLI 没有自动接入历史 900 秒外部 supervisor；历史参考代码没有被运行。这里的验证不等于复现旧实验轨迹、取得同样 TEST 分数或证明某个算法结论。
