# 后端切换时期的图产物审计参考

`continuation.py` 逐字保留自冻结 release：

```text
runs/qwen17_history_recent10_20261214/verified_implementation/continuation.py
SHA-256: eb2e510389293dc702cf140453224fee399baeab8e7465679afc964eba00988f
大小: 14980 bytes
```

这是历史后端切换/续接时使用的只读证据审计模块，包含对图清单、矩阵文件、候选身份、重建配方及已完成片段的完整性检查。它不是训练启动器，也不会在导入时启动工作进程、加载模型或恢复实验。历史审计函数仍有原阶段的数据和完整性假设，不能据此把任意新运行认证为原历史实验。

本仓库的 `tests/test_continuation_graph_audit.py` 从本目录导入模块，仅用临时目录中的合成证据调用 `sha`、`validate_graph_artifacts` 与 `audit_segment`，验证校验函数。测试不会读取原项目目录或触发真实续训。原来的测试依赖 release 上层 `continuation.py`；交接布局将依赖显式收进仓库，避免 clone 后仍向仓库外查找文件。

本目录不含历史权重、原始回答、活跃控制状态或可执行恢复助手。现场实验的后台编排说明见相邻的 [full-history 参考](../full_history/README.zh.md)。
