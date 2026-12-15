# 交接时的实验状态

这是只读快照，**不是实时面板**。采集时间：2026-12-15 13:43:10 北京时间（05:43:10 UTC）。状态来自原 comparison 监控脚本及事件日志，不来自新仓库的推测。

| 项目 | 状态 |
| --- | --- |
| full-history | 后台运行正常；已完成 365 个重放事务，加 5 道前缀共 370/379 题 |
| 正在处理 | iteration 365，case 1776（iteration 从 0 开始） |
| 正式接受 | 7 次；最新 incumbent `sha256:751b6f71b553f38b4394cfa41f10b609b57f75542ec336d136f631bd92501262` |
| 当前冻结保护池 | 258 题 |
| 最近 10 题保护组 | 尚未启动，排在 full-history 完成及其最终 TEST 后 |
| comparison 后台序列 | 存活、running；无新的 operator pause |
| 项目挂载盘用户可用空间 | 107.99 GiB，仅作为采集时数值 |

`751b` 在先前人工暂停期间的固定 162 题测试为 Strict **111/162**、Loose **121/162**。这不是 full-history 完整训练结束后的最终 TEST，也不是用 TEST 挑出的最优模型。最终组结果需要从原运行目录读取，不能把此静态快照当作最终比较报告。

原运行目录：

- `/data/rongyuan/lrp_model_editing/runs/qwen17_history_only_20261212`
- `/data/rongyuan/lrp_model_editing/runs/qwen17_history_recent10_20261214`
- `/data/rongyuan/lrp_model_editing/runs/qwen17_history_window_comparison_20261214`

既定顺序：full-history 374 个重放事务（加五题前缀，共379题）完成 → 固定162题最终TEST → recent10从同一原种子及同顺序重训 → 同一TEST → 比较报告。两组均采用 FP32、batch1、1epoch、无DEV、仅层12/13/14、目标题strict通过、保护范围总失败≤1、每题编辑900秒墙钟上限。

原实验由服务器后台控制器与监督器运行，并有独立小时监控。交接整理没有重启、暂停或迁移其进程，也没有清理其 checkpoint。新 `/data/rongyuan/Mech_WSP` 是代码和文档交付目录，并不拥有原运行的锁或状态。

运行恢复记录、PID/start identity、只消费一次的恢复脚本及原预算仍以原服务器为准。历史恢复 helper 不能重新执行。新增人工暂停必须优先遵守；磁盘可用空间低于既定8GiB停止线时不能绕过。用户已取消主动磁盘清理与额外 caretaker，本交接不部署这些任务。
