import asyncio

from autosaddler.v2.core.attempts import EventEvaluationAttemptSink
from autosaddler.v2.core.ports import EvaluationContext
from autosaddler.v2.core.serde import evaluation_from, record

from ..evaluation import metrics, paired_comparison
from .runtime import EditingEvaluator
from .settings import write_json4


def summarize(before, after):
    if [row["case_id"] for row in before] != [row["case_id"] for row in after]:
        raise ValueError("Before and after must cover the identical ordered test cases")
    valid_before = [row for row in before if "score" in row]
    valid_after = [row for row in after if "score" in row]
    matched = [(a, b) for a, b in zip(before, after, strict=True) if "score" in a and "score" in b]
    paired = paired_comparison([a for a, _ in matched], [b for _, b in matched])
    complete = len(matched) == len(before)
    old, new = metrics(valid_before), metrics(valid_after)
    deltas = {}
    for key in old:
        if not key.endswith("_accuracy"):
            continue
        left, right = old[key], new[key]
        deltas[key] = {
            "percentage_points": 100 * (right - left) if complete else None,
            "relative_percent": 100 * (right - left) / left if complete and left else None,
        }
    return {
        "complete": complete,
        "requested_cases": len(before),
        "valid_before": len(valid_before),
        "valid_after": len(valid_after),
        "paired_valid": len(matched),
        "before": old,
        "after": new,
        "deltas": deltas,
        "paired": paired,
        "response_changed": sum(
            a.get("generation", {}).get("response") != b.get("generation", {}).get("response")
            for a, b in matched
        ),
        "invalid_case_ids": [
            a["case_id"]
            for a, b in zip(before, after, strict=True)
            if "score" not in a or "score" not in b
        ],
        "quality_indicators": {
            phase: {
                "empty_responses": sum(not r["generation"]["response"].strip() for r in rows),
                "length_limited": sum(r["generation"]["finish_reason"] == "length" for r in rows),
            }
            for phase, rows in (("before", valid_before), ("after", valid_after))
        },
        "interpretation": "Official automatic checks, not a guarantee of semantic answer quality.",
    }


def compare_test(host, result, test_cases):
    if not host.store.events_of_type("RunCompleted"):
        raise ValueError("Test comparison is forbidden before optimization and selected-model test")
    completed = host.store.events_of_type("TestEvaluationCompleted")
    if len(completed) != 1:
        raise ValueError("Expected exactly one completed selected-model test evaluation")
    edited = evaluation_from(completed[0].payload["evaluation"])
    case_ids = tuple(host.manifest["splits"]["test"])
    if edited.candidate_id != result.selected_candidate_id or edited.requested_case_ids != case_ids:
        raise ValueError("Selected-model test differs from the frozen selection or split")
    root = host.store.run_dir / "comparison"
    operation = f"{host.store.run_id}:post-optimization:baseline"
    context = EvaluationContext(
        run_id=host.store.run_id,
        operation_id=operation,
        iteration=None,
        purpose="test",
        split="test",
        repetitions=1,
        capture_traces=False,
        artifact_dir=root / "baseline",
        attempt_sink=EventEvaluationAttemptSink(
            store=host.store,
            evaluation_operation_id=operation,
            metrics_context={
                "candidate_id": host.seed_id,
                "split": "test",
                "evaluation_purpose": "test",
                "comparison_arm": "original",
            },
        ),
    )
    baseline = asyncio.run(
        EditingEvaluator(host).evaluate(
            host.space.seed(), test_cases, context, post_optimization_baseline=True
        )
    )
    write_json4(root / "baseline_evaluation.json", record(baseline))
    before = [host.read_artifact(row.output) for row in baseline.observations]
    after = [host.read_artifact(row.output) for row in edited.observations]
    summary = summarize(before, after)
    summary.update(
        {
            "selected_candidate_id": result.selected_candidate_id,
            "original_candidate_id": host.seed_id,
            "iterations": result.iterations,
            "epochs": host.settings.epochs,
            "split_counts": {key: len(ids) for key, ids in host.manifest["splits"].items()},
            "test_used_for_optimization": False,
        }
    )
    development = [
        evaluation_from(event.payload["evaluation"])
        for event in host.store.events_of_type("EvaluationCompleted")
        if event.payload["evaluation"]["split"] == "development"
    ]
    seed_dev = next(row for row in development if row.candidate_id == host.seed_id)
    summary["development"] = {
        "before": seed_dev.aggregate_score,
        "after": result.development_score,
        "note": "Development was used for model selection, not an independent test.",
    }
    write_json4(root / "before.json", before)
    write_json4(root / "after.json", after)
    pairs = [
        {"case_id": a["case_id"], "before": a, "after": b}
        for a, b in zip(before, after, strict=True)
    ]
    write_json4(root / "comparison.json", pairs)
    for pair in pairs:
        write_json4(root / "cases" / f"{pair['case_id']}.json", pair)
    write_json4(root / "summary.json", summary)
    lines = [
        f"# {host.settings.epochs}个epoch权重编辑：测试集前后对比",
        "",
        f"训练 {summary['split_counts']['train']} 题，dev "
        f"{summary['split_counts']['development']} 题，test {len(before)} 题；"
        f"已完成 {result.iterations} 次迭代。",
        "最终模型只按dev选择。先固定模型并结束优化，再完成test的编辑后评测和原始模型对照；"
        "没有用test挑版本或继续编辑。",
        "",
        "| 自动检查指标 | 编辑前 | 编辑后 | 变化（百分点） |",
        "| --- | ---: | ---: | ---: |",
    ]
    labels = {
        "strict_prompt_accuracy": "整题全部通过（strict）",
        "strict_instruction_accuracy": "单条指令通过（strict）",
        "loose_prompt_accuracy": "整题全部通过（loose）",
        "loose_instruction_accuracy": "单条指令通过（loose）",
    }
    if summary["complete"]:
        for key, label in labels.items():
            lines.append(
                f"| {label} | {summary['before'][key]:.2%} | {summary['after'][key]:.2%} | "
                f"{summary['deltas'][key]['percentage_points']:+.2f} |"
            )
        paired = summary["paired"]
        relative = summary["deltas"]["strict_prompt_accuracy"]["relative_percent"]
        lines += [
            "",
            f"新增通过 {len(paired['fixed_case_ids'])} 题；原先通过但现在失败 "
            f"{len(paired['regressed_case_ids'])} 题；净变化 {paired['net_fixed']:+d} 题。",
            "整题strict相对变化："
            + (
                f"{relative:+.2f}%。" if relative is not None else "编辑前为0，不能计算相对百分比。"
            ),
            f"回答文本发生变化：{summary['response_changed']}/{len(before)}。",
            "",
            f"新增通过ID：{paired['fixed_case_ids']}",
            f"退化ID：{paired['regressed_case_ids']}",
        ]
    else:
        lines += [
            "",
            f"评测不完整，不报告完整集合的提升幅度。异常ID：{summary['invalid_case_ids']}",
        ]
    lines += [
        "",
        "这些是官方自动检查结果，不代表未被检查器覆盖的内容、文体或事实要求都正确。",
        "完整问题、实际输入、原始回答、最终回答和各条指令的评分保存在下列JSON中；"
        "全部按indent=4格式化。",
        "",
        f"- 原始模型：`{root / 'before.json'}`",
        f"- 最终模型：`{root / 'after.json'}`",
        f"- 逐题并排对比：`{root / 'comparison.json'}`",
        f"- 数值汇总：`{root / 'summary.json'}`",
        f"- 最终检查点位置：`{host.store.run_dir / 'selected_checkpoint.json'}`",
        "",
    ]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")
    if not summary["complete"]:
        raise RuntimeError(f"Test comparison contains execution errors; inspect {root}")
    return {
        "report": str(root / "report.md"),
        "summary": str(root / "summary.json"),
        "test_strict_gain_percentage_points": summary["deltas"]["strict_prompt_accuracy"][
            "percentage_points"
        ],
    }
