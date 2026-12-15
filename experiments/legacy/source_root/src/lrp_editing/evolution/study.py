import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .settings import load_settings, prepare, validate_prepared, write_json4


def load_study(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    if (
        set(value) != {"schema", "output_root", "arms"}
        or value["schema"] != "lrp-evidence-study/v1"
    ):
        raise ValueError("Invalid evidence study configuration")
    if [arm.get("name") for arm in value["arms"]] != ["with_lrp", "without_lrp"]:
        raise ValueError("Study requires ordered with_lrp and without_lrp arms")
    arms = []
    for arm in value["arms"]:
        if set(arm) != {"name", "config", "run_id"} or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", arm["run_id"]
        ):
            raise ValueError("Invalid study arm")
        settings = load_settings(path.parent / arm["config"])
        arms.append({**arm, "settings": settings})
    first, second = [arm["settings"] for arm in arms]
    if first.artifact_root is None or second.artifact_root is not None:
        raise ValueError("Only the with_lrp arm may have an attribution cache")
    if first.editing != second.editing:
        raise ValueError("Both arms must use identical editor, tools, budgets and generation")
    excluded = {"artifact_root", "manifest_path"}
    if {k: v for k, v in first.resolved().items() if k not in excluded} != {
        k: v for k, v in second.resolved().items() if k not in excluded
    }:
        raise ValueError("Study arms may differ only in attribution cache and manifest path")
    if first.epochs != 6 or first.milestone_epochs != (4, 6):
        raise ValueError("This study requires a four-epoch milestone followed by two more epochs")
    if arms[0]["run_id"] == arms[1]["run_id"]:
        raise ValueError("Control must have an independent run directory")
    root = (path.parent / value["output_root"]).resolve()
    model_root = Path(first.editing.model.name_or_path).resolve()
    if root.is_relative_to(model_root) or model_root.is_relative_to(root):
        raise ValueError("Study output must be separate from original model weights")
    return root, arms


def summarize_study(root, arms):
    summaries, milestones, before_records = {}, {}, {}
    splits = None
    for arm in arms:
        name, settings = arm["name"], arm["settings"]
        run = settings.run_root / arm["run_id"]
        completed = json.loads((run / "completed.json").read_text())
        summary = json.loads((run / "comparison/summary.json").read_text())
        if (
            completed["status"] != "completed"
            or completed["iterations"] != settings.iterations
            or not summary["complete"]
            or summary["epochs"] != settings.epochs
        ):
            raise ValueError(f"{name} has not completed all epochs and paired test evaluation")
        manifest = json.loads((run / "resolved/splits.json").read_text())
        if manifest.get("settings") != settings.resolved():
            raise ValueError(f"{name} completed with different frozen settings")
        if completed.get("candidate_id") != summary.get("selected_candidate_id"):
            raise ValueError(f"{name} completion and test summary select different candidates")
        if splits is not None and splits != manifest["splits"]:
            raise ValueError("Study arm splits differ")
        splits = manifest["splits"]
        before_records[name] = [
            {"case_id": row["case_id"], "generation": row["generation"], "score": row["score"]}
            for row in json.loads((run / "comparison/before.json").read_text())
        ]
        if [row["case_id"] for row in before_records[name]] != splits["test"]:
            raise ValueError("Paired test outputs do not cover the frozen ordered test split")
        summaries[name] = summary
        milestones[name] = {
            str(epoch): json.loads((run / "milestones" / f"epoch_{epoch}.json").read_text())
            for epoch in settings.milestone_epochs
        }
    if before_records["with_lrp"] != before_records["without_lrp"]:
        raise ValueError(
            "Original-model test outputs differ between arms; investigate before comparing"
        )
    metric = "strict_prompt_accuracy"
    evidence, control = summaries["with_lrp"], summaries["without_lrp"]
    value = {
        "status": "completed",
        "epochs": 6,
        "milestone_epochs": [4, 6],
        "split_counts": {key: len(ids) for key, ids in splits.items()},
        "same_baseline_outputs_verified": True,
        "test_used_for_optimization": False,
        "arms": summaries,
        "milestones": milestones,
        "lrp_minus_no_lrp_test_percentage_points": 100
        * (evidence["after"][metric] - control["after"][metric]),
        "interpretation": "One paired study with automatic IFEval checks; no significance claim.",
    }
    write_json4(root / "summary.json", value)
    lines = [
        "# 延长迭代与LRP对照结果",
        "",
        "两组均从同一原始模型出发，使用同一21题训练集、50题dev和470题test。",
        "实验组保留已有编辑历史继续运行；对照组从原始模型独立运行，不继承实验组权重或经验。",
        "两组都完成4个epoch，再继续2个epoch。test只在第6个epoch结束、模型按dev锁定后使用。",
        "",
        "| 组别 | 4 epoch dev | 6 epoch dev | 原始test | 最终test | test变化（百分点） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in (("with_lrp", "提供历史LRP"), ("without_lrp", "不提供LRP")):
        summary = summaries[name]
        lines.append(
            f"| {label} | {milestones[name]['4']['development_score']:.2%} | "
            f"{milestones[name]['6']['development_score']:.2%} | "
            f"{summary['before'][metric]:.2%} | {summary['after'][metric]:.2%} | "
            f"{summary['deltas'][metric]['percentage_points']:+.2f} |"
        )
    lines += [
        "",
        "最终test上，提供LRP减去不提供LRP："
        f"{value['lrp_minus_no_lrp_test_percentage_points']:+.2f}个百分点。",
        "这是单次运行的比较，不把自动检查器的通过率等同于完整语义质量或统计显著性。",
        "LRP只在原始父模型与历史回答匹配时可用；修改后父模型没有在线重算LRP。",
        "",
    ]
    for arm in arms:
        run = arm["settings"].run_root / arm["run_id"]
        lines.append(f"- {arm['name']}完整逐题before/after：`{run / 'comparison/comparison.json'}`")
        lines.append(f"- {arm['name']}单组报告：`{run / 'comparison/report.md'}`")
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return value


def run_study(config_path):
    root, arms = load_study(config_path)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This paired study is already active") from error
        resolved = {
            "schema": "lrp-evidence-study/v1",
            "arms": [
                {
                    "name": arm["name"],
                    "run_id": arm["run_id"],
                    "settings": arm["settings"].resolved(),
                }
                for arm in arms
            ],
            "execution": "sequential; one GPU model process at a time",
        }
        path = root / "resolved.json"
        if path.exists() and json.loads(path.read_text()) != resolved:
            raise ValueError("Study settings changed on resume")
        write_json4(path, resolved)
        manifests = [prepare(arm["settings"]) for arm in arms]
        if manifests[0]["splits"] != manifests[1]["splits"]:
            raise ValueError("Study splits differ")
        completed_arms = []
        child = None
        try:
            for arm in arms:
                settings = arm["settings"]
                run = settings.run_root / arm["run_id"]
                run.mkdir(parents=True, exist_ok=True)
                state = {
                    "status": "running",
                    "current_arm": arm["name"],
                    "completed_arms": completed_arms.copy(),
                    "queued_arms": [
                        item["name"]
                        for item in arms
                        if item["name"] not in completed_arms and item["name"] != arm["name"]
                    ],
                    "coordinator_pid": os.getpid(),
                    "run_dir": str(run),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                write_json4(root / "progress.json", state)
                if shutil.disk_usage(root).free < 8 * 1024**3:
                    raise RuntimeError("Less than 8 GiB free before starting the next study arm")
                if (run / "completed.json").exists():
                    validate_prepared(settings)
                    frozen = json.loads((run / "resolved/splits.json").read_text())
                    if frozen.get("settings") != settings.resolved():
                        raise ValueError(f"{arm['name']} completed with different frozen settings")
                else:
                    command = [
                        sys.executable,
                        "-u",
                        "-m",
                        "lrp_editing",
                        "evolution",
                        "run",
                        "--config",
                        str(settings.config_path),
                        "--run-id",
                        arm["run_id"],
                    ]
                    with (run / "driver.extended.log").open("a") as log:
                        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                        state["child_pid"] = child.pid
                        write_json4(root / "progress.json", state)
                        code = child.wait()
                    child = None
                    if code != 0:
                        raise RuntimeError(
                            f"{arm['name']} exited {code}; inspect {run}/driver.extended.log"
                        )
                result = json.loads((run / "completed.json").read_text())
                if result["status"] != "completed" or result["iterations"] != settings.iterations:
                    raise ValueError(f"{arm['name']} did not finish its full epoch budget")
                completed_arms.append(arm["name"])
            summary = summarize_study(root, arms)
            result = {
                "status": "completed",
                "completed_arms": completed_arms,
                "summary": str(root / "summary.json"),
                "report": str(root / "report.md"),
                "lrp_minus_no_lrp_test_percentage_points": summary[
                    "lrp_minus_no_lrp_test_percentage_points"
                ],
            }
            write_json4(root / "completed.json", result)
            write_json4(root / "progress.json", result)
            return result
        except BaseException as error:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            write_json4(
                root / "progress.json",
                {
                    "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                    "completed_arms": completed_arms,
                    "error": f"{type(error).__name__}: {error}",
                    "resume_command": f"{sys.executable} -m lrp_editing.evolution.study --config "
                    f"{Path(config_path).resolve()}",
                },
            )
            raise


def main():
    parser = argparse.ArgumentParser(description="Run matched six-epoch LRP and no-LRP experiments")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_study(args.config), ensure_ascii=False, indent=4))


if __name__ == "__main__":
    main()
