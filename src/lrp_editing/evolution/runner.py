import fcntl
import os
import re
import shutil

from ..editor_policy import require_current_editor
from .settings import load_settings, prepare, validate_prepared
from .upstream import activate


def execute(config_path, *, action, run_id=None):
    settings = load_settings(config_path)
    if action in ("run", "extend"):
        require_current_editor(settings.editing.editor)
    if action == "prepare":
        manifest = prepare(settings)
        return {
            "status": "prepared_only",
            "manifest": str(settings.manifest_path),
            "counts": manifest["counts"],
            "epochs": settings.epochs,
            "iterations": settings.iterations,
            "experiment_started": False,
        }
    manifest = validate_prepared(settings)
    activate(settings.autosaddler_root)
    if action == "check":
        return {
            "status": "ready",
            "counts": manifest["counts"],
            "epochs": settings.epochs,
            "iterations": settings.iterations,
            "experiment_started": False,
        }
    if (
        action not in ("run", "extend")
        or not run_id
        or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id)
    ):
        raise ValueError("run/extend requires a safe --run-id")
    if (
        action == "run"
        and settings.editor_transport == "openai"
        and not os.environ.get(settings.editing.editor.api_key_env)
    ):
        raise ValueError(f"Set {settings.editing.editor.api_key_env} before running the editor")
    if action == "run" and settings.editor_transport == "copilot" and not shutil.which("copilot"):
        raise ValueError("Install and log into Copilot CLI before running")
    import torch

    from .comparison import compare_test
    from .provider import AstraProvider
    from .runtime import EditingHost
    from .settings import write_json4
    from .staging import extend_run, install_milestones

    torch.set_num_threads(settings.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run_dir = settings.run_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This evolution run is already active") from error
        if action == "extend":
            return extend_run(settings, manifest, run_dir)
        host = EditingHost(settings, manifest, run_dir)
        try:
            engine = host.build_engine(AstraProvider(host))
            install_milestones(host, engine)
            result = engine.run()
            if result.iterations != settings.iterations:
                raise RuntimeError(f"Optimization did not complete all {settings.epochs} epochs")
            checkpoint = host.space.export_selected(result.selected_candidate_id)
            comparison = ({} if settings.history_only_acceptance
                          else compare_test(host, result, engine.scenario.test_cases))
            validate_prepared(settings)
            output = {
                "status": "completed",
                "run_dir": str(run_dir),
                "iterations": result.iterations,
                "epochs": settings.epochs,
                "development_score": result.development_score,
                "test_score": result.test_score,
                "immutable_sources_verified": True,
                **checkpoint,
                **comparison,
            }
            write_json4(run_dir / "completed.json", output)
            write_json4(run_dir / "progress.json", output)
            return output
        finally:
            host.weights.reset()
            host.backend.reload_weights(host.weights.revision)
