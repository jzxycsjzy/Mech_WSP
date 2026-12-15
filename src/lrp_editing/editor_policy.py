"""Launch policy for new experiments; frozen historical checkpoints are read-only inputs."""


def require_current_editor(config):
    if config.prompt_template != "mechanism_v1":
        raise ValueError(
            f"Editor {config.prompt_template!r} is retired for new editing sessions. "
            "Use mechanism_v1 in a fresh run; historical checkpoints can still be evaluated."
        )


def experiment_tools(config):
    require_current_editor(config)
    from .mechanism import MechanismTools

    return MechanismTools
