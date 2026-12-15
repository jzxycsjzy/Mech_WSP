"""Qwen3-only import surface; other upstream model adapters were not copied."""

def get_default_map(module):
    from . import qwen3

    if module is qwen3.modeling_qwen3:
        return qwen3.attnLRP
    raise ValueError("This extracted LXT subset supports dense Qwen3 only.")
