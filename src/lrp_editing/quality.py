import re
from collections import Counter


def quality_flags(row):
    generation = row.get("generation", {})
    text = generation.get("response", "")
    prompt = row.get("input", {}).get("prompt", "")
    flags = []
    if not text.strip():
        flags.append("empty")

    def normalize(value):
        return re.sub(r"\W+", "", value).casefold()

    if prompt and normalize(text) == normalize(prompt):
        flags.append("request_only_echo")
    words = re.findall(r"\w+|[^\w\s]", text.casefold())
    grams = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
    if len(grams) >= 40 and len(set(grams)) / len(grams) < 0.35:
        flags.append("severe_repetition")
    if len(text) >= 128 and Counter(text).most_common(1)[0][1] / len(text) > 0.85:
        flags.append("character_loop")
    instructions = row.get("input", {}).get("instruction_id_list", [])
    if "combination:two_responses" in instructions:
        parts = [part.strip() for part in text.split("******") if part.strip()]
        if len(parts) != 2 or any(not re.search(r"\w", part) for part in parts):
            flags.append("invalid_response_parts")
    return flags


def preservation_issues(before, after, *, official_only=False):
    old = {row["case_id"]: row for row in before}
    new = {row["case_id"]: row for row in after}
    if set(old) != set(new) or len(old) != len(before) or len(new) != len(after):
        return ["Training guard requires exactly matched, unique cases."]
    issues = []
    for case_id, parent in old.items():
        child = new[case_id]
        if "score" not in parent or "score" not in child:
            issues.append(f"{case_id}: invalid evaluation coverage")
            continue
        if parent.get("case_fingerprint") != child.get("case_fingerprint"):
            issues.append(f"{case_id}: changed input")
            continue
        parent_checks = parent["score"]["strict_instructions"]
        child_checks = child["score"]["strict_instructions"]
        if len(parent_checks) != len(child_checks):
            issues.append(f"{case_id}: mismatched instruction coverage")
            continue
        lost = [
            i
            for i, (a, b) in enumerate(zip(parent_checks, child_checks, strict=True))
            if a and not b
        ]
        if lost:
            issues.append(f"{case_id}: lost strict instruction indices {lost}")
        if official_only:
            continue
        old_flags, new_flags = set(quality_flags(parent)), set(quality_flags(child))
        harmful = new_flags - old_flags
        if child["score"]["strict_prompt"]:
            harmful |= new_flags
        if harmful:
            issues.append(f"{case_id}: degenerate response flags {sorted(harmful)}")
        if (
            parent.get("generation", {}).get("finish_reason") != "length"
            and child.get("generation", {}).get("finish_reason") == "length"
        ):
            issues.append(f"{case_id}: newly reached generation limit")
    return issues
