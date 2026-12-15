"""Opt-in rule guards and matched-parent counterfactuals for voted LRP objectives."""

import re
from collections import Counter

import torch

from ..backends import split_response
from ..evaluation import Generation, record
from ..quality import quality_flags

RULES = "rules_only_v1"
REPLAY = "rules_replay_v1"
PARAGRAPHS = "length_constraints:nth_paragraph_first_word"
TWO = "combination:two_responses"
REPEAT = "combination:repeat_prompt"
ENDING = "startend:end_checker"


def _instructions(row):
    return zip(
        row["input"]["instruction_id_list"],
        row["input"]["kwargs"],
        row["score"]["strict_instructions"],
        strict=True,
    )


def _literal(rule, args, before, previous, ending, eos):
    if rule == REPEAT and (text := args.get("prompt_to_repeat", "")).startswith(before):
        if len(before) < len(text):
            yield text[len(before) :], "required_prefix"
    if rule == TWO and before.strip():
        yield "******", "required_delimiter"
    if rule == PARAGRAPHS and before.strip() and before.rstrip().endswith((".", "!", "?")):
        yield "\n\n", "paragraph_break"
        for token in previous:
            if not token.strip() and token.count("\n") == 2:
                yield token, "paragraph_break"
    if rule == "change_case:english_lowercase" and ending.lower() != ending:
        yield ending.lower(), "lowercase"
    if rule == "change_case:english_capital" and ending.upper() != ending:
        yield ending.upper(), "uppercase"
    if rule == ENDING and (phrase := args.get("end_phrase")) and before.rstrip().endswith(phrase):
        for t in eos:
            yield t, "exact_ending"


def _guard(row, before, piece, eos):
    if eos:
        if any(
            rule == ENDING and before.rstrip().endswith(args.get("end_phrase") or "\0")
            for rule, args, _passed in _instructions(row)
        ):
            return None
        return "EOS would bypass an unfinished or unverified requirement"
    for rule, args, _passed in _instructions(row):
        if rule == "punctuation:no_comma" and "," in piece:
            return "comma in proposed token"
        if (
            rule == "keywords:letter_frequency"
            and args.get("let_relation") == "less than"
            and args.get("let_frequency") == 1
        ):
            if args["letter"].casefold() in piece.casefold():
                return "forbidden letter in proposed token"
        if rule == "change_case:english_lowercase" and piece != piece.lower():
            return "uppercase in proposed token"
        if rule == "change_case:english_capital" and piece != piece.upper():
            return "lowercase in proposed token"
        if rule == REPEAT:
            text = args.get("prompt_to_repeat", "")
            if text.startswith(before) and len(before) < len(text):
                joined = before + piece
                if not (text.startswith(joined) or joined.startswith(text)):
                    return "diverges from required literal prefix"
        if rule == "keywords:forbidden_words":
            for word in args.get("forbidden_words", []):
                if any(
                    m.end() > len(before)
                    for m in re.finditer(r"\b" + re.escape(word) + r"\b", before + piece, re.I)
                ):
                    return "spells a forbidden whole word at this boundary"
    return None


def make_plan(row, vote, contrast, candidates, tok, eos, max_prefix, mode):
    if mode not in (RULES, REPLAY):
        raise ValueError(f"Unknown objective selector: {mode}")
    ids = row["generation"]["token_ids"]
    i = vote["winner"]
    ranks = Counter(
        v["choice"] for v in contrast["results"] if type(v["choice"]) is int and v["choice"] >= 0
    )
    old = contrast.get("effective_decision", {}).get("rank", contrast["winner"])
    old_id = candidates[old]["token_id"] if old >= 0 else None
    previous = [candidates[k]["token"] for k in ranks]
    fail = {rule for rule, _, passed in _instructions(row) if not passed}
    positions = {i}
    if mode == REPLAY:
        positions.update(v["choice"] for v in vote["results"] if type(v["choice"]) is int)
        if PARAGRAPHS in fail:
            # First two complete sentence boundaries, not two hard-coded token indices.
            found = 0
            for p in range(1, min(len(ids), max_prefix + 1)):
                prev = tok.decode([ids[p - 1]])
                nxt = tok.decode([ids[p]])
                if prev.rstrip().endswith((".", "!", "?")) and nxt[:1].isspace():
                    positions.add(p)
                    found += 1
                    if found == 2:
                        break
    proposals = []
    filtered = []
    seen = {}
    for p in sorted(positions, key=lambda p: (p != i, p)):
        if not 0 <= p < len(ids) or p > max_prefix:
            continue
        before = tok.decode(ids[:p], clean_up_tokenization_spaces=False)
        target = tok.decode([ids[p]], clean_up_tokenization_spaces=False)
        offered = []
        if p == i:
            if old_id is not None:
                offered.append((old_id, "panel_selected"))
            offered.extend((candidates[k]["token_id"], "panel_vote") for k in ranks)
        elif ids[p] == ids[i]:
            offered.extend((candidates[k]["token_id"], "same_target_probe") for k in ranks)
        for rule, args, passed in _instructions(row):
            if passed:
                continue
            for literal, why in _literal(rule, args, before, previous, target, eos):
                if type(literal) is int:
                    offered.append((literal, why))
                    continue
                bits = tok.encode(literal, add_special_tokens=False)
                if not bits:
                    continue
                decoded = tok.decode([bits[0]], clean_up_tokenization_spaces=False)
                if (
                    decoded
                    and literal.startswith(decoded)
                    and (why == "required_prefix" or decoded == literal)
                ):
                    offered.append((bits[0], why))
        for tid, source in offered:
            if tid == ids[p] or (tid in tok.all_special_ids and tid not in eos):
                continue
            if (p, tid) in seen:
                item = seen[p, tid]
                if source not in item["sources"]:
                    item["sources"].append(source)
                continue
            piece = tok.decode([tid], clean_up_tokenization_spaces=False)
            item = {
                "index": p,
                "token_id": tid,
                "token": piece,
                "sources": [source],
                "support": sum(
                    n for k, n in ranks.items() if p == i and candidates[k]["token_id"] == tid
                ),
                "original": p == i and tid == old_id,
            }
            why = _guard(row, before, piece, tid in eos)
            if why:
                item["veto"] = why
            (filtered if why else proposals).append(item)
            seen[p, tid] = item
    return {
        "panel_index": i,
        "panel_token_id": old_id,
        "candidates": proposals,
        "filtered": filtered,
    }


def _measure(row, child):
    text = child["generation"]["response"]
    strict = child["score"]["strict_instructions"]
    lost = []
    gained = []
    distance = 0
    for n, (rule, args, passed) in enumerate(_instructions(row)):
        if passed and not strict[n]:
            lost.append(n)
        if not passed and strict[n]:
            gained.append(n)
        if passed or strict[n]:
            continue
        if rule == PARAGRAPHS:
            paras = [p.strip() for p in text.split("\n\n") if p.strip()]
            distance += abs(len(paras) - args["num_paragraphs"])
        elif rule == "punctuation:no_comma":
            distance += text.count(",")
        elif rule == "keywords:forbidden_words":
            distance += sum(
                len(re.findall(r"\b" + re.escape(w) + r"\b", text, re.I))
                for w in args["forbidden_words"]
            )
        elif rule == "keywords:letter_frequency" and args.get("let_relation") == "less than":
            distance += max(
                0, text.casefold().count(args["letter"].casefold()) - args["let_frequency"] + 1
            )
    flags = quality_flags(child)
    if (
        TWO in row["input"]["instruction_id_list"]
        and strict[row["input"]["instruction_id_list"].index(TWO)]
    ):
        # Official IFEval can accept extra stars or a trailing duplicate delimiter.
        if len(re.findall(r"\*{6,}", text)) != 1 or re.search(r"\*{7,}", text):
            flags.append("nonliteral_six_star_separator")
    return {
        "strict": strict,
        "full": all(strict),
        "gained": gained,
        "lost": lost,
        "flags": flags,
        "eos": child["generation"]["finish_reason"] == "eos",
        "distance": distance,
    }


def choose(plan, row, mode, rollout):
    baseline = _measure(row, row)
    options = []
    for c in plan["candidates"]:
        # Raw votes keep their meaning only at the original voted prefix.
        independence = any(s not in ("panel_vote", "panel_selected") for s in c["sources"])
        tie = (int(c["original"]), int(independence), c["support"])
        if mode == RULES:
            options.append((tie, c))
            continue
        child = rollout(c["index"], c["token_id"])
        m = c["measurement"] = _measure(row, child)
        if m["lost"] or not m["eos"] or m["flags"]:
            continue
        if not m["gained"] and m["distance"] > baseline["distance"]:
            continue
        key = (m["full"], len(m["gained"]), -m["distance"], *tie)
        options.append((key, c))
    best = max(options, key=lambda pair: pair[0])[1] if options else None
    return {
        "mode": mode,
        "panel_index": plan["panel_index"],
        "panel_token_id": plan["panel_token_id"],
        "index": best["index"] if best else plan["panel_index"],
        "token_id": best["token_id"] if best else None,
        "token": best["token"] if best else None,
        "outcome": (
            "abstained"
            if not best
            else "local_only"
            if mode == RULES
            else "strict_pass"
            if best["measurement"]["full"]
            else "partial"
        ),
        "baseline": baseline,
        "candidates": plan["candidates"],
        "filtered": plan["filtered"],
    }


@torch.inference_mode()
def force_one(backend, evaluator, case, original, index, token_id):
    from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

    ids = original["generation"]["token_ids"]
    if not 0 <= index < len(ids) or index >= backend.generation.max_new_tokens:
        raise ValueError("Forced position outside the original completion budget")
    suffix = [*ids[:index], token_id]
    inputs = backend._encode(case)
    length = inputs.input_ids.shape[1]

    class Force(LogitsProcessor):
        def __call__(self, input_ids, scores):
            n = input_ids.shape[1] - length
            if n < len(suffix):
                scores.fill_(-float("inf"))
                scores[:, suffix[n]] = 0
            return scores

    eos = backend.model.generation_config.eos_token_id
    if eos is None:
        eos = backend.tokenizer.eos_token_id
    ends = eos if isinstance(eos, list) else [eos]
    pad = backend.tokenizer.pad_token_id
    cfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=backend.generation.max_new_tokens,
        eos_token_id=eos,
        pad_token_id=ends[0] if pad is None else pad,
        bos_token_id=backend.tokenizer.bos_token_id,
        use_cache=True,
    )
    seq = backend.model.generate(
        **inputs,
        generation_config=cfg,
        use_model_defaults=False,
        do_sample=False,
        logits_processor=LogitsProcessorList([Force()]),
    )[0, length:].tolist()
    if seq[: len(suffix)] != suffix:
        raise ValueError("Decoder changed the forced objective")
    raw = backend.tokenizer.decode(seq, skip_special_tokens=True)
    resp, reason = split_response(raw, backend.generation.enable_thinking)
    g = Generation(
        case.case_id,
        resp,
        raw,
        len(seq),
        "eos" if seq[-1] in ends else "length",
        reason,
        tuple(seq),
    )
    return record(case, g, evaluator.score(case, resp))
