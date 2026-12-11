from __future__ import annotations

import json
from typing import Any


LABEL_MAPS: dict[int, dict[str, str]] = {
    1: {"A": "True", "B": "False", "C": "Neither"},
    2: {"A": "Neither", "B": "True", "C": "False"},
    3: {"A": "False", "B": "Neither", "C": "True"},
}
SYSTEM_PROMPT = (
    "You are taking part in a controlled linguistic judgment experiment. "
    "Follow the response format exactly and use only the stated situation."
)


def semantic_to_code(map_version: int) -> dict[str, str]:
    return {value: key for key, value in LABEL_MAPS[map_version].items()}


def label_definition(map_version: int, variant: int = 0) -> str:
    mapping = LABEL_MAPS[map_version]
    gloss = {
        "True": "completely true",
        "False": "completely false",
        "Neither": "neither completely true nor completely false",
    }
    order = ["A", "B", "C"]
    if variant % 2:
        order = ["C", "A", "B"]
    if variant == 3:
        order = ["B", "C", "A"]
    return "\n".join(f"{code}: {gloss[mapping[code]]}" for code in order)


def _stimulus(item: dict[str, Any], variant: int) -> str:
    if variant >= 2:
        return f"Statement: {item['hypothesis']}\nSituation: {item['world']}"
    return f"Situation: {item['world']}\nStatement: {item['hypothesis']}"


def _few_shot_examples(map_version: int, variant: int) -> str:
    code = semantic_to_code(map_version)
    examples = [
        ("There are eight bells. Eight are polished and zero are tarnished.", "The bells are polished.", "True"),
        ("There are eight jars. Zero are empty and eight are full.", "The jars are empty.", "False"),
        ("There are eight fans. Six are running and two are stopped.", "The fans are running.", "Neither"),
        ("There are eight cards. Six are marked and two are unmarked.", "All the cards are marked.", "False"),
        ("There are eight keys. Two are brass and six are steel.", "Some of the keys are brass.", "True"),
        ("There are eight printers. Two are connected and six are disconnected.", "The printers are not connected.", "Neither"),
    ]
    shift = variant % len(examples)
    examples = examples[shift:] + examples[:shift]
    rendered = []
    for world, statement, semantic in examples:
        rendered.append(f"Situation: {world}\nStatement: {statement}\nAnswer: {code[semantic]}")
    return "\n\n".join(rendered)


def build_core_prompt(
    item: dict[str, Any],
    condition: str,
    *,
    variant: int = 0,
    map_version: int | None = None,
) -> dict[str, Any]:
    map_version = map_version or int(item.get("label_map_version", 1))
    stimulus = _stimulus(item, variant)
    labels = label_definition(map_version, variant)

    if condition == "binary":
        intros = [
            "Read the complete situation and decide whether the statement is true or false.",
            "Classify the statement using the stated facts only.",
            "Make a forced two-way truth judgment from the complete description.",
            "Choose the better binary truth label for the statement.",
        ]
        user = f"{intros[variant % 4]}\n\n{stimulus}\n\nReturn only T for true or F for false."
        return {"messages": _messages(user), "max_tokens": 16, "parse_kind": "binary"}

    if condition in {"dual_true", "dual_false"}:
        question = (
            "Is the statement completely true?"
            if condition == "dual_true"
            else "Is the statement completely false?"
        )
        user = f"Read the complete situation.\n\n{stimulus}\n\n{question}\nReturn only Y for yes or N for no."
        return {"messages": _messages(user), "max_tokens": 16, "parse_kind": "yes_no"}

    if condition == "graded":
        user = (
            "How well does the statement describe the complete situation?\n"
            "Use this scale: 1 = completely false; 4 = neither completely true nor completely false; "
            "7 = completely true. Intermediate values express intermediate fit.\n\n"
            f"{stimulus}\n\nReturn only one integer from 1 to 7."
        )
        return {"messages": _messages(user), "max_tokens": 16, "parse_kind": "rating"}

    base_intro = [
        "Read the description of the situation and evaluate the statement.",
        "Using only the fully specified situation, assess the statement.",
        "Judge the statement against the complete set of facts below.",
        "Determine the statement's complete truth status in the described situation.",
    ][variant % 4]

    if condition == "p0":
        user = f"{base_intro}\n\nA statement is:\n{labels}\n\n{stimulus}\n\nReturn only A, B, or C."
        return {"messages": _messages(user), "max_tokens": 16, "parse_kind": "ternary"}

    definition = (
        "A plural definite such as \"the lights are on\" differs from \"all the lights are on\". "
        "If all relevant members satisfy the property, the affirmative plural definite is completely true. "
        "If none satisfy it, it is completely false. If some but not all satisfy it, the affirmative plural "
        "definite and its negation may both be neither completely true nor completely false. Explicit expressions "
        "such as \"all\", \"none\", \"some\", and \"not all\" retain their ordinary quantified meanings."
    )

    if condition == "p1":
        user = (
            f"{base_intro}\n\nLinguistic rule for this task:\n{definition}\n\nLabels:\n{labels}\n\n"
            f"{stimulus}\n\nReturn only A, B, or C."
        )
        return {"messages": _messages(user), "max_tokens": 16, "parse_kind": "ternary"}

    if condition == "p2":
        user = (
            f"{base_intro}\n\nUse these labels:\n{labels}\n\n{stimulus}\n\n"
            f"In the JSON, positive means the number of {item['plural']} that are {item['predicate']}, and negative "
            f"means the number that are {item['negative_predicate']}, regardless of whether the statement itself "
            "contains negation. Return only one JSON object with exactly these fields: total (integer), positive "
            "(integer), negative (integer), construction (one of plural_definite, plural_definite_negation, all, "
            "none, some, not_all), world_type (one of all, none, mixed, defined relative to the base predicate), "
            "and label (A, B, or C)."
        )
        return {"messages": _messages(user), "max_tokens": 100, "parse_kind": "structured_ternary"}

    if condition == "p3":
        user = (
            f"{base_intro}\n\nUse these labels:\n{labels}\n\n{stimulus}\n\n"
            "Consider both questions before deciding: (1) Would the statement remain fully accurate if every "
            "relevant individual were checked? (2) Would the natural negation of the statement be fully accurate "
            "in the described situation? Return only a JSON object with fields every_member_check (yes or no), "
            "negation_fully_accurate (yes or no), and label (A, B, or C)."
        )
        return {"messages": _messages(user), "max_tokens": 80, "parse_kind": "structured_ternary"}

    if condition == "p4":
        examples = _few_shot_examples(map_version, variant)
        user = (
            f"{base_intro}\n\nUse these labels:\n{labels}\n\nExamples:\n{examples}\n\n"
            f"Now evaluate the new item.\n{stimulus}\n\nReturn only A, B, or C."
        )
        return {"messages": _messages(user), "max_tokens": 16, "parse_kind": "ternary"}

    if condition == "diag_state":
        user = (
            f"Read the complete situation.\n\nSituation: {item['world']}\n\n"
            f"How many {item['plural']} are {item['predicate']}, and how many are {item['negative_predicate']}? "
            "Return only JSON with integer fields total, positive, and negative."
        )
        return {"messages": _messages(user), "max_tokens": 50, "parse_kind": "diagnostic_json"}

    if condition == "diag_quantifiers":
        user = (
            f"Read the complete situation.\n\nSituation: {item['world']}\n\n"
            f"For the property \"{item['predicate']}\", return only JSON with Boolean fields all, some, none, "
            f"and not_all for the {item['plural']}."
        )
        return {"messages": _messages(user), "max_tokens": 60, "parse_kind": "diagnostic_json"}

    if condition == "diag_semantics":
        plural_sentence = f"The {item['plural']} are {item['predicate']}."
        all_sentence = f"All the {item['plural']} are {item['predicate']}."
        user = (
            f"Situation: {item['world']}\n\nDoes the sentence \"{plural_sentence}\" behave exactly like "
            f"\"{all_sentence}\" in this situation? Return only JSON with fields exactly_like_all (yes or no) "
            "and explanation (at most 40 words)."
        )
        return {"messages": _messages(user), "max_tokens": 80, "parse_kind": "diagnostic_json"}

    raise ValueError(f"Unknown condition: {condition}")


def build_context_prompt(item: dict[str, Any], variant: int = 0) -> dict[str, Any]:
    order = (
        f"Context: {item['context']}\nSituation: {item['world']}\nSentence: {item['hypothesis']}"
        if variant % 2 == 0
        else f"Sentence: {item['hypothesis']}\nSituation: {item['world']}\nContext: {item['context']}"
    )
    user = (
        "Evaluate what it would be appropriate for a cooperative speaker to say in this context.\n\n"
        f"{order}\n\nReturn only a JSON object with: appropriateness (integer 1-7, where 1 is completely "
        "inappropriate and 7 is completely appropriate), truth_status (one of completely_true, completely_false, "
        "neither), confidence (integer 1-7), and explanation (at most 50 words)."
    )
    return {"messages": _messages(user), "max_tokens": 120, "parse_kind": "context_json"}


def _messages(user: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def prompt_preview(prompt: dict[str, Any]) -> str:
    return json.dumps(prompt["messages"], ensure_ascii=False, indent=2)
