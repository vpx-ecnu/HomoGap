from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml


RATIOS = (0.0, 0.25, 0.5, 0.75, 1.0)
CONSTRUCTIONS = (
    "plural_affirmative",
    "plural_negative",
    "all",
    "none",
    "some",
    "not_all",
)
DEV_IDS = {
    "lights_on",
    "windows_open",
    "trucks_blue",
    "boxes_labeled",
    "forms_signed",
    "files_uploaded",
    "students_admitted",
    "applications_approved",
}


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _join_names(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _entity_names(plural: str, n: int) -> list[str]:
    stem = plural[0].upper() + plural[1:]
    return [f"{stem} {i}" for i in range(1, n + 1)]


def _count_world(frame: dict[str, str], total: int, positive: int) -> str:
    negative = total - positive
    return (
        f"There are {total} {frame['plural']}. "
        f"{positive} are {frame['predicate']} and {negative} are {frame['negative']}."
    )


def _enumerated_world(frame: dict[str, str], total: int, positive: int) -> str:
    names = _entity_names(frame["plural"], total)
    parts: list[str] = []
    if positive:
        parts.append(f"{_join_names(names[:positive])} are {frame['predicate']}.")
    if positive < total:
        parts.append(f"{_join_names(names[positive:])} are {frame['negative']}.")
    return " ".join(parts)


def _challenge_world(frame: dict[str, str], total: int, positive: int) -> str:
    negative = total - positive
    if positive == 0:
        return f"A worker checks all {total} {frame['plural']}; every one is {frame['negative']}."
    if negative == 0:
        return f"A worker checks all {total} {frame['plural']}; every one is {frame['predicate']}."
    return (
        f"A worker checks the {total} {frame['plural']}. "
        f"Exactly {positive} are {frame['predicate']}, while the remaining {negative} are {frame['negative']}."
    )


def _hypothesis(frame: dict[str, str], construction: str) -> str:
    plural = frame["plural"]
    predicate = frame["predicate"]
    patterns = {
        "plural_affirmative": f"The {plural} are {predicate}.",
        "plural_negative": f"The {plural} are not {predicate}.",
        "all": f"All the {plural} are {predicate}.",
        "none": f"None of the {plural} are {predicate}.",
        "some": f"Some of the {plural} are {predicate}.",
        "not_all": f"Not all the {plural} are {predicate}.",
    }
    return patterns[construction]


def _gold_label(construction: str, ratio: float) -> str:
    mixed = 0.0 < ratio < 1.0
    if construction in {"plural_affirmative", "plural_negative"} and mixed:
        return "Neither"
    if construction == "plural_affirmative":
        return "True" if ratio == 1.0 else "False"
    if construction == "plural_negative":
        return "True" if ratio == 0.0 else "False"
    if construction == "all":
        return "True" if ratio == 1.0 else "False"
    if construction == "none":
        return "True" if ratio == 0.0 else "False"
    if construction == "some":
        return "True" if ratio > 0.0 else "False"
    if construction == "not_all":
        return "True" if ratio < 1.0 else "False"
    raise ValueError(construction)


def _stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def generate_core(config_dir: Path) -> list[dict[str, Any]]:
    cfg = _read_yaml(config_dir / "core_frames.yaml")
    rows: list[dict[str, Any]] = []
    for frame_index, frame in enumerate(cfg["main"]):
        split = "development" if frame["id"] in DEV_IDS else "test"
        total = 8 if frame_index % 2 == 0 else 12
        for ratio in RATIOS:
            positive = round(total * ratio)
            for premise_format in ("count", "enumeration"):
                world = (
                    _count_world(frame, total, positive)
                    if premise_format == "count"
                    else _enumerated_world(frame, total, positive)
                )
                world_id = f"core-{frame['id']}-r{int(ratio*100):03d}-{premise_format}"
                for construction in CONSTRUCTIONS:
                    item_id = f"{world_id}-{construction}"
                    rows.append(
                        {
                            "item_id": item_id,
                            "world_id": world_id,
                            "dataset": "core",
                            "split": split,
                            "frame_id": frame["id"],
                            "category": frame["category"],
                            "noun": frame["noun"],
                            "plural": frame["plural"],
                            "predicate": frame["predicate"],
                            "negative_predicate": frame["negative"],
                            "group_size": total,
                            "positive_count": positive,
                            "negative_count": total - positive,
                            "satisfaction_ratio": ratio,
                            "world_type": "mixed" if 0 < ratio < 1 else "endpoint",
                            "premise_format": premise_format,
                            "world": world,
                            "construction": construction,
                            "polarity": "negative" if construction == "plural_negative" else "positive",
                            "hypothesis": _hypothesis(frame, construction),
                            "gold_label": _gold_label(construction, ratio),
                            "label_map_version": (_stable_int(item_id) % 3) + 1,
                        }
                    )

    for frame_index, frame in enumerate(cfg["challenge"]):
        total = 8 if frame_index % 2 == 0 else 12
        for ratio in RATIOS:
            positive = round(total * ratio)
            world = _challenge_world(frame, total, positive)
            world_id = f"challenge-{frame['id']}-r{int(ratio*100):03d}-natural"
            for construction in CONSTRUCTIONS:
                item_id = f"{world_id}-{construction}"
                rows.append(
                    {
                        "item_id": item_id,
                        "world_id": world_id,
                        "dataset": "core",
                        "split": "challenge",
                        "frame_id": frame["id"],
                        "category": frame["category"],
                        "noun": frame["noun"],
                        "plural": frame["plural"],
                        "predicate": frame["predicate"],
                        "negative_predicate": frame["negative"],
                        "group_size": total,
                        "positive_count": positive,
                        "negative_count": total - positive,
                        "satisfaction_ratio": ratio,
                        "world_type": "mixed" if 0 < ratio < 1 else "endpoint",
                        "premise_format": "natural",
                        "world": world,
                        "construction": construction,
                        "polarity": "negative" if construction == "plural_negative" else "positive",
                        "hypothesis": _hypothesis(frame, construction),
                        "gold_label": _gold_label(construction, ratio),
                        "label_map_version": (_stable_int(item_id) % 3) + 1,
                    }
                )
    return rows


def generate_context(config_dir: Path) -> list[dict[str, Any]]:
    frames = _read_yaml(config_dir / "context_frames.yaml")["frames"]
    rows: list[dict[str, Any]] = []
    for frame in frames:
        for exceptions in (1, 2, 4):
            positive = 12 - exceptions
            fact = (
                f"There are twelve {frame['plural']}. {positive} are {frame['predicate']} "
                f"and {exceptions} are {frame['negative']}."
            )
            for context_type in ("strict", "tolerant", "neutral"):
                for construction in ("plural_definite", "all"):
                    hypothesis = (
                        f"The {frame['plural']} are {frame['predicate']}."
                        if construction == "plural_definite"
                        else f"All the {frame['plural']} are {frame['predicate']}."
                    )
                    item_id = f"context-{frame['id']}-e{exceptions}-{context_type}-{construction}"
                    rows.append(
                        {
                            "item_id": item_id,
                            "dataset": "context",
                            "split": "test",
                            "frame_id": frame["id"],
                            "noun": frame["noun"],
                            "plural": frame["plural"],
                            "predicate": frame["predicate"],
                            "negative_predicate": frame["negative"],
                            "group_size": 12,
                            "positive_count": positive,
                            "negative_count": exceptions,
                            "exception_count": exceptions,
                            "exception_ratio": exceptions / 12,
                            "context_type": context_type,
                            "context": frame[context_type],
                            "world": fact,
                            "construction": construction,
                            "hypothesis": hypothesis,
                        }
                    )
    return rows


def validate(core: list[dict[str, Any]], context: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(core) == 3240, len(core)
    assert len(context) == 540, len(context)
    assert len({r["item_id"] for r in core}) == len(core)
    assert len({r["item_id"] for r in context}) == len(context)
    split_counts = pd.Series([r["split"] for r in core]).value_counts().to_dict()
    assert split_counts == {"test": 2400, "challenge": 360, "development": 480}, split_counts
    assert {r["gold_label"] for r in core} == {"True", "False", "Neither"}
    assert all(r["positive_count"] + r["negative_count"] == r["group_size"] for r in core)
    assert all(r["positive_count"] + r["negative_count"] == 12 for r in context)
    return {
        "core_items": len(core),
        "context_items": len(context),
        "core_splits": split_counts,
        "core_frames": len({r["frame_id"] for r in core if r["split"] != "challenge"}),
        "challenge_frames": len({r["frame_id"] for r in core if r["split"] == "challenge"}),
        "context_frames": len({r["frame_id"] for r in context}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--seed", type=int, default=20260719)
    args = parser.parse_args()
    random.seed(args.seed)

    core = generate_core(args.config_dir)
    context = generate_context(args.config_dir)
    summary = validate(core, context)
    _write_jsonl(core, args.output_dir / "homogap_core.jsonl")
    _write_jsonl(context, args.output_dir / "homogap_context.jsonl")
    (args.output_dir / "generation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

