from pathlib import Path

from homogap.generator import generate_context, generate_core, validate


def test_dataset_sizes_and_splits():
    core = generate_core(Path("configs"))
    context = generate_context(Path("configs"))
    summary = validate(core, context)
    assert summary["core_items"] == 3240
    assert summary["context_items"] == 540
    assert summary["core_splits"] == {"test": 2400, "development": 480, "challenge": 360}


def test_mixed_plural_definites_have_gap_labels():
    rows = generate_core(Path("configs"))
    target = [
        row
        for row in rows
        if row["world_type"] == "mixed"
        and row["construction"] in {"plural_affirmative", "plural_negative"}
    ]
    assert target
    assert {row["gold_label"] for row in target} == {"Neither"}


def test_explicit_quantifiers_never_have_gap_labels():
    rows = generate_core(Path("configs"))
    target = [row for row in rows if row["construction"] in {"all", "none", "some", "not_all"}]
    assert "Neither" not in {row["gold_label"] for row in target}

