from __future__ import annotations

import math

import pandas as pd

from homogap.metrics import construction_macro_neither_rate, core_metrics


def _world_heuristic_frame() -> pd.DataFrame:
    """A system that answers `Neither` for every mixed world and `False` otherwise.

    This is the null strategy the control construction is designed to expose:
    it tracks the *world state* rather than the construction.
    """
    rows = []
    for frame_id in ("f1", "f2"):
        for ratio in (0.0, 0.25, 0.5, 0.75, 1.0):
            world_id = f"{frame_id}-{ratio}"
            for construction in (
                "plural_affirmative",
                "plural_negative",
                "all",
                "none",
                "some",
                "not_all",
            ):
                mixed = ratio in {0.25, 0.5, 0.75}
                rows.append(
                    {
                        "model_id": "world-heuristic",
                        "item_id": f"{world_id}-{construction}",
                        "condition": "p0",
                        "split": "test",
                        "frame_id": frame_id,
                        "world_id": world_id,
                        "category": "test",
                        "premise_format": "count",
                        "construction": construction,
                        "polarity": (
                            "negative" if construction == "plural_negative" else "affirmative"
                        ),
                        "satisfaction_ratio": ratio,
                        "gold_label": "Neither" if mixed and construction.startswith("plural_") else "False",
                        "semantic_label": "Neither" if mixed else "False",
                        "format_ok": True,
                    }
                )
    return pd.DataFrame(rows)


def test_mixed_macro_shs_rejects_world_state_heuristic():
    metrics = core_metrics(_world_heuristic_frame(), "p0", split="test")
    # The heuristic gets every mixed plural right and every mixed control wrong,
    # so the construction-selective gap is exactly zero.
    assert metrics["GRR"] == 1.0
    assert metrics["OGR"] == 1.0
    assert metrics["SHS"] == 0.0
    assert math.isclose(metrics["OGR_all"], 0.6)


def test_construction_macro_weights_controls_equally_and_keeps_missing_in_denominator():
    explicit = pd.DataFrame(
        [
            {"construction": "all", "semantic_label": "Neither"},
            {"construction": "none", "semantic_label": "False"},
            {"construction": "some", "semantic_label": None},
            {"construction": "not_all", "semantic_label": "Neither"},
        ]
    )
    assert construction_macro_neither_rate(explicit) == 0.5


def test_construction_macro_is_undefined_for_incomplete_control_design():
    explicit = pd.DataFrame(
        [
            {"construction": "all", "semantic_label": "Neither"},
            {"construction": "none", "semantic_label": "False"},
            {"construction": "some", "semantic_label": "False"},
        ]
    )
    assert math.isnan(construction_macro_neither_rate(explicit))


def test_selective_gap_scores_higher_than_collapse():
    selective = _world_heuristic_frame()
    selective.loc[
        selective["construction"].isin({"all", "none", "some", "not_all"}),
        "semantic_label",
    ] = selective.loc[
        selective["construction"].isin({"all", "none", "some", "not_all"}), "gold_label"
    ]
    metrics = core_metrics(selective, "p0", split="test")
    assert metrics["GRR"] == 1.0
    assert metrics["OGR"] == 0.0
    assert metrics["SHS"] == 1.0
