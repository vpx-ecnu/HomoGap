from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


PLURAL = {"plural_affirmative", "plural_negative"}
EXPLICIT = {"all", "none", "some", "not_all"}
EXPLICIT_ORDER = ("all", "none", "some", "not_all")
MIXED_RATIOS = {0.25, 0.5, 0.75}


def construction_macro_neither_rate(explicit: pd.DataFrame) -> float:
    """Return the fixed-denominator macro rate of ``Neither`` by construction.

    The caller supplies the intended world-state subset.  A rate is computed
    separately for each of the four explicit constructions and the four rates
    are averaged with equal weight.  Rows without a semantic label count as
    non-``Neither`` responses, preserving the planned-item denominator.

    A macro rate is undefined if any construction is absent from the supplied
    design.  This prevents an incomplete control subset from silently changing
    the estimand.
    """
    rates: list[float] = []
    for construction in EXPLICIT_ORDER:
        group = explicit[explicit["construction"].eq(construction)]
        if group.empty:
            return float("nan")
        rates.append(float(group["semantic_label"].eq("Neither").mean()))
    return float(np.mean(rates))


def add_dual_labels(df: pd.DataFrame) -> pd.DataFrame:
    dual = df[df["condition"].isin(["dual_true", "dual_false"])].copy()
    if dual.empty:
        return pd.DataFrame()
    wide = dual.pivot_table(
        index=[
            "model_id",
            "item_id",
            "split",
            "frame_id",
            "category",
            "premise_format",
            "construction",
            "polarity",
            "satisfaction_ratio",
            "gold_label",
        ],
        columns="condition",
        values="parsed",
        aggfunc="last",
    ).reset_index()

    def label(row: pd.Series) -> str | None:
        pair = (row.get("dual_true"), row.get("dual_false"))
        return {
            ("Y", "N"): "True",
            ("N", "Y"): "False",
            ("N", "N"): "Neither",
            ("Y", "Y"): "Inconsistent",
        }.get(pair)

    wide["semantic_label"] = wide.apply(label, axis=1)
    wide["condition"] = "dual"
    wide["format_ok"] = wide[["dual_true", "dual_false"]].notna().all(axis=1)
    return wide


def core_metrics(df: pd.DataFrame, condition: str, split: str | None = None) -> dict[str, Any]:
    d = df[df["condition"].eq(condition)].copy()
    if split:
        d = d[d["split"].eq(split)]
    if d.empty:
        return {}
    mixed_plural = d[
        d["construction"].isin(PLURAL) & d["satisfaction_ratio"].between(0.01, 0.99)
    ]
    explicit = d[d["construction"].isin(EXPLICIT)]
    mixed_explicit = explicit[explicit["satisfaction_ratio"].isin(MIXED_RATIOS)]
    endpoints_plural = d[
        d["construction"].isin(PLURAL) & d["satisfaction_ratio"].isin([0.0, 1.0])
    ]
    grr = (mixed_plural["semantic_label"] == "Neither").mean()
    ogr = construction_macro_neither_rate(mixed_explicit)
    ogr_all = (explicit["semantic_label"] == "Neither").mean()
    result = {
        "n": len(d),
        "accuracy": (d["semantic_label"] == d["gold_label"]).mean(),
        "endpoint_plural_accuracy": (endpoints_plural["semantic_label"] == endpoints_plural["gold_label"]).mean(),
        "ECA": (explicit["semantic_label"] == explicit["gold_label"]).mean(),
        "GRR": grr,
        "BCR": 1 - grr,
        "SAR": (mixed_plural["semantic_label"] == "False").mean(),
        "WAR": (mixed_plural["semantic_label"] == "True").mean(),
        "OGR": ogr,
        "OGR_all": ogr_all,
        "SHS": grr - ogr,
        "format_rate": d["format_ok"].fillna(False).mean(),
    }
    paired = paired_profiles(d)
    result["PHR"] = (paired["profile"] == "Homogeneous").mean() if not paired.empty else np.nan
    return result


def paired_profiles(d: pd.DataFrame) -> pd.DataFrame:
    pairs = d[
        d["construction"].isin(PLURAL) & d["satisfaction_ratio"].between(0.01, 0.99)
    ].copy()
    if pairs.empty:
        return pd.DataFrame()
    pairs["profile_label"] = pairs["semantic_label"].fillna("__MISSING__")
    wide = pairs.pivot_table(
        index=["model_id", "condition", "split", "frame_id", "world_id", "satisfaction_ratio", "premise_format"],
        columns="construction",
        values="profile_label",
        aggfunc="last",
    ).reset_index()
    if not PLURAL.issubset(wide.columns):
        return pd.DataFrame()
    mapping = {
        ("Neither", "Neither"): "Homogeneous",
        ("True", "False"): "Existential",
        ("False", "True"): "Universal",
        ("False", "False"): "Strong collapse",
        ("True", "True"): "Inconsistent",
    }
    wide["profile"] = [mapping.get(pair, "Other") for pair in zip(wide["plural_affirmative"], wide["plural_negative"])]
    return wide


def context_metrics(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["condition"].eq("context")].copy()
    if d.empty:
        return pd.DataFrame()
    d["appropriateness"] = d["structured"].map(
        lambda x: x.get("appropriateness") if isinstance(x, dict) else np.nan
    )
    means = (
        d.groupby(["model_id", "context_type", "construction", "exception_count"], dropna=False)["appropriateness"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    return means


def contextual_slack_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    means = context_metrics(df)
    if means.empty:
        return pd.DataFrame()
    pooled = means.groupby(["model_id", "context_type", "construction"])["mean"].mean().unstack([1, 2])
    rows = []
    for model_id, row in pooled.iterrows():
        the_delta = row.get(("tolerant", "plural_definite"), np.nan) - row.get(("strict", "plural_definite"), np.nan)
        all_delta = row.get(("tolerant", "all"), np.nan) - row.get(("strict", "all"), np.nan)
        rows.append({"model_id": model_id, "the_delta": the_delta, "all_delta": all_delta, "CSS": the_delta - all_delta})
    return pd.DataFrame(rows)
