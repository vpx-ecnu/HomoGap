from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from .prompts import LABEL_MAPS


RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"yes", "true", "1"}:
            return True
        if lowered in {"no", "false", "0"}:
            return False
    return None


def _as_number(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _answer_logprobs(payload: Any) -> dict[str, float]:
    if not isinstance(payload, dict):
        return {}
    for token_row in payload.get("content") or []:
        found: dict[str, float] = {}
        for candidate in token_row.get("top_logprobs") or []:
            token = str(candidate.get("token", "")).strip().upper()
            if token in {"A", "B", "C"}:
                try:
                    value = float(candidate["logprob"])
                    found[token] = max(value, found.get(token, -math.inf))
                except (KeyError, TypeError, ValueError):
                    pass
        if found:
            return found
    return {}


def _softmax(values: dict[str, float]) -> dict[str, float]:
    if set(values) != {"A", "B", "C"}:
        return {}
    ceiling = max(values.values())
    weights = {key: math.exp(value - ceiling) for key, value in values.items()}
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()}


def _usage_fields(usage: Any) -> dict[str, Any]:
    usage = usage if isinstance(usage, dict) else {}
    completion_details = usage.get("completion_tokens_details") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": completion_details.get("reasoning_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "cost_usd": usage.get("cost"),
    }


def flatten_row(row: dict[str, Any]) -> dict[str, Any]:
    parsed = row.get("parsed")
    structured = row.get("structured")
    details = structured if isinstance(structured, dict) else parsed if isinstance(parsed, dict) else {}
    keep = {
        key: row.get(key)
        for key in (
            "job_id",
            "model_id",
            "provider",
            "api_model",
            "reported_model",
            "upstream_provider",
            "dataset",
            "split",
            "condition",
            "item_id",
            "world_id",
            "frame_id",
            "category",
            "construction",
            "polarity",
            "satisfaction_ratio",
            "premise_format",
            "context_type",
            "exception_count",
            "exception_ratio",
            "gold_label",
            "semantic_label",
            "format_ok",
            "parse_error",
            "ok",
            "error",
            "variant",
            "repeat",
            "temperature",
            "label_map_version",
            "reasoning_effort",
            "latency_s",
            "timestamp_utc",
            "prompt_fingerprint",
            "routing_policy",
            "request_max_tokens",
            "finish_reason",
            "raw_output",
        )
    }
    if keep.get("error") is not None and not isinstance(keep["error"], str):
        keep["error"] = json.dumps(keep["error"], ensure_ascii=False, sort_keys=True)
    keep["parsed_label"] = str(parsed) if isinstance(parsed, (str, int, float, bool)) else None
    keep["graded_score"] = (
        float(parsed)
        if row.get("condition") == "graded" and isinstance(parsed, (int, float)) and not isinstance(parsed, bool)
        else None
    )
    keep.update(
        {
            "diag_total": _as_number(details.get("total")),
            "diag_positive": _as_number(details.get("positive")),
            "diag_negative": _as_number(details.get("negative")),
            "diag_all": _as_bool(details.get("all")),
            "diag_some": _as_bool(details.get("some")),
            "diag_none": _as_bool(details.get("none")),
            "diag_not_all": _as_bool(details.get("not_all")),
            "diag_exactly_like_all": _as_bool(details.get("exactly_like_all")),
            "context_appropriateness": _as_number(details.get("appropriateness")),
            "context_truth_status": details.get("truth_status"),
            "context_confidence": _as_number(details.get("confidence")),
            "p3_every_member_check": _as_bool(details.get("every_member_check")),
            "p3_negation_fully_accurate": _as_bool(details.get("negation_fully_accurate")),
        }
    )
    keep.update(_usage_fields(row.get("usage")))

    log_values = _answer_logprobs(row.get("logprobs"))
    probabilities = _softmax(log_values)
    for code in ("A", "B", "C"):
        keep[f"logprob_{code}"] = log_values.get(code)
        keep[f"prob_{code}"] = probabilities.get(code)
    mapping = LABEL_MAPS.get(int(row.get("label_map_version") or 1), LABEL_MAPS[1])
    for code, semantic in mapping.items():
        keep[f"prob_{semantic.lower()}"] = probabilities.get(code)
    keep["probability_complete"] = bool(probabilities)
    return keep


def _quality(row: dict[str, Any]) -> tuple[int, int, str]:
    """Legacy selector retained only for duplicate-sensitivity audits."""
    probability_job = row.get("condition") == "p0_logprob"
    payload_valid = bool(row.get("ok")) and (not probability_job or bool(row.get("logprobs")))
    parse_valid = bool(row.get("format_ok"))
    return int(payload_valid), int(parse_valid), str(row.get("timestamp_utc") or "")


def compact_file(path: Path, output_dir: Path) -> dict[str, Any]:
    finalized: dict[str, tuple[bool, str, dict[str, Any]]] = {}
    duplicate_job_ids: set[str] = set()
    rows_read = 0
    malformed = 0
    raw_api_successes = 0
    raw_cost_usd = 0.0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rows_read += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if row.get("ok"):
                raw_api_successes += 1
            try:
                raw_cost_usd += float((row.get("usage") or {}).get("cost") or 0.0)
            except (TypeError, ValueError):
                pass
            job_id = row.get("job_id")
            if not job_id:
                continue
            timestamp = str(row.get("timestamp_utc") or "")
            api_success = bool(row.get("ok"))
            if job_id in finalized:
                duplicate_job_ids.add(str(job_id))
            previous = finalized.get(job_id)
            if (
                previous is None
                or api_success > previous[0]
                or (api_success == previous[0] and timestamp > previous[1])
            ):
                finalized[job_id] = (api_success, timestamp, row)

    flattened = [flatten_row(value[2]) for value in finalized.values()]
    frame = pd.DataFrame(flattened)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{path.stem}.parquet"
    frame.to_parquet(output_path, index=False, compression="zstd")
    return {
        "model_id": path.stem,
        "selection_rule": "single_finalized_response",
        "rows_read": rows_read,
        "unique_jobs": len(finalized),
        "duplicate_jobs": len(duplicate_job_ids),
        "extra_attempts": rows_read - malformed - len(finalized),
        "malformed_rows": malformed,
        "raw_api_successes": raw_api_successes,
        "raw_cost_usd": raw_cost_usd,
        "valid_api_rows": int(frame["ok"].fillna(False).sum()) if not frame.empty else 0,
        "valid_probability_rows": int(frame["probability_complete"].fillna(False).sum()) if not frame.empty else 0,
        "output": str(output_path),
    }


def compact_directory(raw_dir: Path = RAW_DIR, output_dir: Path = OUTPUT_DIR) -> list[dict[str, Any]]:
    summaries = [compact_file(path, output_dir) for path in sorted(raw_dir.glob("*.jsonl"))]
    (output_dir / "compaction_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Compact raw HomoGap JSONL logs into analysis-ready Parquet")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    print(json.dumps(compact_directory(args.raw_dir, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
