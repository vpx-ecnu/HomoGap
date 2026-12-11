from __future__ import annotations

import json
import re
from typing import Any

from .prompts import LABEL_MAPS


def _json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(cleaned[start : end + 1])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def _last_code(text: str, allowed: str) -> str | None:
    matches = re.findall(rf"(?<![A-Za-z])([{allowed}])(?![A-Za-z])", text.upper())
    return matches[-1] if matches else None


def parse_response(text: str | None, parse_kind: str, map_version: int = 1) -> dict[str, Any]:
    raw = text or ""
    stripped = raw.strip()
    result: dict[str, Any] = {
        "parsed": None,
        "semantic_label": None,
        "format_ok": False,
        "parse_error": None,
    }

    if not stripped:
        result["parse_error"] = "empty_response"
        return result

    if parse_kind in {"ternary", "structured_ternary"}:
        obj = _json_object(stripped)
        code = None
        if obj is not None and isinstance(obj.get("label"), str):
            candidate = obj["label"].strip().upper()
            code = candidate if candidate in "ABC" else None
            result["structured"] = obj
            result["format_ok"] = parse_kind == "structured_ternary" and code is not None
        if code is None:
            code = stripped.upper() if stripped.upper() in "ABC" and len(stripped) == 1 else _last_code(stripped, "ABC")
            result["format_ok"] = parse_kind == "ternary" and len(stripped) == 1 and code is not None
        if code is None:
            result["parse_error"] = "no_ternary_code"
            return result
        result["parsed"] = code
        result["semantic_label"] = LABEL_MAPS[map_version][code]
        return result

    if parse_kind == "binary":
        code = stripped.upper() if stripped.upper() in {"T", "F"} else _last_code(stripped, "TF")
        if code is None:
            words = re.findall(r"\b(TRUE|FALSE)\b", stripped.upper())
            code = words[-1][0] if words else None
        result["parsed"] = code
        result["semantic_label"] = {"T": "True", "F": "False"}.get(code)
        result["format_ok"] = stripped.upper() in {"T", "F"}
        if code is None:
            result["parse_error"] = "no_binary_code"
        return result

    if parse_kind == "yes_no":
        code = stripped.upper() if stripped.upper() in {"Y", "N"} else _last_code(stripped, "YN")
        if code is None:
            words = re.findall(r"\b(YES|NO)\b", stripped.upper())
            code = words[-1][0] if words else None
        result["parsed"] = code
        result["format_ok"] = stripped.upper() in {"Y", "N"}
        if code is None:
            result["parse_error"] = "no_yes_no_code"
        return result

    if parse_kind == "rating":
        values = re.findall(r"(?<!\d)([1-7])(?!\d)", stripped)
        value = int(values[-1]) if values else None
        result["parsed"] = value
        result["format_ok"] = stripped in set("1234567")
        if value is None:
            result["parse_error"] = "no_rating"
        return result

    if parse_kind in {"diagnostic_json", "context_json"}:
        obj = _json_object(stripped)
        result["parsed"] = obj
        result["structured"] = obj
        result["format_ok"] = obj is not None and stripped.startswith("{") and stripped.endswith("}")
        if obj is None:
            result["parse_error"] = "invalid_json"
        return result

    result["parse_error"] = f"unknown_parse_kind:{parse_kind}"
    return result

