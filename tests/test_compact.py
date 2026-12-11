import json
import math

import pandas as pd

from homogap.compact import _answer_logprobs, _softmax, compact_file, flatten_row


def test_probability_flattening_respects_randomized_label_map():
    payload = {
        "content": [
            {
                "top_logprobs": [
                    {"token": "A", "logprob": -0.1},
                    {"token": " A", "logprob": -9.0},
                    {"token": "B", "logprob": -2.0},
                    {"token": "C", "logprob": -3.0},
                ]
            }
        ]
    }
    values = _answer_logprobs(payload)
    assert values["A"] == -0.1
    probs = _softmax(values)
    assert math.isclose(sum(probs.values()), 1.0)
    row = flatten_row({"label_map_version": 2, "logprobs": payload, "usage": {}})
    assert row["prob_neither"] == probs["A"]
    assert row["prob_true"] == probs["B"]
    assert row["prob_false"] == probs["C"]


def test_compaction_keeps_one_finalized_response_per_job(tmp_path):
    raw = tmp_path / "model.jsonl"
    output = tmp_path / "processed"
    rows = [
        {
            "job_id": "same",
            "condition": "p0",
            "ok": True,
            "format_ok": True,
            "semantic_label": "True",
            "timestamp_utc": "2026-07-19T00:00:00Z",
        },
        {
            "job_id": "same",
            "condition": "p0",
            "ok": False,
            "format_ok": False,
            "semantic_label": None,
            "timestamp_utc": "2026-07-19T01:00:00Z",
        },
        {
            "job_id": "same",
            "condition": "p0",
            "ok": True,
            "format_ok": False,
            "semantic_label": "False",
            "timestamp_utc": "2026-07-19T02:00:00Z",
        },
    ]
    raw.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    summary = compact_file(raw, output)
    compacted = pd.read_parquet(output / "model.parquet")
    assert len(compacted) == 1
    assert bool(compacted.iloc[0]["ok"])
    assert compacted.iloc[0]["semantic_label"] == "False"
    assert summary["selection_rule"] == "single_finalized_response"
    assert summary["duplicate_jobs"] == 1
