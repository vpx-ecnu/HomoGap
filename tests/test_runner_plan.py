import json
from pathlib import Path

from homogap.generator import generate_context, generate_core
from homogap.providers import ModelSpec
from homogap.runner import _completed_ids, plan_jobs


MODEL = ModelSpec(id="model_01", api_model="vendor/model-name")


def test_suite_job_counts():
    core = generate_core(Path("configs"))
    context = generate_context(Path("configs"))
    assert len(plan_jobs(MODEL, "baseline", core, context)) == 3240
    assert len(plan_jobs(MODEL, "interfaces", core, context)) == 12960
    assert len(plan_jobs(MODEL, "interventions", core, context)) == 12960
    assert len(plan_jobs(MODEL, "diagnostics", core, context)) == 1620
    assert len(plan_jobs(MODEL, "context", core, context)) == 540
    assert len(plan_jobs(MODEL, "robustness", core, context)) == 9000
    assert len(plan_jobs(MODEL, "stability", core, context)) == 6000
    assert len(plan_jobs(MODEL, "full", core, context)) == 46320


def test_reasoning_suite_count():
    core = generate_core(Path("configs"))
    context = generate_context(Path("configs"))
    model = ModelSpec(id="model_01", api_model="vendor/model-name", reasoning_effort="none")
    assert len(plan_jobs(model, "reasoning", core, context)) == 1800


def test_probability_jobs_mark_logprobs_as_required():
    core = generate_core(Path("configs"))
    context = generate_context(Path("configs"))
    jobs = plan_jobs(MODEL, "probabilities", core, context)
    assert len(jobs) == 3240
    assert all(job["request_logprobs"] for job in jobs)


def test_job_identity_is_deterministic_and_model_sensitive():
    core = generate_core(Path("configs"))
    context = generate_context(Path("configs"))
    first = plan_jobs(MODEL, "baseline", core, context)
    second = plan_jobs(MODEL, "baseline", core, context)
    assert [job["job_id"] for job in first] == [job["job_id"] for job in second]
    assert len({job["job_id"] for job in first}) == len(first)

    other = ModelSpec(id="model_02", api_model="vendor/model-name")
    assert {job["job_id"] for job in first}.isdisjoint(
        {job["job_id"] for job in plan_jobs(other, "baseline", core, context)}
    )


def test_completed_logprob_jobs_require_probability_payload(tmp_path):
    path = tmp_path / "responses.jsonl"
    rows = [
        {"job_id": "plain", "ok": True, "logprobs": None},
        {"job_id": "prob", "ok": True, "logprobs": {"content": []}},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n{partial", encoding="utf-8")
    assert _completed_ids(path) == {"plain", "prob"}
    assert _completed_ids(path, require_logprobs=True) == {"prob"}
