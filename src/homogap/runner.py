from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml

from .parsing import parse_response
from .prompts import build_context_prompt, build_core_prompt
from .providers import ChatProvider, ModelSpec


CORE_PATH = Path("data/generated/homogap_core.jsonl")
CONTEXT_PATH = Path("data/generated/homogap_context.jsonl")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_models(path: Path = Path("configs/models.yaml")) -> dict[str, ModelSpec]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    specs = {}
    for row in data["models"]:
        allowed = {k: row[k] for k in ModelSpec.__dataclass_fields__ if k in row}
        specs[row["id"]] = ModelSpec(**allowed)
    return specs


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def _robustness_subset(core: list[dict[str, Any]]) -> list[dict[str, Any]]:
    test = [r for r in core if r["split"] == "test"]
    by_frame: dict[str, list[dict[str, Any]]] = {}
    for row in test:
        by_frame.setdefault(row["frame_id"], []).append(row)
    selected: list[dict[str, Any]] = []
    for frame_id, rows in sorted(by_frame.items()):
        ranked = sorted(rows, key=lambda r: _hash("robustness-20260719-" + r["item_id"]))
        selected.extend(ranked[: len(rows) // 4])
    assert len(selected) == 600, len(selected)
    return selected


def _unique_worlds(core: list[dict[str, Any]]) -> list[dict[str, Any]]:
    chosen: dict[str, dict[str, Any]] = {}
    for row in core:
        if row["construction"] == "plural_affirmative":
            chosen[row["world_id"]] = row
    rows = list(chosen.values())
    assert len(rows) == 540, len(rows)
    return rows


def _job(
    model: ModelSpec,
    item: dict[str, Any],
    condition: str,
    *,
    variant: int = 0,
    repeat: int = 0,
    temperature: float = 0.0,
    logprobs: bool = False,
    reasoning_effort: str | None = None,
    max_tokens_override: int | None = None,
) -> dict[str, Any]:
    if item["dataset"] == "context":
        prompt = build_context_prompt(item, variant)
    else:
        prompt_condition = "p0" if condition == "p0_logprob" or condition.startswith("p0_reasoning_") else condition
        prompt = build_core_prompt(item, prompt_condition, variant=variant)
    prompt_fingerprint = _hash(json.dumps(prompt, ensure_ascii=False, sort_keys=True))
    effective_reasoning = model.reasoning_effort if reasoning_effort is None else reasoning_effort
    routing_policy = "require_parameters" if model.require_parameters else "direct"
    identity = (
        f"{model.id}|{item['item_id']}|{condition}|v{variant}|r{repeat}|t{temperature}|"
        f"reasoning={effective_reasoning}|max={max_tokens_override}|routing={routing_policy}|p{prompt_fingerprint}"
    )
    return {
        "job_id": _hash(identity),
        "model_id": model.id,
        "provider": model.provider,
        "api_model": model.api_model,
        "condition": condition,
        "variant": variant,
        "repeat": repeat,
        "temperature": temperature,
        "request_logprobs": logprobs,
        "reasoning_effort": effective_reasoning,
        "max_tokens_override": max_tokens_override,
        "routing_policy": routing_policy,
        "item": item,
        "prompt": prompt,
        "prompt_fingerprint": prompt_fingerprint,
    }


def plan_jobs(model: ModelSpec, suite: str, core: list[dict[str, Any]], context: list[dict[str, Any]]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    if suite == "pilot":
        frame = next(r["frame_id"] for r in core if r["split"] == "development")
        items = [r for r in core if r["frame_id"] == frame and r["split"] == "development"]
        for item in items:
            jobs.append(_job(model, item, "p0"))
            jobs.append(_job(model, item, "p2"))
        for item in context[:12]:
            jobs.append(_job(model, item, "context"))
    elif suite == "baseline":
        jobs.extend(_job(model, item, "p0") for item in core)
    elif suite == "interfaces":
        for item in core:
            for condition in ("binary", "dual_true", "dual_false", "graded"):
                jobs.append(_job(model, item, condition))
    elif suite == "interventions":
        for item in core:
            for condition in ("p1", "p2", "p3", "p4"):
                jobs.append(_job(model, item, condition))
    elif suite == "diagnostics":
        for item in _unique_worlds(core):
            for condition in ("diag_state", "diag_quantifiers", "diag_semantics"):
                jobs.append(_job(model, item, condition))
    elif suite == "context":
        jobs.extend(_job(model, item, "context") for item in context)
    elif suite == "robustness":
        for item in _robustness_subset(core):
            for condition in ("p0", "p1", "p2", "p3", "p4"):
                for variant in (1, 2, 3):
                    jobs.append(_job(model, item, condition, variant=variant))
    elif suite == "stability":
        for item in _robustness_subset(core):
            for repeat in range(10):
                jobs.append(_job(model, item, "p0", repeat=repeat, temperature=0.7))
    elif suite == "probabilities":
        jobs.extend(_job(model, item, "p0_logprob", logprobs=True) for item in core)
    elif suite == "reasoning":
        for item in _robustness_subset(core):
            for effort, max_tokens in (("none", None), ("low", 1024), ("high", 2048)):
                jobs.append(
                    _job(
                        model,
                        item,
                        f"p0_reasoning_{effort}",
                        reasoning_effort=effort,
                        max_tokens_override=max_tokens,
                    )
                )
    elif suite == "full":
        for name in ("baseline", "interfaces", "interventions", "diagnostics", "context", "robustness", "stability"):
            jobs.extend(plan_jobs(model, name, core, context))
    else:
        raise ValueError(suite)
    deduped = {j["job_id"]: j for j in jobs}
    return list(deduped.values())


def _completed_ids(path: Path, *, require_logprobs: bool = False) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("ok") and (not require_logprobs or bool(row.get("logprobs"))):
                ids.add(row["job_id"])
    return ids


def _usage_cost(usage: dict[str, Any] | None) -> float:
    if not usage:
        return 0.0
    value = usage.get("cost")
    if value is None and isinstance(usage.get("cost_details"), dict):
        value = usage["cost_details"].get("upstream_inference_cost")
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


async def execute(
    model: ModelSpec,
    jobs: list[dict[str, Any]],
    output_path: Path,
    *,
    concurrency: int,
    max_cost_usd: float | None,
) -> None:
    require_logprobs = bool(jobs) and all(job.get("request_logprobs", False) for job in jobs)
    completed = _completed_ids(output_path, require_logprobs=require_logprobs)
    pending = [job for job in jobs if job["job_id"] not in completed]
    print(json.dumps({"model": model.id, "planned": len(jobs), "completed": len(jobs) - len(pending), "pending": len(pending)}))
    if not pending:
        return

    provider = ChatProvider(model.provider, concurrency=concurrency)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=concurrency * 2)
    spent = 0.0
    processed = 0
    succeeded = 0
    started = time.perf_counter()
    stop_scheduling = False

    async def worker() -> None:
        nonlocal spent, processed, succeeded, stop_scheduling
        while True:
            job = await queue.get()
            if job is None:
                queue.task_done()
                return
            if stop_scheduling:
                queue.task_done()
                continue
            prompt = job["prompt"]
            response = await provider.complete(
                model=model.api_model,
                messages=prompt["messages"],
                max_tokens=int(job["max_tokens_override"] or prompt["max_tokens"]),
                temperature=float(job["temperature"]),
                seed=(20260719 + int(job["repeat"])) if model.seed_supported else None,
                logprobs=bool(job["request_logprobs"]),
                reasoning_effort=job["reasoning_effort"],
                require_parameters=model.require_parameters,
            )
            parsed = parse_response(
                response.get("content"), prompt["parse_kind"], int(job["item"].get("label_map_version", 1))
            )
            item = job["item"]
            result = {
                "job_id": job["job_id"],
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_id": model.id,
                "provider": model.provider,
                "api_model": model.api_model,
                "reported_model": response.get("reported_model"),
                "upstream_provider": response.get("upstream_provider"),
                "routing_policy": job["routing_policy"],
                "request_max_tokens": int(job["max_tokens_override"] or prompt["max_tokens"]),
                "condition": job["condition"],
                "variant": job["variant"],
                "repeat": job["repeat"],
                "temperature": job["temperature"],
                "reasoning_effort": job["reasoning_effort"],
                "item_id": item["item_id"],
                "world_id": item.get("world_id"),
                "dataset": item["dataset"],
                "split": item["split"],
                "frame_id": item["frame_id"],
                "category": item.get("category"),
                "premise_format": item.get("premise_format"),
                "construction": item["construction"],
                "polarity": item.get("polarity"),
                "satisfaction_ratio": item.get("satisfaction_ratio"),
                "exception_count": item.get("exception_count"),
                "context_type": item.get("context_type"),
                "gold_label": item.get("gold_label"),
                "label_map_version": item.get("label_map_version"),
                "prompt_messages": prompt["messages"],
                "prompt_fingerprint": job["prompt_fingerprint"],
                "parse_kind": prompt["parse_kind"],
                "raw_output": response.get("content"),
                "reasoning_content": response.get("reasoning_content"),
                "parsed": parsed.get("parsed"),
                "semantic_label": parsed.get("semantic_label"),
                "structured": parsed.get("structured"),
                "format_ok": parsed.get("format_ok"),
                "parse_error": parsed.get("parse_error"),
                "ok": bool(response.get("ok")),
                "status_code": response.get("status_code"),
                "finish_reason": response.get("finish_reason"),
                "attempts": response.get("attempts"),
                "key_index": response.get("key_index"),
                "latency_s": response.get("latency_s"),
                "response_id": response.get("response_id"),
                "usage": response.get("usage"),
                "logprobs": response.get("logprobs"),
                "error": response.get("error"),
            }
            with output_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            processed += 1
            succeeded += int(result["ok"])
            spent += _usage_cost(response.get("usage"))
            if max_cost_usd is not None and spent >= max_cost_usd:
                stop_scheduling = True
            if processed % 100 == 0:
                elapsed = max(time.perf_counter() - started, 0.001)
                print(
                    json.dumps(
                        {
                            "model": model.id,
                            "processed": processed,
                            "succeeded": succeeded,
                            "rate_per_s": round(processed / elapsed, 2),
                            "cost_usd": round(spent, 6),
                            "stop_for_cost": stop_scheduling,
                        }
                    ),
                    flush=True,
                )
            queue.task_done()

    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    for job in pending:
        if stop_scheduling:
            break
        await queue.put(job)
    await queue.join()
    for _ in workers:
        await queue.put(None)
    await asyncio.gather(*workers)
    await provider.close()
    elapsed = time.perf_counter() - started
    print(
        json.dumps(
            {
                "model": model.id,
                "processed": processed,
                "succeeded": succeeded,
                "elapsed_s": round(elapsed, 2),
                "cost_usd": round(spent, 6),
                "stopped_for_cost": stop_scheduling,
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable HomoGap API experiments")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--suite",
        required=True,
        choices=("pilot", "baseline", "interfaces", "interventions", "diagnostics", "context", "robustness", "stability", "probabilities", "reasoning", "full"),
    )
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    models = _load_models(args.models_config)
    if args.model not in models:
        raise SystemExit(f"Unknown model {args.model}; choose from {', '.join(models)}")
    model = models[args.model]
    core = _read_jsonl(CORE_PATH)
    context = _read_jsonl(CONTEXT_PATH)
    jobs = plan_jobs(model, args.suite, core, context)
    if args.limit is not None:
        jobs = sorted(jobs, key=lambda x: x["job_id"])[: args.limit]
    summary = {
        "model": asdict(model),
        "suite": args.suite,
        "jobs": len(jobs),
        "conditions": {},
    }
    for job in jobs:
        summary["conditions"][job["condition"]] = summary["conditions"].get(job["condition"], 0) + 1
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.dry_run:
        return
    output_path = args.output_dir / f"{model.id}.jsonl"
    asyncio.run(
        execute(
            model,
            jobs,
            output_path,
            concurrency=args.concurrency,
            max_cost_usd=args.max_cost_usd,
        )
    )


if __name__ == "__main__":
    main()
