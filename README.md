# Decodable Semantics, Divergent Decisions: Plural Homogeneity in Language Models

Official code for the AAAI 2027 paper.

[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-HomoGap-yellow)](https://huggingface.co/datasets/wuji111/HomoGap)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**HomoGap** is a controlled diagnostic suite for plural homogeneity and
non-maximality in language models. It holds a fully specified situation fixed and
varies only the noun phrase — *the lights are on* versus *all / none / some / not
all the lights are on* — so that a model's three-way truth judgement (`True` /
`False` / `Neither`) reveals whether it tracks the construction or just the world
state. A second set varies the conversational goal to probe contextual
non-maximality.

This repository contains the stimulus generator, every prompt template used in
the paper, the response parsers, the metric definitions, and a resumable runner
for OpenAI-compatible endpoints.

## Installation

```bash
git clone https://github.com/vpx-ecnu/HomoGap.git
cd HomoGap
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                             # then fill in your endpoint
```

Requires Python 3.11+. Dependencies: `httpx`, `numpy`, `pandas`, `pyarrow`,
`PyYAML`. `.env` holds exactly two settings:

```bash
HOMOGAP_API_BASE_URL=https://your-endpoint.example/v1
HOMOGAP_API_KEY=sk-...
```

`HOMOGAP_API_KEYS` accepts a comma-separated list and rotates keys round-robin if
your endpoint rate-limits per key.

## Quick start

The stimuli are deterministic — generation reproduces the released files byte for
byte — so you never need to download anything to start.

```bash
homogap-generate                                  # -> data/generated/*.jsonl
homogap-run --model model_01 --suite pilot --dry-run   # inspect the plan, cost nothing
homogap-run --model model_01 --suite pilot              # 132 small jobs as a smoke test
homogap-compact                                   # data/raw/*.jsonl -> data/processed/*.parquet
```

Model routes live in `configs/models.yaml`. Replace each `api_model` with the name
your endpoint expects; everything else (temperature, max tokens, seeds, routing)
is fixed per suite.

## Running a model

```bash
homogap-run --model model_01 --suite full --concurrency 8
```

`homogap-run` writes an append-only JSONL log at `data/raw/<model_id>.jsonl`.
Every line records the request, the raw response, the parsed label and the token
usage. Re-running the same command **resumes**: jobs that already completed
successfully are skipped, never duplicated. This makes long runs interruptible and
cheap to audit.

`--suite` selects what to run:

| suite | jobs | varies |
|---|---:|---|
| `baseline` | 3,240 | the main three-way judgement (P0) |
| `interfaces` | 12,960 | output format: binary, two-question, 1–7 graded |
| `interventions` | 12,960 | four prompt interventions: rule, decomposition, contrast, demonstrations |
| `diagnostics` | 1,620 | world-state recall, quantifier knowledge, behaves-like-*all* |
| `context` | 540 | the contextual non-maximality set |
| `robustness` | 9,000 | 600-item subset × 5 conditions × 3 paraphrases |
| `stability` | 6,000 | 600-item subset × 10 samples at temperature 0.7 |
| `probabilities` | 3,240 | answer-token log-probabilities |
| `reasoning` | 1,800 | reasoning effort: none / low / high |
| `full` | 46,320 | everything except `probabilities` and `reasoning` |

Job identity is content-addressed:

```
job_id = sha256(model | item_id | condition | variant | repeat | temperature |
                reasoning | max_tokens | routing | prompt_fingerprint)[:20]
```

Because the prompt itself is part of the identity, editing a prompt creates new
jobs instead of silently mixing two prompts inside one result file. `--dry-run`
prints the resolved plan and the per-condition job counts without sending a single
request; use `homogap.prompts.prompt_preview()` to inspect the exact text of any
condition.

## Data

The released stimuli and gold labels:

> **[wuji111/HomoGap](https://huggingface.co/datasets/wuji111/HomoGap)** — configs `core` and `context`

```python
from datasets import load_dataset

core = load_dataset("wuji111/HomoGap", "core")      # development / test / challenge
context = load_dataset("wuji111/HomoGap", "context", split="test")
```

| config | items | splits |
|---|---:|---|
| `core` | 3,240 | `development` 480 · `test` 2,400 · `challenge` 360 |
| `context` | 540 | `test` |

`test` is the confirmatory split; `development` is for prompt/interface work and
should not be reported as a result; `challenge` uses held-out lexical frames and a
narrative premise format. The HF dataset card documents all fields.

To run on the released files instead of regenerating, put them at
`data/generated/homogap_core.jsonl` and `data/generated/homogap_context.jsonl`.

## Metrics

`homogap.metrics` implements the quantities reported in the paper. For a fixed
world state, the bare plural and the four explicit quantifiers are compared:

- **GRR** — share of mixed-world bare plural items answered `Neither`
- **OGR** — the same for the explicit quantifiers, averaged with equal weight per
  construction (macro, not pooled)
- **SHS** — `GRR − OGR`, the construction-selective gap; 0 for a model that
  answers by world state, 1 for one that tracks the noun phrase
- **PHR** — share of worlds where both the affirmative and the negative bare plural
  are answered `Neither`
- **ECA** — accuracy of the explicit quantifiers across all world states
- **context effect** — tolerant-minus-strict rating shift for the bare plural, with
  the shift for the corresponding `all` sentence subtracted

```python
import pandas as pd
from homogap.metrics import core_metrics

df = pd.read_parquet("data/processed/model_01.parquet")
core_metrics(df, condition="p0", split="test")
```

The metric layer is complete, so every number in the paper can be recomputed from
the compacted responses. The table and figure formatting scripts are not part of
this release.

## Prompts and answer parsing

Each condition asks for a short answer and has its own parser, so a formatting
failure is recorded rather than silently guessed:

| condition | requested output | parser |
|---|---|---|
| `p0`, `p1`, `p4` | `A`, `B` or `C` | `ternary` |
| `binary` | `T` or `F` | `binary` |
| `dual_true`, `dual_false` | `Y` or `N` | `yes_no` |
| `graded` | integer 1–7 | `rating` |
| `p2`, `p3` | JSON with a `label` field | `structured_ternary` |
| `diag_*`, `context` | JSON object | `diagnostic_json`, `context_json` |

The A/B/C ⇄ `True`/`False`/`Neither` mapping rotates across items
(`label_map_version` 1–3, assigned by item hash). Decode a returned code through
the item's own map before comparing with the gold label — otherwise a fixed code
preference looks like a semantic one. `homogap.prompts.prompt_preview()` prints any
condition rendered on any item, which is the fastest way to check what a model
actually saw.

## Repository layout

```
configs/
  core_frames.yaml       60 lexical frames (48 main + 12 held out)
  context_frames.yaml    30 frames with strict / tolerant / neutral contexts
  models.yaml            12 model routes
src/homogap/
  generator.py           symbolic stimulus generation + invariant checks
  prompts.py             label maps and all prompt conditions
  parsing.py             five response parsers
  providers.py           async client for OpenAI-compatible endpoints
  runner.py              job planning, deterministic ids, resumable execution
  compact.py             JSONL logs -> analysis-ready Parquet
  metrics.py             GRR / OGR / SHS / PHR / ECA / context effect
tests/                   generation, parsing, compaction, planning, metrics
```

## Tests

```bash
pytest -q          # 18 tests, ~4s, no network
```

The suite pins the design counts (3,240 / 540 / 46,320), the label rules, the
parser behaviour on malformed output, the compaction rule (one finalized response
per job), and checks that the metric layer separates a construction-selective
responder from a world-state heuristic.

## Citation

```bibtex
@inproceedings{liu2027homogap,
  title     = {Decodable Semantics, Divergent Decisions: Plural Homogeneity in Language Models},
  author    = {Liu, Fengrui and Huang, Ruiyang and Li, Yang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

[MIT](LICENSE).
