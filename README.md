# HomoGap — experimental code (v1.0)

Reference implementation for a controlled study of **plural homogeneity and
non-maximality**: how a system maps a fully specified situation onto a truth
verdict for bare plural definites versus explicit quantifiers.

This archive is the runnable core of the study: stimulus generation, the exact
prompts, the response parsers, the metric definitions, and a resumable request
runner. It contains no model outputs, no participant data and no credentials.

## Dataset

The stimuli and gold labels are released separately on Hugging Face:

**<https://huggingface.co/datasets/wuji111/HomoGap>**

```python
from datasets import load_dataset

core = load_dataset("wuji111/HomoGap", "core")      # development / test / challenge
context = load_dataset("wuji111/HomoGap", "context", split="test")
```

You do not need the dataset to run the code — `homogap-generate` regenerates it
byte for byte — but the released files are the ones the paper's numbers were
computed from.

## What is here

```
pyproject.toml
.env.example                  generic endpoint configuration
configs/
  core_frames.yaml            60 lexical frames (48 main + 12 held out)
  context_frames.yaml         30 frames with strict / tolerant / neutral contexts
  models.yaml                 12 routes, anonymised where hosted by alias
src/homogap/
  generator.py                symbolic generation + invariant validation
  prompts.py                  label maps, all prompt conditions
  parsing.py                  five response parsers
  providers.py                async client for any OpenAI-compatible endpoint
  runner.py                   job planning, deterministic ids, resumable execution
  compact.py                  JSONL logs -> analysis-ready Parquet
  metrics.py                  GRR / OGR / SHS / PHR / ECA / context effect
tests/                        generator, parsing, compaction, job planning, metrics
```

## What is omitted

Deliberately excluded from this release: collected responses, the
table and figure layer, hidden-state probing, human-participant materials,
provider-specific configuration, cluster scripts, logs and caches. The metric
definitions in `metrics.py` are complete, so every reported quantity can be
recomputed from the compacted responses; only the plotting/table formatting code
is not included.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env      # then edit
```

Requires Python 3.11+. Dependencies: `httpx`, `numpy`, `pandas`, `pyarrow`,
`PyYAML` (plus `pytest` for the tests).

## Workflow

```bash
# 1. stimuli (3,240 Core + 540 Context items, deterministic)
homogap-generate                       # -> data/generated/*.jsonl
```

Alternatively, download the released copy from
<https://huggingface.co/datasets/wuji111/HomoGap> and drop
`data/core/*.jsonl` into `data/generated/` as `homogap_core.jsonl` /
`homogap_context.jsonl`.

Generation is exact: the command reproduces the distributed
`homogap_core.jsonl` (sha256 `5bec19ed59ddce57…`) and
`homogap_context.jsonl` (sha256 `6d05abc8d40399a0…`) byte for byte.

```bash
# 2. check the plan without spending anything
homogap-run --model model_01 --suite full --dry-run
homogap-run --model model_01 --suite baseline --limit 20

# 3. run a suite (append-only; re-running resumes, never duplicates)
homogap-run --model model_01 --suite full --concurrency 8

# 4. flatten the logs
homogap-compact                        # -> data/processed/model_01.parquet
```

`homogap-run` writes `data/raw/<model_id>.jsonl`. Each line is one job: the
request, the raw response, the parsed label and the usage record. Re-running the
same command skips jobs already completed successfully.

## Suites

| suite | jobs | what it varies |
|---|---:|---|
| `baseline` | 3,240 | the P0 three-way judgement |
| `interfaces` | 12,960 | binary / two-question / 1–7 graded output |
| `interventions` | 12,960 | four prompt interventions (rule, decomposition, contrast, demonstrations) |
| `diagnostics` | 1,620 | world-state recall, quantifier knowledge, "behaves like *all*" |
| `context` | 540 | contextual non-maximality items |
| `robustness` | 9,000 | 600-item subset × five conditions × three paraphrases |
| `stability` | 6,000 | 600-item subset × ten samples at temperature 0.7 |
| `probabilities` | 3,240 | answer-token log-probabilities |
| `reasoning` | 1,800 | reasoning effort none / low / high |
| `full` | 46,320 | all of the above except probabilities and reasoning |

`pilot` plans a small development-split subset for smoke tests.

## How a job is identified

```
job_id = sha256(model | item_id | condition | variant | repeat | temperature |
                reasoning | max_tokens | routing | prompt_fingerprint)[:20]
```

The prompt fingerprint is part of the identity, so editing a prompt string
creates new jobs instead of silently mixing two prompts in one result set. This
is what makes the append-only logs safe to resume and safe to audit.

## Response formats

Every condition asks for a short answer and is parsed by a dedicated parser
(`parsing.py`), so a formatting failure is recorded rather than guessed:

| condition | requested output | parser |
|---|---|---|
| `p0`, `p1`, `p4` | `A`, `B` or `C` | `ternary` |
| `binary` | `T` or `F` | `binary` |
| `dual_true`, `dual_false` | `Y` or `N` | `yes_no` |
| `graded` | integer 1–7 | `rating` |
| `p2`, `p3` | JSON object with a `label` field | `structured_ternary` |
| `diag_*`, `context` | JSON object | `diagnostic_json` / `context_json` |

The A/B/C ⇄ `True`/`False`/`Neither` mapping is randomised per item
(`label_map_version` 1–3, assigned by item hash); always decode through the
item's own map before comparing with the gold label.

## Metrics

`metrics.py` implements the quantities reported in the paper. For a fixed world
state, the bare plural and the four explicit quantifiers are compared:

- **GRR** — share of mixed-world bare plural items answered `Neither`.
- **OGR** — the same for the four explicit quantifiers, averaged with equal
  weight per construction (a macro average, not pooled).
- **SHS** — `GRR − OGR`, the construction-selective gap.
- **PHR** — share of worlds where both the affirmative and the negative bare
  plural are answered `Neither`.
- **ECA** — accuracy of the four explicit quantifiers across all world states.
- Context effect — the tolerant-minus-strict rating shift for the bare plural,
  with the shift for the corresponding `all` sentence subtracted.

## Tests

```bash
pytest -q
```

The suite checks the design counts (3,240 / 540 / 46,320), the label rules, the
parser behaviour on malformed output, the compaction rule (one finalized
response per job), and that the metric layer separates a construction-selective
responder from a world-state heuristic.

## Configuration

`providers.py` contains no endpoint, credential, provider alias or internal
path. At runtime it reads:

```
HOMOGAP_API_BASE_URL   any OpenAI-compatible base URL
HOMOGAP_API_KEY        one key, or
HOMOGAP_API_KEYS       comma-separated keys, rotated round-robin
```

Two routes in `configs/models.yaml` were served under a provider-hosted alias
and are given neutral ids (`model_06`, `model_07`); their reported model family
is kept because it matters for interpreting the results. Replace every
`api_model` string with the names your endpoint expects.

## Licence

MIT. Copyright (c) 2026 The HomoGap Authors. The full text is in `LICENSE`.

## Citation

If you use this code or the accompanying data, please cite:

```bibtex
@inproceedings{liu2027homogap,
  title     = {Decodable Semantics, Divergent Decisions: Plural Homogeneity in Language Models},
  author    = {Liu, Fengrui and Huang, Ruiyang and Li, Yang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Checksums

`SHA256SUMS.txt` lists every file in this archive.
