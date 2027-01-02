# Campaign Budget Allocation Agent — Solution README

Hybrid deterministic + LLM parallel tool-calling solution for **HackerRank Orchestrate · December 2026 ("Are the Campaigns Working?")**.

---

## Architecture Overview

1. **Deterministic Data & Temporal Cutoff Layer (`data_loader.py`)**
   - Loads all 8 SQLite databases and 30 markdown campaign briefs into memory (`DatasetStore`).
   - Enforces strict `delivery_date <= as_of`, `reported_on <= as_of`, and `effective_on <= as_of` cutoffs across deliveries, outcome reports, secondary reports, A/B tests, video segment metrics, and `ad_limits`.
   - Applies latest-row deduplication for restated `outcome_reports` / `secondary_reports` and versioned `ad_limits`.
2. **Deterministic Metrics & Budget Allocator (`metrics_and_budget.py`)**
   - Computes exact primary metrics (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), secondary metrics (`<=` and `>=` limits), eligibility checks, scope caps, and active `ad_limits`.
   - Allocates budget greedily across ranked fundable `(scope_id, ad_id)` pairs while computing exact `unallocated_budget_usd`.
3. **Multimodal Media Transcription (`media_ai.py`)**
   - Transcribes `.jpg` (`image/jpeg`) and `.mp4` (`video/mp4`) creatives once via inline bytes (`gemini-3.5-flash-lite`), validates structured `MediaTranscript` / `VideoScene` (`MM:SS` timestamps) with Pydantic, and caches results to `code/.cache/media.json`.
4. **Parallel Tool-Calling Agent & Verification Gate (`agent.py`, `agent_tools.py`, `prompt_loader.py`, `prompts/*.j2`)**
   - Uses versioned Jinja2 templates (`v1`) with `<untrusted_data>` isolation and a static system prompt for prefix caching.
   - Dispatches read-only tools (`get_campaign_brief`, `get_case_snapshot`, `get_ab_tests`, `inspect_creative`, `get_peer_benchmarks`) in parallel via `ThreadPoolExecutor`, supports `recompute_allocation` for question-embedded `net_value` terms or creative/audit disqualifiers, and enforces `submit_campaign_plan` verification (`max_turns=6`, `max_repairs=2`, deterministic fallback).
   - Supports both Google Gemini (`google-genai`) and OpenAI (`openai`) backends with retry backoff, rate limiting, and token logging (`usage_tracker.py`).

---

## Setup

Python **3.11+** is recommended (developed on Python 3.12.3).

```bash
# From the repository root (or inside the extracted code.zip directory):
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt   # or: pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API key(s):

```bash
cp .env.example .env
# Edit .env to set GEMINI_API_KEY=... and/or OPENAI_API_KEY=...
```

---

## Reproducing `output.csv`

From the repository root (containing `dataset/` and `code/`):

```bash
# Pre-transcribe and cache all 88 creative assets (uses GEMINI_API_KEY)
python3 code/media_ai.py --all --workers 1

# Generate output.csv for all 500 scored requests (Gemini default: gemini-3.5-flash-lite)
python3 code/main.py --write-usage-report

# Or run with OpenAI (e.g., gpt-4.1-mini)
python3 code/main.py --provider openai --model gpt-4.1-mini --workers 8 --write-usage-report
```

When running directly inside an extracted `code.zip` directory, pass `--dataset-dir` and `--output`:

```bash
python3 main.py --dataset-dir /path/to/dataset --output /path/to/output.csv --write-usage-report
```

For a 100% deterministic offline run without LLM API calls:

```bash
python3 code/main.py --offline
```

---

## Running the Evaluator

**1. 37-Case Sample Golden Benchmark (checks header, JSON contract, budget sum, exact allocations, unallocated budget, and every primary/secondary metric against `dataset/sample_output.csv`):**

```bash
python3 code/main.py --sample --output code/.cache/sample_output_pred.csv
python3 code/evaluation/main.py \
  --requests dataset/sample_marketing_requests.csv \
  --predictions code/.cache/sample_output_pred.csv \
  --golden dataset/sample_output.csv
```

**2. 500-Case Standalone Audit (writes `evaluation/evaluation.md`):**

```bash
python3 code/evaluation/main.py \
  --requests dataset/marketing_requests.csv \
  --predictions output.csv \
  --report code/evaluation/evaluation.md
```

### How the Evaluator Reviews Decisions
- **Golden mode (`--golden`):** Verifies CSV header order, parses all five `_json` columns, checks `sum(allocation_usd) + unallocated_budget_usd == budget_usd`, compares every `(ad_variant_id, scope_id)` allocation amount, and verifies primary/secondary metric values, statuses, and `meets_limit` flags against `dataset/sample_output.csv`.
- **Standalone audit mode (500 scored cases):** Audits each row across **Evidence** (valid JSON arrays and non-empty `evidence_refs_json`), **Reasoning** (non-empty `decision_metrics_json` and `rationale`), and **Decision** (exact budget reconciliation, non-negative allocations, valid eligible `case_id` scopes within `case_scopes.max_spend_usd`, and valid `campaign` ads matching `campaign_id`). Result on the submitted `output.csv`: **500 / 500 PASS** (`evaluation/evaluation.md`).

---

## How A/B Comparisons Work

- `get_ab_tests` retrieves completed comparisons from `ab_tests.sqlite` where `reported_on <= as_of`, groups deliveries by `arm_id` (pooling multi-delivery arms), and attaches latest pre-cutoff `outcome_reports` and `secondary_reports`.
- In `submit_campaign_plan`:
  - **`status: "analyzed"`** entries must cite an exact `comparison_id` and exact `arm_id` strings from the case's `ab_tests` records, summarize primary/secondary movements and limit compliance in `finding`, and respect multi-variable confounding rules.
  - **`status: "proposed"`** entries use `comparison_id: null`, state `varied`, `held_fixed`, and a quantitative `decision_rule`, and when test pricing/deadlines are supplied, verify `available_for_test_usd == unallocated_budget_usd` and `fits_budget == (estimated_cost_usd <= available_for_test_usd)`.

---

## Model Costs & Nondeterminism

Summary from `evaluation/usage_report.md` for the 500-request run (including media transcription and multi-provider completion after Gemini quota exhaustion):

| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `google` | `gemini-3.5-flash-lite` | 524 | 2,202,576 | 174,535 | 366,654 | 2,377,111 | \$0.2901 |
| `openai` | `gpt-4.1-mini` | 697 | 2,522,206 | 139,548 | 329,856 | 2,661,754 | \$1.2322 |
| **Total** | — | **1,221** | **4,724,782** | **314,083** | **696,510** | **5,038,865** | **\$1.5222** |

- **Average tokens per request:** `10,077.7` | **Estimated cost per request:** `\$0.003044`

### Nondeterminism Notes
- Core SQLite joins, `as_of` cutoffs, metric calculations, limit checks, and baseline allocations in `data_loader.py` and `metrics_and_budget.py` are **100% deterministic**.
- LLM calls use `temperature=0.0`, but natural-language `rationale`, `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, and `recompute_allocation` tool calls remain subject to provider-side inference nondeterminism and model version updates.
- When `code/.cache/cases/` is populated, `agent.py` reuses verified per-case outputs across providers (the submitted 500-case run reused 178 verified `gemini-3.5-flash-lite` cases plus 322 `gpt-4.1-mini` cases, with `0` fallbacks). Pass `--no-cache` for a clean single-provider re-run.
