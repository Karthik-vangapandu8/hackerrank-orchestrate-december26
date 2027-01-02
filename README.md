# HackerRank Orchestrate · December 2026 — Campaign Budget Allocation Agent

A hybrid **deterministic + multimodal parallel tool-calling agent** built for **HackerRank Orchestrate (December 2026): *"Are the Campaigns Working?"*** — deciding how a marketing agency should allocate remaining campaign budgets across 30 client campaigns and 500 scored decision requests using historical evidence strictly bounded by each request's `as_of` cutoff date.

| Benchmark / Metric | Result |
| --- | --- |
| **37-Case Golden Sample Benchmark** (`dataset/sample_output.csv`) | **37 / 37 exact match** (allocations, unallocated budget, primary & secondary metrics, JSON contract) |
| **500-Case Scored Audit** (`code/evaluation/evaluation.md`) | **500 / 500 PASS** across Evidence, Reasoning, and Decision |
| **Agent Verification Rate** | **500 / 500 verified** (`0` deterministic fallbacks) |
| **Total LLM Cost (500 requests + 88 media assets)** | **$1.5222** (`$0.003044` / request · 5,038,865 tokens across 1,221 calls) |

See [`problem_statement.md`](./problem_statement.md) for the full challenge specification and [`code/README.md`](./code/README.md) for the packaged solution guide.

---

## Problem-Solving Approach

Rather than prompting an LLM directly over raw SQLite tables—where arithmetic drift, temporal leakage, and schema violations compound across 500 requests—we built the solution in four deliberate stages:

### 1. Schema & Edge-Case Audit Before Writing Solver Code
We first audited all 8 SQLite databases, 30 campaign briefs, and 37 golden sample plans to surface hidden constraints before designing the pipeline:
- **Versioned `ad_limits`:** 194 multi-row pairs (68 where `effective_on != reported_on`) requiring both `reported_on <= as_of` and `effective_on <= as_of` with latest-row deduplication.
- **Restated reports:** 167 restated `outcome_reports` pairs and 76 restated `secondary_reports` pairs that must be deduplicated to the latest `reported_on <= as_of` row rather than summed.
- **Question-embedded rules:** Requests specifying per-ad `net_value` parameters, `incentive_cost_usd`, or `>=` quality floors directly in the natural-language question.
- **Multi-delivery pooling:** Multiple deliveries per `(scope_id, ad_id)` and multi-delivery A/B test arms that must be aggregated before computing rates.
- **Capacity spillover:** Interaction between `case_scopes.max_spend_usd`, `ad_limits.remaining_capacity`, and `$0` hard blocks.
- **Creative & measurement disqualifiers:** Ads disqualified by visual/audio content, language mismatch, or incompatible `measurement_definition`—requiring feedback from the agent back into the allocator.
- **A/B test feasibility:** Validating `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` (including one-time setup fees and delivery + reporting lead times).

### 2. Hybrid Separation of Concerns
We split the problem cleanly along the boundary between **exact computation** and **semantic/multimodal reasoning**:
- **100% Deterministic Python** owns SQLite joins, `as_of` temporal cutoffs, latest-row deduplication, primary/secondary metric math, limit checks (`<=` and `>=`), scope/ad caps, and greedy budget allocation.
- **Multimodal Tool-Calling LLM Agent** owns image/video creative inspection, creative recommendations with video timestamps, A/B test interpretation (including confounding detection) and future test proposals, grounded evidence citations, rationales, and triggering `recompute_allocation` whenever a question-level or creative rule modifies eligible ads or `net_value` terms.

### 3. Evaluator-First Development
We implemented `code/evaluation/main.py` *before* the agent so every change could be measured against the 37 golden plans in `dataset/sample_output.csv`.
- The first deterministic baseline scored **37/37 on decision metrics** and **35/37 on allocations**.
- Inspecting the two mismatches (`case_16` and `case_26`) uncovered the **scope spillover rule**: when the top-ranked ad in a scope hits an `ad_limit` cap leaving unused scope budget, the next fundable ad fills the remaining scope capacity.
- Fixing that rule brought the deterministic core to **37/37 exact match** before a single LLM call was added.

### 4. Verification Gate, Self-Repair & Multi-Provider Resilience
- **One-time multimodal caching:** All 88 `.jpg`/`.mp4` creatives were transcribed once via inline bytes (`gemini-3.5-flash-lite`) into Pydantic-validated `MediaTranscript` objects (`code/.cache/media.json`), eliminating redundant multimodal calls across the 500 cases.
- **Deterministic verification gate:** Every agent submission passes through `submit_campaign_plan`, which validates Pydantic schemas, budget reconciliation (`sum(allocations) + unallocated == budget_usd`), exact `comparison_id` / `arm_id` grounding, and test feasibility. Failed submissions return structured error feedback for up to **2 self-repair turns** (`max_turns=6`), with a deterministic fallback safety net.
- **Multi-provider execution with verified cache reuse:** Both Google Gemini (`google-genai`) and OpenAI (`openai`) share identical native JSON tool schemas, parallel tool dispatch, and per-case verified caching—allowing the 500-case run to seamlessly combine 178 verified Gemini cases and 322 verified OpenAI cases with **0 fallbacks**.

---

## Architecture

```mermaid
flowchart TD
    Req["marketing_requests.csv<br/>(case_id, as_of, budget, rules, question)"] --> Loader["1. Data & Temporal Cutoff Layer<br/>code/data_loader.py"]
    DB[("8 SQLite Databases +<br/>30 Campaign Briefs")] --> Loader
    Loader -->|"Strict <= as_of &<br/>latest-row dedup"| Alloc["2. Deterministic Metrics & Allocator<br/>code/metrics_and_budget.py"]

    Media[("88 Creative Assets<br/>dataset/media/*.jpg, *.mp4")] --> MediaAI["3. Multimodal Transcriber<br/>code/media_ai.py"]
    MediaAI -->|"Pydantic MediaTranscript<br/>cached once"| Cache[("code/.cache/media.json")]

    Alloc -->|"Baseline allocations &<br/>exact metrics"| Agent["4. Parallel Tool-Calling Agent<br/>code/agent.py + prompts/*.j2"]
    Cache --> Tools["Tool Layer (ThreadPoolExecutor)<br/>code/agent_tools.py"]
    Loader --> Tools
    Agent <-->|"Parallel read-only tools +<br/>recompute_allocation"| Tools

    Agent --> Gate{"5. submit_campaign_plan<br/>Verification Gate"}
    Gate -->|"Schema / math / ID error<br/>(up to 2 repairs)"| Agent
    Gate -->|"Verified"| Out["output.csv + code/traces/*.json"]

    Out --> Eval["6. Evaluator<br/>code/evaluation/main.py"]
    Eval --> Reports["code/evaluation/evaluation.md<br/>code/evaluation/usage_report.md"]
```

### Component Breakdown

| Layer | Files | Responsibility |
| --- | --- | --- |
| **Data & Cutoff Layer** | [`code/data_loader.py`](./code/data_loader.py) | Loads all 8 SQLite databases and 30 campaign briefs into an in-memory `DatasetStore`; enforces `delivery_date <= as_of`, `reported_on <= as_of`, `effective_on <= as_of`, and latest-row deduplication. |
| **Metrics & Allocator** | [`code/metrics_and_budget.py`](./code/metrics_and_budget.py) | Computes primary metrics (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), secondary metrics (`<=` / `>=` limits), eligibility, scope + `ad_limits` caps, and greedy budget allocation with spillover. |
| **Media Transcription** | [`code/media_ai.py`](./code/media_ai.py) | Sends `.jpg` (`image/jpeg`) and `.mp4` (`video/mp4`) inline to `gemini-3.5-flash-lite`, validates structured `MediaTranscript` / `VideoScene` (`MM:SS` timestamps) via Pydantic, and caches to `code/.cache/media.json`. |
| **Prompts & Isolation** | [`code/prompt_loader.py`](./code/prompt_loader.py), [`code/prompts/`](./code/prompts/) | Versioned Jinja2 templates (`system_v1.j2`, `case_user_v1.j2`, `repair_v1.j2`) with a static system prompt for prefix caching and `<untrusted_data>` delimiters around dataset text. |
| **Tools & Gate** | [`code/agent_tools.py`](./code/agent_tools.py) | Native JSON schemas for parallel read-only tools (`get_campaign_brief`, `get_case_snapshot`, `get_ab_tests`, `inspect_creative`, `get_peer_benchmarks`), `recompute_allocation`, and the `submit_campaign_plan` verification gate. |
| **Agent Orchestrator** | [`code/agent.py`](./code/agent.py), [`code/usage_tracker.py`](./code/usage_tracker.py) | Multi-provider loop (`google-genai` and `openai`) with `ThreadPoolExecutor` parallel tool dispatch, rate limiting, retry backoff, per-case verified caching, trace export, and token/cost accounting. |
| **CLI & Evaluator** | [`code/main.py`](./code/main.py), [`code/evaluation/main.py`](./code/evaluation/main.py) | End-to-end runner (`--sample`, `--case`, `--offline`, `--provider`, `--workers`) and dual-mode evaluator (golden sample comparison + 500-case standalone audit). |

---

## Evaluation & Cost Breakdown

### Standalone 500-Case Audit (`code/evaluation/evaluation.md`)
- **Header & JSON contract:** Valid (`500 / 500`)
- **Evidence / Reasoning / Decision verdicts:** **500 / 500 PASS** (non-empty grounded `evidence_refs_json`, valid `decision_metrics_json` and `rationale`, exact budget reconciliation, eligible scopes within caps, and valid campaign ads).

### Token Usage & Cost (`code/evaluation/usage_report.md`)

| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `google` | `gemini-3.5-flash-lite` | 524 | 2,202,576 | 174,535 | 366,654 | 2,377,111 | $0.2901 |
| `openai` | `gpt-4.1-mini` | 697 | 2,522,206 | 139,548 | 329,856 | 2,661,754 | $1.2322 |
| **Total** | — | **1,221** | **4,724,782** | **314,083** | **696,510** | **5,038,865** | **$1.5222** |

---

## Quick Start & Reproducibility

### 1. Environment Setup (Python 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt

cp .env.example .env
# Add GEMINI_API_KEY and/or OPENAI_API_KEY to .env
```

### 2. Run the Pipeline

```bash
# Pre-transcribe and cache all 88 creative assets
python3 code/media_ai.py --all --workers 1

# Generate output.csv for all 500 scored requests (Gemini default)
python3 code/main.py --write-usage-report

# Or run with OpenAI
python3 code/main.py --provider openai --model gpt-4.1-mini --workers 8 --write-usage-report

# Or run 100% deterministic offline baseline (no API calls)
python3 code/main.py --offline
```

### 3. Run the Evaluator

```bash
# 37-case golden sample benchmark
python3 code/main.py --sample --output code/.cache/sample_output_pred.csv
python3 code/evaluation/main.py \
  --requests dataset/sample_marketing_requests.csv \
  --predictions code/.cache/sample_output_pred.csv \
  --golden dataset/sample_output.csv

# 500-case standalone audit
python3 code/evaluation/main.py \
  --requests dataset/marketing_requests.csv \
  --predictions output.csv \
  --report code/evaluation/evaluation.md
```

---

## Repository Structure

```text
.
├── README.md                     # Project overview, problem-solving approach & architecture
├── problem_statement.md          # Challenge specification and output contract
├── dataset/                      # 8 SQLite DBs, 30 campaign briefs, 88 media files, request CSVs
└── code/
    ├── README.md                 # Packaged solution README (included in code.zip)
    ├── requirements.txt          # Pinned Python dependencies
    ├── main.py                   # CLI entrypoint
    ├── data_loader.py            # SQLite + brief loader with strict as_of cutoffs
    ├── metrics_and_budget.py     # Deterministic metrics, limits & budget allocator
    ├── media_ai.py               # Multimodal image/video transcriber with Pydantic + cache
    ├── prompt_loader.py          # Jinja2 prompt renderer
    ├── prompts/                  # Versioned prompt templates (system_v1, case_user_v1, repair_v1)
    ├── agent_tools.py            # Parallel tools, recompute_allocation & verification gate
    ├── agent.py                  # Gemini / OpenAI parallel tool-calling orchestrator
    ├── usage_tracker.py          # Rate limiting, token logging & cost reporting
    ├── traces/                   # 500 per-case execution traces
    └── evaluation/
        ├── main.py               # Golden benchmark & standalone 500-case auditor
        ├── evaluation.md         # 500/500 PASS audit report
        └── usage_report.md       # Full-run token and cost breakdown
```
