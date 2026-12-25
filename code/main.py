"""Orchestrator for Are the Campaigns Working? supporting parallel tool-calling agent and batched modes."""

import argparse
import csv
import json
from pathlib import Path

from agent import AgentRuntime
from agent_tools import AgentTools
from creative_and_ab import generate_case_reasoning
from data_loader import load_dataset, read_csv
from media_ai import transcribe_media
from metrics_and_budget import compute_case_numbers


def _assemble_row(req: dict[str, str], num: dict, ai: dict) -> dict[str, str]:
    cid = req["case_id"]
    refs = list(num["evidence_refs"])
    seen = {x["source_id"] for x in refs}
    for extra in ai.get("extra_evidence_refs", []):
        sid = extra.get("source_id")
        if sid and sid not in seen:
            seen.add(sid)
            refs.append({"source_id": sid, "detail": extra.get("detail", "")})

    creative_recs = [
        {k: v for k, v in item.items() if v is not None}
        for item in ai.get("creative_recommendations", [])
    ]
    comparisons = []
    for item in ai.get("comparisons", []):
        c_clean = {k: v for k, v in item.items() if v is not None or k == "comparison_id"}
        if c_clean.get("comparison_id"):
            c_clean["status"] = "analyzed"
        elif c_clean.get("status") == "proposed":
            c_clean["comparison_id"] = None
        comparisons.append(c_clean)

    return {
        "case_id": cid,
        "allocations_json": json.dumps(num["allocations"], ensure_ascii=False),
        "unallocated_budget_usd": str(num["unallocated_budget_usd"]),
        "decision_metrics_json": json.dumps(num["decision_metrics"], ensure_ascii=False),
        "creative_recommendations_json": json.dumps(creative_recs, ensure_ascii=False),
        "comparisons_json": json.dumps(comparisons, ensure_ascii=False),
        "evidence_refs_json": json.dumps(refs, ensure_ascii=False),
        "rationale": ai.get("rationale") or f"Deterministic allocation leaving ${num['unallocated_budget_usd']} unallocated.",
    }


def main() -> int:
    base = Path(__file__).resolve().parents[1]
    ds_dir = base / "dataset"
    cache_dir = Path(__file__).resolve().parent / ".cache"

    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true", help="Run on sample_marketing_requests.csv")
    parser.add_argument("--offline", action="store_true", help="Use cached AI outputs only")
    parser.add_argument("--agent", action="store_true", help="Use parallel tool-calling AgentRuntime")
    parser.add_argument("--case", help="Audit a single case_id and print row + trace")
    args = parser.parse_args()

    ds = load_dataset(ds_dir)
    reqs = read_csv(ds_dir / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv"))
    reqs_by_id = {r["case_id"]: r for r in reqs}

    if args.case:
        if args.case not in reqs_by_id:
            raise SystemExit(f"Unknown case_id: {args.case}")
        reqs = [reqs_by_id[args.case]]

    # 1. Deterministic metrics & budget allocation
    num_results = {req["case_id"]: compute_case_numbers(req, ds) for req in reqs}

    # 2. Cached Vision/Video transcription
    relevant_campaigns = {r["campaign_id"] for r in reqs}
    media_paths = [
        ad["media_path"]
        for cid in relevant_campaigns
        for ad in ds.ads_by_campaign.get(cid, [])
        if ad.get("media_path")
    ]
    media_cache = transcribe_media(media_paths, ds_dir, cache_dir, offline=args.offline)

    # 3. Reasoning via Parallel Tool-Calling Agent or Batched Reasoning
    traces: dict[str, dict] = {}
    if args.agent:
        tools = AgentTools(ds, reqs_by_id, num_results, media_cache)
        runtime = AgentRuntime(tools, cache_dir, offline=args.offline)
        reasoning_cache = {}
        for req in reqs:
            cid = req["case_id"]
            reasoning_cache[cid], traces[cid] = runtime.run_case(cid)
    else:
        reasoning_cache = generate_case_reasoning(reqs, ds, num_results, media_cache, cache_dir, offline=args.offline)

    rows = [_assemble_row(req, num_results[req["case_id"]], reasoning_cache.get(req["case_id"], {})) for req in reqs]

    if args.case:
        cid = args.case
        print(json.dumps({"row": rows[0], "trace": traces.get(cid, {})}, indent=2, ensure_ascii=False))
        return 0

    out_path = ds_dir / ("sample_predictions.csv" if args.sample else "output.csv")
    fieldnames = [
        "case_id", "allocations_json", "unallocated_budget_usd",
        "decision_metrics_json", "creative_recommendations_json",
        "comparisons_json", "evidence_refs_json", "rationale",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
