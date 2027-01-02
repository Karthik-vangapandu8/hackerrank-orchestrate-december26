"""CLI entrypoint for the HackerRank Orchestrate December 2026 campaign-planning agent."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Ensure `code/` is importable when invoked as `python3 code/main.py`
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import AgentRunResult, run_case_agent
from data_loader import DatasetStore, MarketingRequest, load_requests
from media_ai import DEFAULT_MODEL
from usage_tracker import write_usage_report

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _save_trace(result: AgentRunResult, traces_dir: Path) -> None:
    traces_dir.mkdir(parents=True, exist_ok=True)
    out_path = traces_dir / f"{result.case_id}.json"
    out_path.write_text(
        json.dumps(
            {
                "case_id": result.case_id,
                "model": result.model,
                "prompt_version": result.prompt_version,
                "used_fallback": result.used_fallback,
                "from_cache": result.from_cache,
                "trace": result.trace,
                "row": result.row,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the hybrid marketing campaign-planning agent.")
    parser.add_argument("--sample", action="store_true", help="Use dataset/sample_marketing_requests.csv (37 cases)")
    parser.add_argument("--case", type=str, default=None, help="Run specific case_id(s), comma-separated (e.g. case_01)")
    parser.add_argument("--offline", action="store_true", help="Run deterministic offline mode without Gemini API calls")
    parser.add_argument("--no-cache", action="store_true", help="Bypass per-case result cache")
    parser.add_argument("--provider", type=str, choices=["google", "openai"], default="google", help="LLM provider")
    parser.add_argument("--model", type=str, default=None, help="Model name (defaults: gemini-3.5-flash-lite / gpt-4.1-mini)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker threads for multi-case runs")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path (default: output.csv for full run)")
    parser.add_argument("--traces-dir", type=Path, default=Path("code/traces"))
    parser.add_argument("--write-usage-report", action="store_true", help="Write code/evaluation/usage_report.md")
    args = parser.parse_args()
    if args.model is None:
        args.model = "gpt-4.1-mini" if args.provider == "openai" else DEFAULT_MODEL

    requests_path = (
        args.dataset_dir / "sample_marketing_requests.csv"
        if args.sample
        else args.dataset_dir / "marketing_requests.csv"
    )
    reqs: list[MarketingRequest] = load_requests(requests_path)

    if args.case:
        wanted = {c.strip() for c in args.case.split(",") if c.strip()}
        reqs = [r for r in reqs if r.case_id in wanted]
        if not reqs and not args.sample:
            # Convenience fallback: if user ran `--case case_01` without `--sample`, look in sample CSV too
            sample_reqs = load_requests(args.dataset_dir / "sample_marketing_requests.csv")
            reqs = [r for r in sample_reqs if r.case_id in wanted]
        if not reqs:
            print(f"No matching case_id found for: {args.case}", file=sys.stderr)
            return 1

    if args.output is not None:
        output_path = args.output
    elif args.case:
        output_path = Path("code/.cache") / f"single_{reqs[0].case_id}.csv"
    elif args.sample:
        output_path = Path("code/.cache/sample_output_pred.csv")
    else:
        output_path = Path("output.csv")

    store = DatasetStore(args.dataset_dir)
    results_by_id: dict[str, AgentRunResult] = {}

    def _run_one(req: MarketingRequest) -> AgentRunResult:
        bundle = store.load_case_bundle(req)
        res = run_case_agent(
            bundle,
            dataset_dir=args.dataset_dir,
            provider=args.provider,
            model=args.model,
            offline=args.offline,
            use_cache=not args.no_cache,
        )
        _save_trace(res, args.traces_dir)
        return res

    if len(reqs) == 1 or args.workers <= 1:
        for req in reqs:
            res = _run_one(req)
            results_by_id[res.case_id] = res
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run_one, r): r.case_id for r in reqs}
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                results_by_id[res.case_id] = res
                done += 1
                if done % 25 == 0 or done == len(reqs):
                    fb = sum(1 for r in results_by_id.values() if r.used_fallback)
                    cc = sum(1 for r in results_by_id.values() if r.from_cache)
                    print(f"Progress: {done}/{len(reqs)} (cached={cc}, fallback={fb})", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for req in reqs:
            writer.writerow(results_by_id[req.case_id].row)

    fallback_count = sum(1 for r in results_by_id.values() if r.used_fallback)
    cache_count = sum(1 for r in results_by_id.values() if r.from_cache)
    print(
        f"Completed {len(reqs)} case(s) -> {output_path} "
        f"(cached={cache_count}, fallback={fallback_count}, mode={'offline' if args.offline else args.model})"
    )

    if args.write_usage_report:
        rp = write_usage_report(num_requests=len(reqs))
        print(f"Wrote usage report -> {rp}")

    if args.case:
        for req in reqs:
            res = results_by_id[req.case_id]
            print(f"\n=== Tool Trace: {req.case_id} (fallback={res.used_fallback}, cached={res.from_cache}) ===")
            print(json.dumps(res.trace, indent=2, ensure_ascii=False))
            print(f"\n=== Output Row: {req.case_id} ===")
            print(json.dumps(res.row, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
