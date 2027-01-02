"""Evaluator for HackerRank Orchestrate - December 2026 campaign plans.

Supports two modes:
1. Golden comparison mode (`--golden dataset/sample_output.csv`):
   Scores predictions against the 37 worked sample plans and prints detailed
   allocation, budget, and decision-metric diffs for every mismatching case.
2. Standalone audit mode (no `--golden`):
   Audits every row of a predictions CSV against the input requests and SQLite
   evidence (Evidence, Reasoning, Decision) and writes `evaluation.md`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from pathlib import Path
from typing import Any

REQUIRED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _floats_close(a: float | None, b: float | None, tol: float = 0.02) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return math.isclose(a, b, rel_tol=1e-4, abs_tol=tol)


def _load_csv_by_case(path: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            rows[row["case_id"]] = row
    return fieldnames, rows


def _parse_json_cell(raw: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc}"
    if not isinstance(parsed, list):
        return None, f"Expected JSON array, got {type(parsed).__name__}"
    return parsed, None


def _alloc_map(allocs: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for item in allocs:
        ad_id = str(item.get("ad_variant_id", ""))
        scope = item.get("scope") or {}
        scope_id = str(scope.get("scope_id", "")) if isinstance(scope, dict) else str(scope)
        amt = float(item.get("allocation_usd", 0.0))
        key = (ad_id, scope_id)
        out[key] = out.get(key, 0.0) + amt
    return out


def _metric_map(metrics: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for item in metrics:
        ad_id = str(item.get("ad_variant_id", ""))
        scope = item.get("scope") or {}
        scope_id = str(scope.get("scope_id", "")) if isinstance(scope, dict) else str(scope)
        out[(ad_id, scope_id)] = item
    return out


def compare_against_golden(
    requests_path: Path,
    predictions_path: Path,
    golden_path: Path,
    verbose: bool = True,
) -> dict[str, Any]:
    _, reqs = _load_csv_by_case(requests_path)
    pred_cols, preds = _load_csv_by_case(predictions_path)
    _, golds = _load_csv_by_case(golden_path)

    header_ok = pred_cols == REQUIRED_COLUMNS
    results: list[dict[str, Any]] = []

    alloc_exact = 0
    unalloc_exact = 0
    budget_reconciles = 0
    metrics_exact = 0
    contract_ok_count = 0

    for case_id, gold_row in golds.items():
        req = reqs.get(case_id, {})
        budget_usd = _safe_float(req.get("budget_usd")) or 0.0
        pred_row = preds.get(case_id)
        issues: list[str] = []

        if pred_row is None:
            issues.append("MISSING_ROW")
            results.append({"case_id": case_id, "ok": False, "issues": issues})
            continue

        parsed_pred: dict[str, list[dict[str, Any]]] = {}
        parsed_gold: dict[str, list[dict[str, Any]]] = {}
        json_ok = True
        for col in JSON_COLUMNS:
            p_val, p_err = _parse_json_cell(pred_row.get(col, ""))
            g_val, _ = _parse_json_cell(gold_row.get(col, "[]"))
            if p_err is not None or p_val is None:
                issues.append(f"{col}: {p_err}")
                json_ok = False
                parsed_pred[col] = []
            else:
                parsed_pred[col] = p_val
            parsed_gold[col] = g_val or []

        if json_ok:
            contract_ok_count += 1

        # Budget reconciliation
        p_allocs = _alloc_map(parsed_pred["allocations_json"])
        g_allocs = _alloc_map(parsed_gold["allocations_json"])
        p_unalloc = _safe_float(pred_row.get("unallocated_budget_usd"))
        g_unalloc = _safe_float(gold_row.get("unallocated_budget_usd"))

        if p_unalloc is not None and _floats_close(sum(p_allocs.values()) + p_unalloc, budget_usd, tol=0.01):
            budget_reconciles += 1
        else:
            issues.append(
                f"BUDGET_MISMATCH: sum(alloc)={sum(p_allocs.values()):.2f} + unalloc={p_unalloc} != budget={budget_usd:.2f}"
            )

        # Unallocated exact
        if _floats_close(p_unalloc, g_unalloc, tol=0.01):
            unalloc_exact += 1
        else:
            issues.append(f"UNALLOC_DIFF: pred={p_unalloc} vs gold={g_unalloc}")

        # Allocation exact
        alloc_match = set(p_allocs.keys()) == set(g_allocs.keys()) and all(
            _floats_close(p_allocs[k], g_allocs[k], tol=0.01) for k in g_allocs
        )
        if alloc_match:
            alloc_exact += 1
        else:
            issues.append(f"ALLOC_DIFF: pred={p_allocs} vs gold={g_allocs}")

        # Decision metrics comparison (only check entries present in golden + flag missing/extra)
        p_metrics = _metric_map(parsed_pred["decision_metrics_json"])
        g_metrics = _metric_map(parsed_gold["decision_metrics_json"])
        metric_diffs: list[str] = []

        missing_keys = set(g_metrics.keys()) - set(p_metrics.keys())
        extra_keys = set(p_metrics.keys()) - set(g_metrics.keys())
        if missing_keys:
            metric_diffs.append(f"missing_pairs={sorted(missing_keys)}")
        if extra_keys:
            metric_diffs.append(f"extra_pairs={sorted(extra_keys)}")

        for key in sorted(set(g_metrics.keys()) & set(p_metrics.keys())):
            gm = g_metrics[key]
            pm = p_metrics[key]
            gp = gm.get("primary") or {}
            pp = pm.get("primary") or {}
            if gp.get("status") != pp.get("status") or not _floats_close(
                _safe_float(gp.get("value")), _safe_float(pp.get("value")), tol=0.05
            ):
                metric_diffs.append(
                    f"{key} primary: pred=({pp.get('value')}, {pp.get('status')}) vs gold=({gp.get('value')}, {gp.get('status')})"
                )
            gs = gm.get("secondary") or {}
            ps = pm.get("secondary") or {}
            if (
                gs.get("status") != ps.get("status")
                or gs.get("meets_limit") != ps.get("meets_limit")
                or not _floats_close(_safe_float(gs.get("value")), _safe_float(ps.get("value")), tol=0.05)
            ):
                metric_diffs.append(
                    f"{key} secondary: pred=({ps.get('value')}, {ps.get('status')}, meets={ps.get('meets_limit')}) "
                    f"vs gold=({gs.get('value')}, {gs.get('status')}, meets={gs.get('meets_limit')})"
                )

        if not metric_diffs:
            metrics_exact += 1
        else:
            issues.append("METRICS_DIFF: " + "; ".join(metric_diffs[:5]))

        results.append(
            {
                "case_id": case_id,
                "alloc_match": alloc_match,
                "unalloc_match": _floats_close(p_unalloc, g_unalloc, tol=0.01),
                "metrics_match": not metric_diffs,
                "issues": issues,
            }
        )

    total = len(golds)
    summary = {
        "total": total,
        "header_ok": header_ok,
        "contract_ok": contract_ok_count,
        "budget_reconciles": budget_reconciles,
        "alloc_exact": alloc_exact,
        "unalloc_exact": unalloc_exact,
        "metrics_exact": metrics_exact,
        "cases": results,
    }

    if verbose:
        print(f"=== Sample Evaluation Summary ({total} cases) ===")
        print(f"  Header exact       : {header_ok}")
        print(f"  JSON contract OK   : {contract_ok_count}/{total}")
        print(f"  Budget reconciles  : {budget_reconciles}/{total}")
        print(f"  Allocations exact  : {alloc_exact}/{total}")
        print(f"  Unallocated exact  : {unalloc_exact}/{total}")
        print(f"  Metrics exact      : {metrics_exact}/{total}")
        mismatches = [r for r in results if r["issues"]]
        if mismatches:
            print(f"\n=== Mismatches ({len(mismatches)} cases) ===")
            for r in mismatches:
                print(f"  [{r['case_id']}]")
                for iss in r["issues"]:
                    print(f"    - {iss}")

    return summary


def audit_predictions_standalone(
    requests_path: Path,
    predictions_path: Path,
    dataset_dir: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Audit predictions without golden labels and write evaluation/evaluation.md."""
    _, reqs = _load_csv_by_case(requests_path)
    pred_cols, preds = _load_csv_by_case(predictions_path)

    scopes_conn = sqlite3.connect(dataset_dir / "case_scopes.sqlite")
    scope_info: dict[str, tuple[str | None, int | None, float | None]] = {}
    for sid, cid, elig, cap in scopes_conn.execute(
        "SELECT scope_id, case_id, eligible, max_spend_usd FROM case_scopes"
    ):
        scope_info[sid] = (cid, elig, cap)
    scopes_conn.close()

    ads_conn = sqlite3.connect(dataset_dir / "ads.sqlite")
    ad_info: dict[str, tuple[str, str]] = {}
    for aid, camp_id, src in ads_conn.execute("SELECT ad_id, campaign_id, ad_source FROM ads"):
        ad_info[aid] = (camp_id, src)
    ads_conn.close()

    lines: list[str] = [
        "# Campaign Plan Evaluation Report",
        "",
        f"- Predictions file: `{predictions_path}`",
        f"- Requests file: `{requests_path}`",
        f"- Header valid: `{pred_cols == REQUIRED_COLUMNS}`",
        "",
        "## Per-Case Verdicts",
        "",
        "| case_id | Verdict | Evidence | Reasoning | Decision | Notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    pass_count = 0
    for case_id, req in reqs.items():
        pred = preds.get(case_id)
        if pred is None:
            lines.append(f"| {case_id} | FAIL | FAIL | FAIL | FAIL | Missing output row |")
            continue

        ev_ok = True
        rs_ok = True
        dc_ok = True
        notes: list[str] = []

        parsed: dict[str, list[dict[str, Any]]] = {}
        for col in JSON_COLUMNS:
            val, err = _parse_json_cell(pred.get(col, ""))
            if err or val is None:
                ev_ok = rs_ok = dc_ok = False
                notes.append(f"{col} invalid JSON")
                parsed[col] = []
            else:
                parsed[col] = val

        # Evidence check
        if not parsed["evidence_refs_json"]:
            ev_ok = False
            notes.append("No evidence_refs")

        # Reasoning check
        if not parsed["decision_metrics_json"] or not (pred.get("rationale") or "").strip():
            rs_ok = False
            notes.append("Missing metrics or rationale")

        # Decision check: budget, eligibility, scope caps, campaign ad source
        budget = _safe_float(req.get("budget_usd")) or 0.0
        unalloc = _safe_float(pred.get("unallocated_budget_usd"))
        allocs = parsed["allocations_json"]
        total_alloc = sum(float(a.get("allocation_usd", 0.0)) for a in allocs)
        if unalloc is None or unalloc < -1e-6 or not _floats_close(total_alloc + unalloc, budget, tol=0.01):
            dc_ok = False
            notes.append(f"Budget mismatch ({total_alloc:.2f}+{unalloc}!={budget:.2f})")

        scope_spend: dict[str, float] = {}
        for a in allocs:
            aid = str(a.get("ad_variant_id", ""))
            sc = a.get("scope") or {}
            sid = str(sc.get("scope_id", "")) if isinstance(sc, dict) else str(sc)
            amt = float(a.get("allocation_usd", 0.0))
            if amt < 0:
                dc_ok = False
                notes.append(f"Negative allocation for {aid}/{sid}")
            if sid not in scope_info:
                dc_ok = False
                notes.append(f"Unknown scope {sid}")
            else:
                sc_cid, elig, sc_cap = scope_info[sid]
                if sc_cid != case_id or elig != 1:
                    dc_ok = False
                    notes.append(f"Ineligible/wrong-case scope {sid}")
                scope_spend[sid] = scope_spend.get(sid, 0.0) + amt
                if sc_cap is not None and scope_spend[sid] > sc_cap + 0.01:
                    dc_ok = False
                    notes.append(f"Scope {sid} cap exceeded")
            if aid not in ad_info or ad_info[aid][1] != "campaign" or ad_info[aid][0] != req["campaign_id"]:
                dc_ok = False
                notes.append(f"Invalid/peer/wrong-campaign ad {aid}")

        verdict = "PASS" if (ev_ok and rs_ok and dc_ok) else "FAIL"
        if verdict == "PASS":
            pass_count += 1
        note_str = "; ".join(notes) if notes else "OK"
        lines.append(
            f"| {case_id} | {verdict} | {'PASS' if ev_ok else 'FAIL'} | "
            f"{'PASS' if rs_ok else 'FAIL'} | {'PASS' if dc_ok else 'FAIL'} | {note_str} |"
        )

    lines.insert(5, f"- Summary: **{pass_count}/{len(reqs)}** cases PASS")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Standalone audit complete: {pass_count}/{len(reqs)} PASS -> {report_path}")
    return {"total": len(reqs), "pass": pass_count, "report": str(report_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate campaign allocation predictions.")
    parser.add_argument("--requests", type=Path, default=Path("dataset/sample_marketing_requests.csv"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--golden", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--report", type=Path, default=Path("code/evaluation/evaluation.md"))
    args = parser.parse_args()

    if args.golden is not None:
        summary = compare_against_golden(args.requests, args.predictions, args.golden, verbose=True)
        return 0 if summary["alloc_exact"] == summary["total"] else 1
    else:
        summary = audit_predictions_standalone(args.requests, args.predictions, args.dataset_dir, args.report)
        return 0 if summary["pass"] == summary["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
