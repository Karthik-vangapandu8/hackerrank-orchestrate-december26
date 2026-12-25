"""Evaluate sample_predictions.csv against dataset/sample_output.csv."""

import argparse
import csv
import json
from pathlib import Path


JSON_COLS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def load_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}


def _scope_id(obj: dict) -> str:
    sc = obj.get("scope")
    if isinstance(sc, dict):
        return str(sc.get("scope_id") or "")
    return str(obj.get("scope_id") or "")


def _alloc_set(items: list[dict]) -> set[tuple[str, str, float]]:
    return {
        (str(x.get("ad_variant_id") or ""), _scope_id(x), round(float(x.get("allocation_usd") or 0), 2))
        for x in items
    }


def _metrics_map(items: list[dict]) -> dict[tuple[str, str], dict]:
    return {(str(x.get("ad_variant_id") or ""), _scope_id(x)): x for x in items}


def _num_eq(a: object, b: object, tol: float = 0.05) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return str(a) == str(b)


def evaluate(truth_path: Path, pred_path: Path) -> int:
    truth = load_csv(truth_path)
    if not pred_path.exists():
        print(f"Predictions file not found: {pred_path}")
        return 1
    preds = load_csv(pred_path)
    total = len(truth)

    scores = {
        "valid_json": 0,
        "unallocated_budget_usd": 0,
        "allocations_json": 0,
        "decision_metrics_json": 0,
        "creative_recommendations_json": 0,
        "comparisons_json": 0,
        "evidence_refs_recall": [],
    }
    mismatches = []

    for cid, exp in sorted(truth.items()):
        got = preds.get(cid)
        if not got:
            mismatches.append((cid, "MISSING_ROW", "present", "missing"))
            continue

        json_ok = True
        exp_j, got_j = {}, {}
        for col in JSON_COLS:
            exp_j[col] = json.loads(exp[col])
            try:
                val = json.loads(got[col])
                if not isinstance(val, list):
                    raise ValueError("not a list")
                got_j[col] = val
            except Exception as exc:
                json_ok = False
                got_j[col] = []
                mismatches.append((cid, col, "valid JSON list", f"bad JSON: {exc}"))
        if json_ok:
            scores["valid_json"] += 1

        if _num_eq(exp["unallocated_budget_usd"], got.get("unallocated_budget_usd", ""), tol=0.01):
            scores["unallocated_budget_usd"] += 1
        else:
            mismatches.append((cid, "unallocated_budget_usd", exp["unallocated_budget_usd"], got.get("unallocated_budget_usd")))

        if _alloc_set(exp_j["allocations_json"]) == _alloc_set(got_j["allocations_json"]):
            scores["allocations_json"] += 1
        else:
            mismatches.append((cid, "allocations_json", sorted(_alloc_set(exp_j["allocations_json"])), sorted(_alloc_set(got_j["allocations_json"]))))

        em = _metrics_map(exp_j["decision_metrics_json"])
        gm = _metrics_map(got_j["decision_metrics_json"])
        metrics_ok = True
        for key, ev in em.items():
            gv = gm.get(key)
            if not gv:
                metrics_ok = False
                break
            ep, gp = ev.get("primary", {}), gv.get("primary", {})
            es, gs = ev.get("secondary", {}), gv.get("secondary", {})
            if ep.get("status") != gp.get("status") or not _num_eq(ep.get("value"), gp.get("value")):
                metrics_ok = False
                break
            if es.get("status") != gs.get("status") or es.get("meets_limit") != gs.get("meets_limit") or not _num_eq(es.get("value"), gs.get("value")):
                metrics_ok = False
                break
        if metrics_ok:
            scores["decision_metrics_json"] += 1
        else:
            mismatches.append((cid, "decision_metrics_json", f"{len(em)} entries", f"{len(gm)} entries (mismatch)"))

        ec_ids = {str(x.get("ad_variant_id")) for x in exp_j["creative_recommendations_json"]}
        gc_ids = {str(x.get("ad_variant_id")) for x in got_j["creative_recommendations_json"]}
        if ec_ids == gc_ids:
            scores["creative_recommendations_json"] += 1
        else:
            mismatches.append((cid, "creative_recommendations_json", sorted(ec_ids), sorted(gc_ids)))

        e_comp = {(x.get("status"), x.get("comparison_id")) for x in exp_j["comparisons_json"]}
        g_comp = {(x.get("status"), x.get("comparison_id")) for x in got_j["comparisons_json"]}
        if e_comp == g_comp:
            scores["comparisons_json"] += 1
        else:
            mismatches.append((cid, "comparisons_json", sorted((str(a), str(b)) for a, b in e_comp), sorted((str(a), str(b)) for a, b in g_comp)))

        e_refs = {str(x.get("source_id")) for x in exp_j["evidence_refs_json"] if x.get("source_id")}
        g_refs = {str(x.get("source_id")) for x in got_j["evidence_refs_json"] if x.get("source_id")}
        recall = len(e_refs & g_refs) / len(e_refs) if e_refs else 1.0
        scores["evidence_refs_recall"].append(recall)

    print(f"Evaluated {total} sample cases against {pred_path.name}")
    for key in ["valid_json", "unallocated_budget_usd", "allocations_json", "decision_metrics_json", "creative_recommendations_json", "comparisons_json"]:
        c = scores[key]
        print(f"  {key:30s}: {c}/{total} ({100 * c / total:.1f}%)")
    avg_rec = sum(scores["evidence_refs_recall"]) / len(scores["evidence_refs_recall"]) if scores["evidence_refs_recall"] else 0.0
    print(f"  {'evidence_refs_recall':30s}: {100 * avg_rec:.1f}%")

    if mismatches:
        print(f"\nFirst {min(10, len(mismatches))} mismatches:")
        for cid, field, ev, gv in mismatches[:10]:
            print(f"  [{cid}] {field}: expected={ev!r} | got={gv!r}")
    return 0


def main() -> int:
    ds = Path(__file__).resolve().parents[2] / "dataset"
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth", type=Path, default=ds / "sample_output.csv")
    parser.add_argument("--pred", type=Path, default=ds / "sample_predictions.csv")
    args = parser.parse_args()
    return evaluate(args.truth, args.pred)


if __name__ == "__main__":
    raise SystemExit(main())
