"""Deterministic metric calculation, limit evaluation, and budget allocation engine.

Computes primary and secondary decision metrics from a pre-cutoff `CaseBundle`,
enforces eligibility, secondary metric limits (`<=` and `>=`), scope caps, and
active `ad_limits`, and outputs exact budget allocations + `unallocated_budget_usd`.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from data_loader import CaseBundle, DatasetStore, DeliveryRecord, load_requests

EPS = 1e-9


@dataclass
class CandidateEvaluation:
    ad_id: str
    scope_id: str
    eligible_scope: bool
    delivery_ids: list[str]
    spend_usd: float
    qualifying_outcomes: int | None
    primary_name: str
    primary_unit: str
    primary_value: float | None
    primary_exact: float | None
    primary_status: str  # confirmed | pending | unavailable
    secondary_name: str
    secondary_value: float | None
    secondary_exact: float | None
    secondary_numerator: int | None
    secondary_denominator: int | None
    secondary_status: str  # confirmed | pending | unavailable
    secondary_operator: str
    secondary_limit: float
    meets_limit: bool | None
    scope_max_spend_usd: float | None
    ad_max_spend_usd: float | None
    remaining_capacity: int | None
    effective_cap_usd: float
    fundable: bool
    disqualification_reasons: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)

    def to_decision_metric_dict(self) -> dict[str, Any]:
        return {
            "ad_variant_id": self.ad_id,
            "scope": {"scope_id": self.scope_id},
            "spend_usd": round(self.spend_usd, 2),
            "qualifying_outcomes": self.qualifying_outcomes,
            "primary": {
                "name": self.primary_name,
                "unit": self.primary_unit,
                "value": self.primary_value,
                "status": self.primary_status,
            },
            "secondary": {
                "name": self.secondary_name,
                "unit": "percent",
                "value": self.secondary_value,
                "status": self.secondary_status,
                "limit": self.secondary_limit,
                "operator": self.secondary_operator,
                "meets_limit": self.meets_limit,
            },
        }


@dataclass
class DeterministicPlan:
    case_id: str
    candidates: list[CandidateEvaluation]
    allocations: list[dict[str, Any]]
    unallocated_budget_usd: float
    decision_metrics: list[dict[str, Any]]
    evidence_refs: list[dict[str, str]]


def _parse_per_ad_contributions(question: str) -> dict[str, float]:
    """Extract per-ad signed contribution values if stated in the request text.

    Matches patterns like:
      "$22 per qualifying unit for ad_09 and $25 for ad_11"
      "ad_09 is $22 and ad_11 is $25"
    """
    out: dict[str, float] = {}
    # Pattern 1: "$22 ... for ad_09"
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s*(?:per\s+[a-zA-Z\s]+?)?\s*for\s+(ad_\d+)", question):
        out[m.group(2)] = float(m.group(1))
    # Pattern 2: "ad_09 ... $22"
    for m in re.finditer(r"\b(ad_\d+)\b[^$.\n]{0,40}?\$(\d+(?:\.\d+)?)", question):
        out.setdefault(m.group(1), float(m.group(2)))
    return out


def _check_secondary_limit(exact_pct: float, operator: str, limit_pct: float) -> bool:
    if operator == "<=":
        return exact_pct <= limit_pct + EPS
    if operator == ">=":
        return exact_pct >= limit_pct - EPS
    if operator == "<":
        return exact_pct < limit_pct - EPS
    if operator == ">":
        return exact_pct > limit_pct + EPS
    raise ValueError(f"Unsupported secondary_operator: {operator!r}")


def _rank_key(cand: CandidateEvaluation, objective: str) -> tuple[float, float, str, str]:
    """Lower tuple sorts first (higher priority for budget allocation)."""
    assert cand.primary_exact is not None
    if objective == "cost_per_outcome":
        # Lower cost per outcome is better; tie-break by more outcomes, then scope_id/ad_id
        return (cand.primary_exact, -(cand.qualifying_outcomes or 0), cand.scope_id, cand.ad_id)
    if objective == "net_value":
        # Higher net value per dollar spent is better; tie-break by higher total net value
        roi = cand.primary_exact / cand.spend_usd if cand.spend_usd > 0 else float("-inf")
        return (-roi, -cand.primary_exact, cand.scope_id, cand.ad_id)
    if objective == "max_confirmed_outcomes":
        # Higher outcomes per dollar spent is better; tie-break by more outcomes
        rate = (cand.qualifying_outcomes or 0) / cand.spend_usd if cand.spend_usd > 0 else float("-inf")
        return (-rate, -(cand.qualifying_outcomes or 0), cand.scope_id, cand.ad_id)
    raise ValueError(f"Unsupported objective: {objective!r}")


def evaluate_and_allocate(
    bundle: CaseBundle,
    disqualified_pairs: set[tuple[str, str]] | None = None,
    per_ad_value_overrides: dict[str, float] | None = None,
) -> DeterministicPlan:
    req = bundle.request
    disqualified = disqualified_pairs or set()
    parsed_values = _parse_per_ad_contributions(req.question)
    if per_ad_value_overrides:
        parsed_values.update(per_ad_value_overrides)

    # Group client deliveries by (scope_id, ad_id)
    grouped: dict[tuple[str, str], list[DeliveryRecord]] = defaultdict(list)
    for d in bundle.deliveries:
        grouped[(d.scope_id, d.ad_id)].append(d)

    candidates: list[CandidateEvaluation] = []
    evidence_refs: list[dict[str, str]] = [
        {
            "source_id": req.case_id,
            "detail": (
                f"Objective {req.objective}, budget ${req.budget_usd:g}, "
                f"secondary limit {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}%, "
                f"as_of {req.as_of}."
            ),
        }
    ]

    for (scope_id, ad_id), dels in sorted(grouped.items()):
        scope = bundle.scopes[scope_id]
        ad = bundle.ads.get(ad_id)
        eligible_scope = scope.eligible == 1
        spend_usd = sum(d.spend_usd for d in dels)
        delivery_ids = [d.delivery_id for d in dels]
        ev_ids: list[str] = [scope_id] + delivery_ids

        # --- Primary metric ---
        out_records = []
        missing_out = False
        pending_out = False
        for d in dels:
            rec = bundle.latest_outcomes.get((d.delivery_id, req.success_event))
            if rec is None:
                missing_out = True
            else:
                out_records.append(rec)
                ev_ids.append(rec.report_id)
                if rec.count is None or rec.settles_on is not None:
                    pending_out = True

        if missing_out:
            primary_status = "unavailable"
            qualifying_outcomes = None
        elif pending_out:
            primary_status = "pending"
            qualifying_outcomes = None
        else:
            primary_status = "confirmed"
            qualifying_outcomes = sum(r.count or 0 for r in out_records)

        primary_name = req.objective
        if req.objective == "cost_per_outcome":
            primary_unit = "USD"
            if primary_status == "confirmed":
                if qualifying_outcomes and qualifying_outcomes > 0:
                    primary_exact = spend_usd / qualifying_outcomes
                    primary_value = round(primary_exact, 2)
                else:
                    primary_status = "unavailable"
                    primary_exact = None
                    primary_value = None
            else:
                primary_exact = None
                primary_value = None
        elif req.objective == "max_confirmed_outcomes":
            primary_unit = "count"
            if primary_status == "confirmed" and qualifying_outcomes is not None:
                primary_exact = float(qualifying_outcomes)
                primary_value = float(qualifying_outcomes)
            else:
                primary_exact = None
                primary_value = None
        elif req.objective == "net_value":
            primary_unit = "USD"
            unit_val = parsed_values.get(ad_id, req.outcome_value_usd)
            inc_cost = req.incentive_cost_usd or 0.0
            if primary_status == "confirmed" and qualifying_outcomes is not None and unit_val is not None:
                primary_exact = qualifying_outcomes * (unit_val - inc_cost) - spend_usd
                primary_value = round(primary_exact, 2)
            else:
                if primary_status == "confirmed" and unit_val is None:
                    primary_status = "unavailable"
                primary_exact = None
                primary_value = None
        else:
            raise ValueError(f"Unknown objective: {req.objective}")

        # --- Secondary metric ---
        sec_records = []
        missing_sec = False
        pending_sec = False
        for d in dels:
            srec = bundle.latest_secondaries.get((d.delivery_id, req.secondary_metric))
            if srec is None:
                missing_sec = True
            else:
                sec_records.append(srec)
                ev_ids.append(srec.report_id)
                if srec.numerator is None or srec.denominator is None or srec.settles_on is not None:
                    pending_sec = True

        if missing_sec:
            sec_status = "unavailable"
            sec_num = None
            sec_den = None
            sec_exact = None
            sec_val = None
            meets_limit = None
        elif pending_sec:
            sec_status = "pending"
            sec_num = None
            sec_den = None
            sec_exact = None
            sec_val = None
            meets_limit = None
        else:
            sec_num = sum(r.numerator or 0 for r in sec_records)
            sec_den = sum(r.denominator or 0 for r in sec_records)
            if sec_den == 0:
                sec_status = "unavailable"
                sec_exact = None
                sec_val = None
                meets_limit = None
            else:
                sec_status = "confirmed"
                sec_exact = 100.0 * sec_num / sec_den
                sec_val = round(sec_exact, 2)
                meets_limit = _check_secondary_limit(sec_exact, req.secondary_operator, req.secondary_limit_pct)

        # --- Caps & eligibility ---
        ad_lim = bundle.active_ad_limits.get((scope_id, ad_id))
        ad_cap = ad_lim.max_spend_usd if ad_lim is not None else None
        rem_cap = ad_lim.remaining_capacity if ad_lim is not None else None
        if ad_lim is not None:
            ev_ids.append(ad_lim.limit_id)

        scope_cap = scope.max_spend_usd
        caps = [req.budget_usd]
        if scope_cap is not None:
            caps.append(scope_cap)
        if ad_cap is not None:
            caps.append(ad_cap)
        if rem_cap == 0:
            caps.append(0.0)
        effective_cap = max(0.0, min(caps))

        reasons: list[str] = []
        if not eligible_scope:
            reasons.append("scope_ineligible")
        if ad is None or ad.ad_source != "campaign" or ad.campaign_id != req.campaign_id:
            reasons.append("invalid_or_peer_ad")
        if (scope_id, ad_id) in disqualified:
            reasons.append("disqualified_override")
        if primary_status != "confirmed" or primary_exact is None:
            reasons.append(f"primary_{primary_status}")
        if sec_status != "confirmed" or meets_limit is not True:
            reasons.append(f"secondary_{sec_status}_meets_{meets_limit}")
        if req.objective == "net_value" and primary_exact is not None and primary_exact <= 0:
            reasons.append("non_positive_net_value")
        if effective_cap <= 0:
            reasons.append("zero_cap")

        fundable = len(reasons) == 0

        candidates.append(
            CandidateEvaluation(
                ad_id=ad_id,
                scope_id=scope_id,
                eligible_scope=eligible_scope,
                delivery_ids=delivery_ids,
                spend_usd=spend_usd,
                qualifying_outcomes=qualifying_outcomes,
                primary_name=primary_name,
                primary_unit=primary_unit,
                primary_value=primary_value,
                primary_exact=primary_exact,
                primary_status=primary_status,
                secondary_name=req.secondary_metric,
                secondary_value=sec_val,
                secondary_exact=sec_exact,
                secondary_numerator=sec_num,
                secondary_denominator=sec_den,
                secondary_status=sec_status,
                secondary_operator=req.secondary_operator,
                secondary_limit=req.secondary_limit_pct,
                meets_limit=meets_limit,
                scope_max_spend_usd=scope_cap,
                ad_max_spend_usd=ad_cap,
                remaining_capacity=rem_cap,
                effective_cap_usd=effective_cap,
                fundable=fundable,
                disqualification_reasons=reasons,
                evidence_ids=ev_ids,
            )
        )

    # --- Budget allocation: pick best fundable ad per eligible scope, then greedily fill across scopes ---
    fundable_by_scope: dict[str, list[CandidateEvaluation]] = defaultdict(list)
    for c in candidates:
        if c.fundable:
            fundable_by_scope[c.scope_id].append(c)

    ranked_pool: list[CandidateEvaluation] = []
    for sid, clist in fundable_by_scope.items():
        clist.sort(key=lambda c: _rank_key(c, req.objective))
        ranked_pool.extend(clist)
    ranked_pool.sort(key=lambda c: _rank_key(c, req.objective))

    remaining_budget = req.budget_usd
    scope_remaining: dict[str, float] = {
        sid: (sc.max_spend_usd if sc.max_spend_usd is not None else req.budget_usd)
        for sid, sc in bundle.scopes.items()
    }
    allocations: list[dict[str, Any]] = []

    for c in ranked_pool:
        if remaining_budget <= EPS:
            break
        sc_rem = scope_remaining.get(c.scope_id, 0.0)
        if sc_rem <= EPS:
            continue
        alloc_amt = min(remaining_budget, sc_rem, c.effective_cap_usd)
        if alloc_amt <= EPS:
            continue
        alloc_amt = round(alloc_amt, 2)
        if abs(alloc_amt - round(alloc_amt)) < 1e-6:
            alloc_amt = int(round(alloc_amt))
        allocations.append(
            {
                "ad_variant_id": c.ad_id,
                "scope": {"scope_id": c.scope_id},
                "allocation_usd": alloc_amt,
            }
        )
        remaining_budget = round(remaining_budget - float(alloc_amt), 2)
        scope_remaining[c.scope_id] = round(sc_rem - float(alloc_amt), 2)

    unallocated = round(max(0.0, remaining_budget), 2)
    if abs(unallocated - round(unallocated)) < 1e-6:
        unallocated = int(round(unallocated))

    # Include decision metrics for all eligible-scope deliveries (plus any ineligible ones? Let's check!)
    decision_metrics = [c.to_decision_metric_dict() for c in candidates if c.eligible_scope]

    return DeterministicPlan(
        case_id=req.case_id,
        candidates=candidates,
        allocations=allocations,
        unallocated_budget_usd=float(unallocated),
        decision_metrics=decision_metrics,
        evidence_refs=evidence_refs,
    )


def run_baseline(requests_path: Path, output_path: Path, dataset_dir: Path = Path("dataset")) -> None:
    store = DatasetStore(dataset_dir)
    reqs = load_requests(requests_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "case_id",
        "allocations_json",
        "unallocated_budget_usd",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
        "rationale",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for req in reqs:
            bundle = store.load_case_bundle(req)
            plan = evaluate_and_allocate(bundle)
            unalloc_str = (
                str(int(round(plan.unallocated_budget_usd)))
                if abs(plan.unallocated_budget_usd - round(plan.unallocated_budget_usd)) < 1e-6
                else f"{plan.unallocated_budget_usd:.2f}"
            )
            writer.writerow(
                {
                    "case_id": req.case_id,
                    "allocations_json": json.dumps(plan.allocations, separators=(",", ":")),
                    "unallocated_budget_usd": unalloc_str,
                    "decision_metrics_json": json.dumps(plan.decision_metrics, separators=(",", ":")),
                    "creative_recommendations_json": "[]",
                    "comparisons_json": "[]",
                    "evidence_refs_json": json.dumps(plan.evidence_refs, separators=(",", ":")),
                    "rationale": "Deterministic baseline allocation.",
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic baseline allocator.")
    parser.add_argument("--requests", type=Path, default=Path("dataset/sample_marketing_requests.csv"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/sample_baseline_output.csv"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    args = parser.parse_args()
    run_baseline(args.requests, args.output, args.dataset_dir)
    print(f"Wrote baseline predictions to {args.output}")


if __name__ == "__main__":
    main()
