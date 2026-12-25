"""Deterministic metrics calculation, cutoff filtering, and budget allocation."""

from __future__ import annotations

from collections import defaultdict
import re
from typing import Any

from data_loader import Dataset


AD_VAL_RE = re.compile(r"\$(\d+(?:\.\d+)?)\s+(?:per\s+[\w\s-]{1,30}?\s+)?for\s+(ad_\d+)", re.I)
CONTRIB_RE = re.compile(r"contribution\s+is\s+\$(\d+(?:\.\d+)?)", re.I)


def _extract_per_ad_values(text: str) -> dict[str, float]:
    return {ad_id: float(val) for val, ad_id in AD_VAL_RE.findall(text or "")}


def _extract_limit_contribution(
    limits: list[dict],
    as_of: str,
    add_ref: Any,
) -> float | None:
    for lim in limits:
        if (lim.get("reported_on") or "") <= as_of and (lim.get("effective_on") or "") <= as_of:
            reason = lim.get("reason") or ""
            if "not approved" in reason.lower():
                continue
            m = CONTRIB_RE.search(reason)
            if m:
                add_ref(lim["limit_id"], reason.strip())
                return float(m.group(1))
    return None


def _fmt_num(val: float) -> float | int:
    if abs(val - round(val)) < 1e-6:
        return int(round(val))
    return round(val, 2)


def _check_limit(val: float, op: str, limit: float) -> bool:
    if op == "<=":
        return val <= limit + 1e-9
    if op == "<":
        return val < limit - 1e-9
    if op == ">=":
        return val >= limit - 1e-9
    if op == ">":
        return val > limit + 1e-9
    return val <= limit + 1e-9


def _is_confirmed(reported_on: str | None, settles_on: str | None, as_of: str) -> str:
    rep = (reported_on or "").strip()
    stl = (settles_on or "").strip()
    if rep and rep > as_of:
        return "unavailable"
    if stl and stl > as_of:
        return "pending"
    if not rep and not stl:
        return "unavailable"
    return "confirmed"


def compute_case_numbers(req: dict[str, str], ds: Dataset) -> dict[str, Any]:
    cid = req["case_id"]
    as_of = req["as_of"].strip()
    deadline = (req.get("decision_deadline") or "").strip() or as_of
    budget = float(req["budget_usd"])
    objective = req["objective"].strip()
    success_event = req["success_event"].strip()
    sec_metric = req["secondary_metric"].strip()
    sec_op = req["secondary_operator"].strip()
    sec_limit = float(req["secondary_limit_pct"])
    out_val = float(req["outcome_value_usd"]) if req.get("outcome_value_usd", "").strip() else 0.0
    inc_cost = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd", "").strip() else 0.0
    question_text = req.get("question", "")
    per_ad_val = _extract_per_ad_values(question_text)
    require_pos_net = "leave the budget unallocated if neither offers positive net value" in question_text.lower()

    scopes = ds.scopes_by_case.get(cid, [])
    decision_metrics: list[dict] = []
    evidence_refs: list[dict] = [{"source_id": cid, "detail": f"Budget ${ _fmt_num(budget) } and {sec_metric} {sec_op} { _fmt_num(sec_limit) }%"}]
    seen_refs = {cid}

    def add_ref(sid: str, detail: str) -> None:
        if sid and sid not in seen_refs:
            seen_refs.add(sid)
            evidence_refs.append({"source_id": sid, "detail": detail})

    eligible_candidates = []

    for sc in scopes:
        sid = sc["scope_id"]
        is_eligible = bool(sc.get("eligible"))
        if not is_eligible:
            continue
        scope_cap = float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else budget
        if sc.get("max_spend_usd") is not None:
            add_ref(sid, f"Scope allocation limit is ${ _fmt_num(scope_cap) }")

        # Group client deliveries by ad_id within this scope
        by_ad: dict[str, list[dict]] = defaultdict(list)
        for d in ds.deliveries_by_scope.get(sid, []):
            if d["delivery_date"] > as_of:
                continue
            ad = ds.ads_by_id.get(d["ad_id"], {})
            if ad.get("ad_source") == "peer":
                continue
            by_ad[d["ad_id"]].append(d)

        for ad_id, delivs in by_ad.items():
            total_spend = sum(float(d.get("spend_usd") or 0) for d in delivs)
            for d in delivs:
                add_ref(d["delivery_id"], f"{ad_id} in {sid} on {d['delivery_date']}: ${ _fmt_num(float(d.get('spend_usd') or 0)) } spent")

            # Aggregate outcomes
            confirmed_outcomes = 0.0
            pending_outcomes = False
            for d in delivs:
                for o in ds.outcomes_by_delivery.get(d["delivery_id"], []):
                    if o.get("event") != success_event:
                        continue
                    st = _is_confirmed(o.get("reported_on"), o.get("settles_on"), as_of)
                    add_ref(o["report_id"], f"{ad_id} ({sid}) {o.get('event')}: {o.get('count')} ({st})")
                    if st == "confirmed" and o.get("count") is not None:
                        confirmed_outcomes += float(o["count"])
                    elif st == "pending" or (st == "confirmed" and o.get("count") is None):
                        pending_outcomes = True

            if pending_outcomes and confirmed_outcomes == 0:
                prim_status, prim_val = "pending", None
            elif objective == "cost_per_outcome":
                if confirmed_outcomes > 0:
                    prim_status, prim_val = "confirmed", _fmt_num(total_spend / confirmed_outcomes)
                else:
                    prim_status, prim_val = "unavailable", None
            elif objective == "net_value":
                ad_unit_val = per_ad_val.get(ad_id, out_val)
                if ad_unit_val == 0.0:
                    lim_contrib = _extract_limit_contribution(
                        ds.limits_by_scope_ad.get((sid, ad_id), []), as_of, add_ref
                    )
                    if lim_contrib is not None:
                        ad_unit_val = lim_contrib
                prim_status = "confirmed"
                prim_val = _fmt_num(confirmed_outcomes * (ad_unit_val - inc_cost) - total_spend)
            else:  # max_confirmed_outcomes
                prim_status, prim_val = "confirmed", _fmt_num(confirmed_outcomes)

            # Aggregate secondary metric
            sec_num, sec_den = 0.0, 0.0
            sec_pending = False
            for d in delivs:
                for sr in ds.secondary_by_delivery.get(d["delivery_id"], []):
                    if sr.get("metric") != sec_metric:
                        continue
                    st = _is_confirmed(sr.get("reported_on"), sr.get("settles_on"), as_of)
                    add_ref(sr["report_id"], f"{ad_id} ({sid}) {sec_metric}: {sr.get('numerator')}/{sr.get('denominator')} ({st})")
                    if st == "confirmed" and sr.get("numerator") is not None and sr.get("denominator") is not None:
                        sec_num += float(sr["numerator"])
                        sec_den += float(sr["denominator"])
                    elif st == "pending" or (st == "confirmed" and sr.get("numerator") is None):
                        sec_pending = True

            if sec_pending and sec_den == 0:
                sec_status, sec_val, meets = "pending", None, None
            elif sec_den > 0:
                sec_val = _fmt_num(100.0 * sec_num / sec_den)
                sec_status = "confirmed"
                meets = _check_limit(float(sec_val), sec_op, sec_limit)
            else:
                sec_status, sec_val, meets = "unavailable", None, None

            decision_metrics.append({
                "ad_variant_id": ad_id,
                "scope": {"scope_id": sid},
                "primary": {
                    "name": objective,
                    "value": prim_val,
                    "unit": "USD" if objective in ("cost_per_outcome", "net_value") else "count",
                    "status": prim_status,
                },
                "secondary": {
                    "name": sec_metric,
                    "value": sec_val,
                    "unit": "percent",
                    "status": sec_status,
                    "operator": sec_op,
                    "limit": _fmt_num(sec_limit),
                    "meets_limit": meets,
                },
            })

            if is_eligible and prim_status == "confirmed" and prim_val is not None and meets is True:
                if objective == "net_value" and require_pos_net and float(prim_val) <= 0:
                    continue
                # Check ad_limits
                ad_cap = budget
                for lim in ds.limits_by_scope_ad.get((sid, ad_id), []):
                    if (lim.get("reported_on") or "") <= as_of and (lim.get("effective_on") or "") <= as_of:
                        if lim.get("max_spend_usd") is not None:
                            cap = float(lim["max_spend_usd"])
                            ad_cap = min(ad_cap, cap)
                            add_ref(lim["limit_id"], f"{ad_id} in {sid} capped at ${ _fmt_num(cap) }")
                rank_score = (
                    float(prim_val) / total_spend
                    if (objective == "net_value" and total_spend > 0)
                    else float(prim_val)
                )
                eligible_candidates.append({
                    "ad_id": ad_id,
                    "scope_id": sid,
                    "prim_val": float(prim_val),
                    "rank_score": rank_score,
                    "scope_cap": scope_cap,
                    "ad_cap": ad_cap,
                })

    # Rank best candidates by objective
    if objective == "cost_per_outcome":
        eligible_candidates.sort(key=lambda x: (x["rank_score"], x["ad_id"], x["scope_id"]))
    else:
        eligible_candidates.sort(key=lambda x: (-x["rank_score"], x["ad_id"], x["scope_id"]))

    remaining_budget = budget
    scope_used: dict[str, float] = defaultdict(float)
    allocations: list[dict] = []

    for c in eligible_candidates:
        if remaining_budget <= 1e-6:
            break
        sid = c["scope_id"]
        avail_scope = max(0.0, c["scope_cap"] - scope_used[sid])
        alloc = min(remaining_budget, avail_scope, c["ad_cap"])
        if alloc > 1e-6:
            alloc_val = _fmt_num(alloc)
            allocations.append({
                "ad_variant_id": c["ad_id"],
                "scope": {"scope_id": sid},
                "allocation_usd": alloc_val,
            })
            remaining_budget -= float(alloc_val)
            scope_used[sid] += float(alloc_val)

    unallocated = _fmt_num(max(0.0, remaining_budget))
    return {
        "allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "decision_metrics": decision_metrics,
        "evidence_refs": evidence_refs,
    }
