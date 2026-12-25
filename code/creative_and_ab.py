"""Pydantic-validated LLM reasoning for creative recommendations, A/B comparisons, and rationale."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from data_loader import Dataset
from media_ai import REASONING_MODEL, _LOCK, call_with_retry, init_gemini


class CreativeRec(BaseModel):
    ad_variant_id: str | None = None
    element: str = "creative"
    reference: str | None = None
    proposed_change: str = ""
    reason: str = ""
    source_id: str | None = None


class ComparisonItem(BaseModel):
    status: str = "proposed"
    comparison_id: str | None = None
    arms: list[str] = []
    varied: list[str] = []
    held_fixed: list[str] = []
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class EvidenceRef(BaseModel):
    source_id: str
    detail: str


class CaseReasoningOutput(BaseModel):
    creative_recommendations: list[CreativeRec]
    comparisons: list[ComparisonItem]
    extra_evidence_refs: list[EvidenceRef]
    rationale: str


REASONING_PROMPT = """You are a senior performance-marketing analyst. Using ONLY the supplied verified JSON context:
1. creative_recommendations:
   - ONLY output items if `question` explicitly asks for creative edits, creative advice, video timestamps/openings, image details, copy changes, or a new creative brief. If `question` only asks about budget split, spend limits, or A/B test numbers, return [].
   - Always set `ad_variant_id` to the exact `ad_id` from `ads` (e.g., "ad_13"). Use null ONLY if proposing a brand-new creative from scratch.
   - Cite exact timestamps (e.g., "00:03–00:04"), image details, or copy lines in `reference`, and set `source_id` to the supporting `ad_id` or `segment_report_id`.
2. comparisons:
   - For EVERY completed test in `ab_tests_in_case`, output `status="analyzed"` with its exact `comparison_id`, `arms`, `varied`, `held_fixed`, and a factual `finding` citing primary & secondary results.
   - If `question` asks to propose a follow-up test / what to test next, ALSO output `status="proposed"` with `comparison_id=null`, short arm names, `varied`, `held_fixed`, and a clear `decision_rule` (plus `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, `fits_deadline` if test prices/dates are given).
   - Return [] ONLY if there are no `ab_tests_in_case` and no test is requested.
3. extra_evidence_refs: Any additional source IDs used (`ab-test_*`, `video-segment_*`, `ad_*`) with a 1-line `detail` (use exact keys `source_id` and `detail`).
4. rationale: 2-4 concise sentences explaining how the allocations, unallocated budget, creative rec, and test fit the client's goal, budget, and secondary limit. Never invent numbers or contradict `verified_allocations` / `verified_metrics`.

Return strict JSON matching CaseReasoningOutput:
{"creative_recommendations": [...], "comparisons": [...], "extra_evidence_refs": [...], "rationale": "..."}
"""


def _build_case_context(req: dict[str, str], ds: Dataset, num_res: dict[str, Any], media_cache: dict[str, dict]) -> dict[str, Any]:
    cid = req["case_id"]
    scopes = [s for s in ds.scopes_by_case.get(cid, []) if s.get("eligible")]
    scope_ids = {s["scope_id"] for s in scopes}

    delivs = []
    ad_ids = set()
    ab_ids = set()
    video_segs = []
    for sid in scope_ids:
        for d in ds.deliveries_by_scope.get(sid, []):
            if d["delivery_date"] <= req["as_of"]:
                delivs.append(d)
                ad_ids.add(d["ad_id"])
                for ab in ds.ab_tests_by_delivery.get(d["delivery_id"], []):
                    ab_ids.add(ab["comparison_id"])
                for vs in ds.video_segs_by_delivery.get(d["delivery_id"], []):
                    video_segs.append(vs)

    # Also include peer ads in same campaign for inspiration if any
    for ad in ds.ads_by_campaign.get(req["campaign_id"], []):
        ad_ids.add(ad["ad_id"])

    ads_info = []
    for aid in sorted(ad_ids):
        ad = ds.ads_by_id.get(aid)
        if not ad:
            continue
        ads_info.append({
            "ad_id": aid,
            "ad_source": ad.get("ad_source"),
            "brand": ad.get("brand"),
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
            "media_path": ad.get("media_path"),
            "media_summary": media_cache.get(ad.get("media_path") or "", {}),
        })

    ab_info = {ab_id: ds.ab_tests_by_id[ab_id] for ab_id in sorted(ab_ids)}

    return {
        "case_id": cid,
        "question": req["question"],
        "as_of": req["as_of"],
        "decision_deadline": req.get("decision_deadline"),
        "budget_usd": float(req["budget_usd"]),
        "unallocated_budget_usd": num_res["unallocated_budget_usd"],
        "objective": req["objective"],
        "secondary_metric": f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%",
        "verified_allocations": num_res["allocations"],
        "verified_metrics": num_res["decision_metrics"],
        "ads": ads_info,
        "video_segments": video_segs[:20],
        "ab_tests_in_case": ab_info,
    }


class CaseReasoningItem(CaseReasoningOutput):
    case_id: str


class CaseReasoningBatch(BaseModel):
    results: list[CaseReasoningItem]


BATCH_PROMPT = REASONING_PROMPT + """

You will receive a JSON array of CaseContext objects.
Return strict JSON: {"results": [{"case_id": "...", "creative_recommendations": [...], "comparisons": [...], "extra_evidence_refs": [...], "rationale": "..."}]}.
Return exactly one result per supplied case_id.
"""


def generate_case_reasoning(
    reqs: list[dict[str, str]],
    ds: Dataset,
    num_results: dict[str, dict[str, Any]],
    media_cache: dict[str, dict],
    cache_dir: Path,
    offline: bool = False,
) -> dict[str, dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "reasoning.json"
    cached: dict[str, dict] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    missing = [r for r in reqs if r["case_id"] not in cached]
    if not missing or offline:
        return cached

    model = init_gemini(cache_dir.parents[1] / ".env", model_name=REASONING_MODEL)

    for start in range(0, len(missing), 10):
        batch = missing[start:start + 10]
        ctxs = [_build_case_context(req, ds, num_results[req["case_id"]], media_cache) for req in batch]
        prompt = f"{BATCH_PROMPT}\n\nCaseContexts:\n{json.dumps(ctxs, ensure_ascii=False)}"
        raw = call_with_retry(model, prompt, cache_dir, f"reason_batch_{start}", pace_sec=4.5)
        items = raw.get("results", []) if isinstance(raw, dict) else []
        for item in items:
            if not isinstance(item, dict) or not item.get("case_id"):
                continue
            fixed_refs = []
            for ref in item.get("extra_evidence_refs", []) or []:
                if isinstance(ref, dict) and "source_id" in ref:
                    fixed_refs.append({"source_id": str(ref["source_id"]), "detail": str(ref.get("detail", ""))})
                elif isinstance(ref, dict) and len(ref) == 1:
                    k, v = next(iter(ref.items()))
                    fixed_refs.append({"source_id": str(k), "detail": str(v)})
            fixed_recs = []
            for rec in item.get("creative_recommendations", []) or []:
                if not isinstance(rec, dict):
                    continue
                if "proposed_change" not in rec:
                    rec["proposed_change"] = str(rec.get("action") or rec.get("change") or "keep")
                if "reason" not in rec:
                    rec["reason"] = str(rec.get("rationale") or "")
                fixed_recs.append(rec)
            for comp in item.get("comparisons", []) or []:
                if isinstance(comp, dict):
                    for key in ("arms", "varied", "held_fixed"):
                        val = comp.get(key)
                        if isinstance(val, str):
                            comp[key] = [val] if val.strip() else []
                        elif isinstance(val, list):
                            comp[key] = [
                                str(x.get("arm_id") or x.get("name") or x) if isinstance(x, dict) else str(x)
                                for x in val
                            ]
                        elif val is None:
                            comp[key] = []
            item["creative_recommendations"] = fixed_recs
            item["extra_evidence_refs"] = fixed_refs
            validated = CaseReasoningItem.model_validate(item)
            cached[validated.case_id] = validated.model_dump(exclude={"case_id"})
        cache_path.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")
    return cached
