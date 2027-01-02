"""Stateful per-case tool suite and deterministic verification gate for the Gemini agent."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from data_loader import CaseBundle
from media_ai import DEFAULT_MEDIA_CACHE, DEFAULT_MODEL, get_cached_transcript, transcribe_media
from metrics_and_budget import DeterministicPlan, evaluate_and_allocate


class CreativeRecommendation(BaseModel):
    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None

    def to_output_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "element": self.element,
            "proposed_change": self.proposed_change,
        }
        if self.reference is not None:
            d["reference"] = self.reference
        if self.reason is not None:
            d["reason"] = self.reason
        if self.source_id is not None:
            d["source_id"] = self.source_id
        return d


class ComparisonEntry(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    def to_output_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "status": self.status,
            "comparison_id": self.comparison_id,
            "arms": self.arms,
            "varied": self.varied,
            "held_fixed": self.held_fixed,
        }
        for opt in (
            "finding",
            "decision_rule",
            "estimated_cost_usd",
            "available_for_test_usd",
            "fits_budget",
            "fits_deadline",
        ):
            val = getattr(self, opt)
            if val is not None:
                d[opt] = val
        return d


class EvidenceRef(BaseModel):
    source_id: str
    detail: str


class SubmittedPlan(BaseModel):
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    comparisons: list[ComparisonEntry] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    rationale: str


def _wrap_untrusted(tag: str, text: str) -> str:
    return f'<untrusted_data type="{tag}">\n{text}\n</untrusted_data>'


def _ms_to_mmss(ms: int) -> str:
    sec = ms // 1000
    return f"{sec // 60:02d}:{sec % 60:02d}"


class CaseToolRuntime:
    """Holds per-case state, deterministic plan, known source IDs, and tool dispatch."""

    def __init__(
        self,
        bundle: CaseBundle,
        *,
        dataset_dir: Path = Path("dataset"),
        media_cache_path: Path = DEFAULT_MEDIA_CACHE,
        media_model: str = DEFAULT_MODEL,
        allow_live_media: bool = True,
    ) -> None:
        self.bundle = bundle
        self.dataset_dir = dataset_dir
        self.media_cache_path = media_cache_path
        self.media_model = media_model
        self.allow_live_media = allow_live_media

        self.disqualified_pairs: set[tuple[str, str]] = set()
        self.per_ad_values: dict[str, float] = {}
        self.current_plan: DeterministicPlan = evaluate_and_allocate(bundle)
        self.submitted_plan: SubmittedPlan | None = None
        self.repair_attempts: int = 0
        self.known_source_ids: set[str] = self._collect_known_source_ids()

    def _collect_known_source_ids(self) -> set[str]:
        b = self.bundle
        ids: set[str] = {b.request.case_id, b.request.campaign_id}
        ids.update(b.scopes.keys())
        ids.update(b.peer_scopes.keys())
        ids.update(b.ads.keys())
        for d in b.deliveries + b.peer_deliveries:
            ids.add(d.delivery_id)
        for outs in b.all_outcomes_by_delivery.values():
            for o in outs:
                ids.add(o.report_id)
        for secs in b.all_secondaries_by_delivery.values():
            for s in secs:
                ids.add(s.report_id)
        for lim in b.active_ad_limits.values():
            ids.add(lim.limit_id)
        for lims in b.upcoming_ad_limits.values():
            for lim in lims:
                ids.add(lim.limit_id)
        for cid, rows in b.ab_tests.items():
            ids.add(cid)
            for r in rows:
                ids.add(r.arm_id)
        for segs in b.video_segments_by_delivery.values():
            for seg in segs:
                ids.add(seg.segment_report_id)
        return ids

    # --- Tool implementations ---

    def get_campaign_brief(self) -> dict[str, Any]:
        return {
            "campaign_id": self.bundle.request.campaign_id,
            "brief_path": self.bundle.brief_path,
            "brief": _wrap_untrusted("campaign_brief", self.bundle.brief_text),
        }

    def get_case_snapshot(self) -> dict[str, Any]:
        b = self.bundle
        p = self.current_plan

        scopes_out = []
        for sc in sorted(b.scopes.values(), key=lambda s: s.scope_id):
            scopes_out.append(
                {
                    "scope_id": sc.scope_id,
                    "country": sc.country,
                    "region": sc.region,
                    "audience": sc.audience,
                    "platform": sc.platform,
                    "channel": sc.channel,
                    "device": sc.device,
                    "os": sc.os,
                    "language": sc.language,
                    "age_band": sc.age_band,
                    "eligible": bool(sc.eligible),
                    "max_spend_usd": sc.max_spend_usd,
                }
            )

        candidates_out = []
        for c in p.candidates:
            ad = b.ads.get(c.ad_id)
            out_details = []
            sec_details = []
            for did in c.delivery_ids:
                o = b.latest_outcomes.get((did, b.request.success_event))
                if o:
                    out_details.append(
                        {
                            "delivery_id": did,
                            "report_id": o.report_id,
                            "count": o.count,
                            "reported_on": o.reported_on,
                            "settles_on": o.settles_on,
                            "measurement_definition": o.measurement_definition,
                        }
                    )
                s = b.latest_secondaries.get((did, b.request.secondary_metric))
                if s:
                    sec_details.append(
                        {
                            "delivery_id": did,
                            "report_id": s.report_id,
                            "numerator": s.numerator,
                            "denominator": s.denominator,
                            "window_days": s.window_days,
                            "reported_on": s.reported_on,
                            "settles_on": s.settles_on,
                        }
                    )

            lim = b.active_ad_limits.get((c.scope_id, c.ad_id))
            upcoming = b.upcoming_ad_limits.get((c.scope_id, c.ad_id), [])
            candidates_out.append(
                {
                    "ad_id": c.ad_id,
                    "scope_id": c.scope_id,
                    "eligible_scope": c.eligible_scope,
                    "media_path": ad.media_path if ad else "",
                    "delivery_ids": c.delivery_ids,
                    "spend_usd": c.spend_usd,
                    "qualifying_outcomes": c.qualifying_outcomes,
                    "primary": {
                        "name": c.primary_name,
                        "value": c.primary_value,
                        "unit": c.primary_unit,
                        "status": c.primary_status,
                    },
                    "secondary": {
                        "name": c.secondary_name,
                        "value": c.secondary_value,
                        "numerator": c.secondary_numerator,
                        "denominator": c.secondary_denominator,
                        "status": c.secondary_status,
                        "operator": c.secondary_operator,
                        "limit": c.secondary_limit,
                        "meets_limit": c.meets_limit,
                    },
                    "effective_cap_usd": c.effective_cap_usd,
                    "active_ad_limit": (
                        {
                            "limit_id": lim.limit_id,
                            "max_spend_usd": lim.max_spend_usd,
                            "remaining_capacity": lim.remaining_capacity,
                            "effective_on": lim.effective_on,
                            "reason": lim.reason,
                        }
                        if lim
                        else None
                    ),
                    "upcoming_ad_limits": [
                        {
                            "limit_id": u.limit_id,
                            "max_spend_usd": u.max_spend_usd,
                            "effective_on": u.effective_on,
                            "reason": u.reason,
                        }
                        for u in upcoming
                    ],
                    "fundable": c.fundable,
                    "disqualification_reasons": c.disqualification_reasons,
                    "outcome_reports": out_details,
                    "secondary_reports": sec_details,
                }
            )

        return {
            "case_id": b.request.case_id,
            "as_of": b.request.as_of,
            "decision_deadline": b.request.decision_deadline,
            "budget_usd": b.request.budget_usd,
            "scopes": scopes_out,
            "candidates": candidates_out,
            "deterministic_allocations": p.allocations,
            "deterministic_unallocated_budget_usd": p.unallocated_budget_usd,
        }

    def get_ab_tests(self) -> dict[str, Any]:
        b = self.bundle
        del_map = {d.delivery_id: d for d in b.deliveries}
        out = []
        for comp_id, rows in b.ab_tests.items():
            arms: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                d = del_map.get(r.delivery_id)
                o = b.latest_outcomes.get((r.delivery_id, b.request.success_event))
                s = b.latest_secondaries.get((r.delivery_id, b.request.secondary_metric))
                arms.setdefault(r.arm_id, []).append(
                    {
                        "delivery_id": r.delivery_id,
                        "ad_id": d.ad_id if d else None,
                        "scope_id": d.scope_id if d else None,
                        "spend_usd": d.spend_usd if d else None,
                        "outcome_report_id": o.report_id if o else None,
                        "outcome_count": o.count if o else None,
                        "outcome_settles_on": o.settles_on if o else None,
                        "secondary_report_id": s.report_id if s else None,
                        "secondary_numerator": s.numerator if s else None,
                        "secondary_denominator": s.denominator if s else None,
                        "secondary_settles_on": s.settles_on if s else None,
                        "assignment_method": _wrap_untrusted("ab_assignment", r.assignment_method),
                        "changed_element": _wrap_untrusted("ab_changed", r.changed_element),
                        "held_fixed": _wrap_untrusted("ab_fixed", r.held_fixed),
                    }
                )
            out.append({"comparison_id": comp_id, "reported_on": rows[0].reported_on, "arms": arms})
        return {"ab_tests": out}

    def inspect_creative(self, ad_ids: list[str] | None = None) -> dict[str, Any]:
        b = self.bundle
        target_ids = ad_ids if ad_ids else sorted({d.ad_id for d in b.deliveries})
        dels_by_ad: dict[str, list[str]] = {}
        for d in b.deliveries:
            dels_by_ad.setdefault(d.ad_id, []).append(d.delivery_id)

        results = []
        for aid in target_ids:
            ad = b.ads.get(aid)
            if ad is None:
                results.append({"ad_id": aid, "error": "Unknown ad_id for this campaign"})
                continue

            media_info: dict[str, Any] | None = None
            if ad.media_path:
                tr = get_cached_transcript(ad.media_path, self.media_cache_path)
                if tr is None and self.allow_live_media:
                    try:
                        tr = transcribe_media(
                            ad.media_path,
                            self.dataset_dir,
                            model=self.media_model,
                            cache_path=self.media_cache_path,
                        )
                    except Exception as exc:
                        media_info = {"media_path": ad.media_path, "error": str(exc)}
                if tr is not None:
                    media_info = tr.model_dump()

            # Video segment metrics for any deliveries of this ad
            seg_rows = []
            for did in dels_by_ad.get(aid, []):
                for seg in b.video_segments_by_delivery.get(did, []):
                    seg_rows.append(
                        {
                            "segment_report_id": seg.segment_report_id,
                            "delivery_id": did,
                            "window": f"{_ms_to_mmss(seg.segment_start_ms)}–{_ms_to_mmss(seg.segment_end_ms)}",
                            "playbacks_at_start": seg.playbacks_at_start,
                            "playbacks_at_end": seg.playbacks_at_end,
                            "cta_clicks": seg.cta_clicks,
                        }
                    )

            results.append(
                {
                    "ad_id": ad.ad_id,
                    "ad_source": ad.ad_source,
                    "brand": ad.brand,
                    "cta": ad.cta,
                    "ad_copy": _wrap_untrusted("ad_copy", ad.ad_copy or ""),
                    "media_path": ad.media_path,
                    "media_transcript": (
                        _wrap_untrusted("media_transcript", json.dumps(media_info, ensure_ascii=False))
                        if media_info
                        else None
                    ),
                    "video_segments": seg_rows,
                }
            )
        return {"creatives": results}

    def get_peer_benchmarks(self) -> dict[str, Any]:
        b = self.bundle
        peers = []
        for aid, ad in sorted(b.ads.items()):
            if ad.ad_source != "peer":
                continue
            dels = [d for d in b.peer_deliveries if d.ad_id == aid]
            peers.append(
                {
                    "ad_id": aid,
                    "brand": ad.brand,
                    "cta": ad.cta,
                    "ad_copy": _wrap_untrusted("peer_copy", ad.ad_copy or ""),
                    "media_path": ad.media_path,
                    "deliveries": [
                        {
                            "delivery_id": d.delivery_id,
                            "scope_id": d.scope_id,
                            "scope": (
                                {
                                    "country": b.peer_scopes[d.scope_id].country,
                                    "region": b.peer_scopes[d.scope_id].region,
                                    "audience": b.peer_scopes[d.scope_id].audience,
                                    "platform": b.peer_scopes[d.scope_id].platform,
                                }
                                if d.scope_id in b.peer_scopes
                                else None
                            ),
                            "spend_usd": d.spend_usd,
                            "impressions": d.impressions,
                            "clicks": d.clicks,
                        }
                        for d in dels
                    ],
                }
            )
        return {"peer_ads": peers}

    def recompute_allocation(
        self,
        per_ad_values_json: str = "{}",
        disqualified_pairs_json: str = "[]",
    ) -> dict[str, Any]:
        """Re-run deterministic metrics & allocation with agent-extracted overrides."""
        try:
            raw_vals = json.loads(per_ad_values_json) if per_ad_values_json else {}
            if not isinstance(raw_vals, dict):
                return {"error": "per_ad_values_json must be a JSON object mapping ad_id -> float"}
            for k, v in raw_vals.items():
                self.per_ad_values[str(k)] = float(v)
        except Exception as exc:
            return {"error": f"Invalid per_ad_values_json: {exc}"}

        try:
            raw_disq = json.loads(disqualified_pairs_json) if disqualified_pairs_json else []
            if not isinstance(raw_disq, list):
                return {"error": "disqualified_pairs_json must be a JSON list of [scope_id, ad_id] pairs"}
            for item in raw_disq:
                if isinstance(item, list) and len(item) == 2:
                    self.disqualified_pairs.add((str(item[0]), str(item[1])))
                elif isinstance(item, dict) and "scope_id" in item and "ad_id" in item:
                    self.disqualified_pairs.add((str(item["scope_id"]), str(item["ad_id"])))
        except Exception as exc:
            return {"error": f"Invalid disqualified_pairs_json: {exc}"}

        self.current_plan = evaluate_and_allocate(
            self.bundle,
            disqualified_pairs=self.disqualified_pairs,
            per_ad_value_overrides=self.per_ad_values,
        )
        return {
            "status": "recomputed",
            "per_ad_values": self.per_ad_values,
            "disqualified_pairs": [list(p) for p in sorted(self.disqualified_pairs)],
            "allocations": self.current_plan.allocations,
            "unallocated_budget_usd": self.current_plan.unallocated_budget_usd,
            "decision_metrics": self.current_plan.decision_metrics,
        }

    def submit_campaign_plan(
        self,
        creative_recommendations: Any,
        comparisons: Any,
        evidence_refs: Any,
        rationale: str,
    ) -> dict[str, Any]:
        """Deterministic verification gate for the final submitted plan."""
        errors: list[str] = []

        def _parse_list(raw: Any, name: str) -> list[Any]:
            if raw is None:
                return []
            if isinstance(raw, list):
                return raw
            if isinstance(raw, str):
                try:
                    val = json.loads(raw)
                    if not isinstance(val, list):
                        errors.append(f"{name} must be a JSON array.")
                        return []
                    return val
                except json.JSONDecodeError as exc:
                    errors.append(f"{name} is not valid JSON: {exc}")
                    return []
            errors.append(f"{name} must be a list.")
            return []

        cre_raw = _parse_list(creative_recommendations, "creative_recommendations")
        cmp_raw = _parse_list(comparisons, "comparisons")
        ev_raw = _parse_list(evidence_refs, "evidence_refs")

        if errors:
            self.repair_attempts += 1
            return {"accepted": False, "errors": errors}

        try:
            plan = SubmittedPlan(
                creative_recommendations=cre_raw,
                comparisons=cmp_raw,
                evidence_refs=ev_raw,
                rationale=(rationale or "").strip(),
            )
        except ValidationError as exc:
            self.repair_attempts += 1
            return {"accepted": False, "errors": [str(exc)]}

        # Check 1: Unresolved net_value candidates
        if self.bundle.request.objective == "net_value":
            unavail = [
                c.ad_id
                for c in self.current_plan.candidates
                if c.eligible_scope and c.primary_status == "unavailable" and c.qualifying_outcomes is not None
            ]
            if unavail:
                errors.append(
                    f"net_value candidates {sorted(set(unavail))} have unavailable primary value; "
                    "extract per-ad contribution terms from the question and call recompute_allocation."
                )

        # Check 2: Rationale & evidence_refs
        if len(plan.rationale) < 15:
            errors.append("rationale must be a clear explanation (at least 15 characters).")
        if not plan.evidence_refs:
            errors.append("evidence_refs_json must cite at least one source_id.")
        else:
            bad_refs = [e.source_id for e in plan.evidence_refs if e.source_id not in self.known_source_ids]
            if bad_refs:
                errors.append(
                    f"Unknown evidence source_ids not found in this case: {bad_refs[:5]}. "
                    "Use only exact IDs returned by the tools."
                )

        # Check 3: Comparisons validity & test budget arithmetic
        known_comps = set(self.bundle.ab_tests.keys())
        unalloc = float(self.current_plan.unallocated_budget_usd)
        for idx, c in enumerate(plan.comparisons):
            if c.status == "analyzed":
                if not c.comparison_id or c.comparison_id not in known_comps:
                    errors.append(
                        f"comparisons[{idx}] has status='analyzed' but comparison_id={c.comparison_id!r} "
                        f"is not in case A/B tests {sorted(known_comps)}."
                    )
                else:
                    valid_arms = {r.arm_id for r in self.bundle.ab_tests[c.comparison_id]}
                    bad_arms = [a for a in c.arms if a not in valid_arms]
                    if not c.arms or bad_arms:
                        errors.append(
                            f"comparisons[{idx}] (analyzed) arms={c.arms} must use exact recorded arm_ids "
                            f"from {c.comparison_id}: {sorted(valid_arms)}."
                        )
                if not c.finding:
                    errors.append(f"comparisons[{idx}] (analyzed) must include a non-empty 'finding'.")
            else:
                if c.comparison_id is not None:
                    errors.append(f"comparisons[{idx}] (proposed) must have comparison_id=null.")
                if not c.decision_rule:
                    errors.append(f"comparisons[{idx}] (proposed) must include a non-empty 'decision_rule'.")
                if c.estimated_cost_usd is not None:
                    if c.available_for_test_usd is None or not math.isclose(
                        c.available_for_test_usd, unalloc, abs_tol=0.01
                    ):
                        errors.append(
                            f"comparisons[{idx}].available_for_test_usd ({c.available_for_test_usd}) must equal "
                            f"unallocated_budget_usd ({unalloc})."
                        )
                    expected_fits = c.estimated_cost_usd <= unalloc + 1e-6
                    if c.fits_budget is not None and c.fits_budget != expected_fits:
                        errors.append(
                            f"comparisons[{idx}].fits_budget={c.fits_budget} contradicts "
                            f"estimated_cost_usd={c.estimated_cost_usd} vs available={unalloc}."
                        )

        if errors:
            self.repair_attempts += 1
            return {"accepted": False, "errors": errors}

        self.submitted_plan = plan
        return {"accepted": True, "errors": []}

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "get_campaign_brief":
            return self.get_campaign_brief()
        if name == "get_case_snapshot":
            return self.get_case_snapshot()
        if name == "get_ab_tests":
            return self.get_ab_tests()
        if name == "inspect_creative":
            return self.inspect_creative(ad_ids=args.get("ad_ids"))
        if name == "get_peer_benchmarks":
            return self.get_peer_benchmarks()
        if name == "recompute_allocation":
            return self.recompute_allocation(
                per_ad_values_json=args.get("per_ad_values_json", "{}"),
                disqualified_pairs_json=args.get("disqualified_pairs_json", "[]"),
            )
        if name == "submit_campaign_plan":
            return self.submit_campaign_plan(
                creative_recommendations=args.get(
                    "creative_recommendations", args.get("creative_recommendations_json", [])
                ),
                comparisons=args.get("comparisons", args.get("comparisons_json", [])),
                evidence_refs=args.get("evidence_refs", args.get("evidence_refs_json", [])),
                rationale=args.get("rationale", ""),
            )
        return {"error": f"Unknown tool: {name}"}


def build_genai_tools():
    """Return `google.genai.types.Tool` declarations for parallel tool calling."""
    from google.genai import types

    decls = [
        types.FunctionDeclaration(
            name="get_campaign_brief",
            description="Retrieve the campaign brief (goal, qualifying outcome definition, attribution windows).",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="get_case_snapshot",
            description=(
                "Retrieve all scopes (eligible and ineligible), deliveries, latest pre-cutoff outcome and "
                "secondary reports, active/upcoming ad_limits, and deterministic baseline allocations."
            ),
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="get_ab_tests",
            description="Retrieve all completed A/B comparisons touching this case's deliveries on or before as_of.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="inspect_creative",
            description=(
                "Inspect ad copy, CTA, cached visual/video transcript (with timestamps), and "
                "video_segment_metrics for the specified ad IDs (or all delivered ads if omitted)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "ad_ids": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Optional list of ad_ids to inspect, e.g. ['ad_12', 'ad_13'].",
                    )
                },
            ),
        ),
        types.FunctionDeclaration(
            name="get_peer_benchmarks",
            description="Retrieve peer/competitor ads and deliveries for this campaign.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="recompute_allocation",
            description=(
                "Deterministically recompute metrics and budget allocations using extracted per-ad "
                "contribution values (for net_value) and/or creative/language/audit disqualifiers."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "per_ad_values_json": types.Schema(
                        type=types.Type.STRING,
                        description='JSON object mapping ad_id to USD value, e.g. \'{"ad_09": 22, "ad_11": 25}\'.',
                    ),
                    "disqualified_pairs_json": types.Schema(
                        type=types.Type.STRING,
                        description='JSON array of [scope_id, ad_id] pairs to exclude, e.g. \'[["scope_10", "ad_03"]]\'.',
                    ),
                },
            ),
        ),
        types.FunctionDeclaration(
            name="submit_campaign_plan",
            description=(
                "Submit the final verified campaign plan (creative recommendations, A/B comparisons, "
                "evidence citations, and rationale). Deterministic allocations and metrics are attached automatically."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "creative_recommendations": types.Schema(
                        type=types.Type.ARRAY,
                        description="List of creative recommendation objects (empty [] if none needed).",
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "ad_variant_id": types.Schema(type=types.Type.STRING, nullable=True),
                                "element": types.Schema(type=types.Type.STRING),
                                "proposed_change": types.Schema(type=types.Type.STRING),
                                "reference": types.Schema(type=types.Type.STRING, nullable=True),
                                "reason": types.Schema(type=types.Type.STRING, nullable=True),
                                "source_id": types.Schema(type=types.Type.STRING, nullable=True),
                            },
                            required=["element", "proposed_change"],
                        ),
                    ),
                    "comparisons": types.Schema(
                        type=types.Type.ARRAY,
                        description="List of analyzed and/or proposed A/B comparison objects (empty [] if none).",
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "status": types.Schema(type=types.Type.STRING, enum=["analyzed", "proposed"]),
                                "comparison_id": types.Schema(type=types.Type.STRING, nullable=True),
                                "arms": types.Schema(
                                    type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)
                                ),
                                "varied": types.Schema(
                                    type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)
                                ),
                                "held_fixed": types.Schema(
                                    type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)
                                ),
                                "finding": types.Schema(type=types.Type.STRING, nullable=True),
                                "decision_rule": types.Schema(type=types.Type.STRING, nullable=True),
                                "estimated_cost_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                                "available_for_test_usd": types.Schema(type=types.Type.NUMBER, nullable=True),
                                "fits_budget": types.Schema(type=types.Type.BOOLEAN, nullable=True),
                                "fits_deadline": types.Schema(type=types.Type.BOOLEAN, nullable=True),
                            },
                            required=["status", "arms", "varied", "held_fixed"],
                        ),
                    ),
                    "evidence_refs": types.Schema(
                        type=types.Type.ARRAY,
                        description="List of grounded evidence reference objects citing exact tool source IDs.",
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "source_id": types.Schema(type=types.Type.STRING),
                                "detail": types.Schema(type=types.Type.STRING),
                            },
                            required=["source_id", "detail"],
                        ),
                    ),
                    "rationale": types.Schema(
                        type=types.Type.STRING,
                        description="Concise 2-4 sentence explanation tying the plan to the objective, budget, and limit.",
                    ),
                },
                required=[
                    "creative_recommendations",
                    "comparisons",
                    "evidence_refs",
                    "rationale",
                ],
            ),
        ),
    ]
    return [types.Tool(function_declarations=decls)]


def build_openai_tools() -> list[dict[str, Any]]:
    """Return OpenAI Chat Completions tool definitions with native JSON schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": "get_campaign_brief",
                "description": "Retrieve the campaign brief (goal, qualifying outcome definition, attribution windows).",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_case_snapshot",
                "description": (
                    "Retrieve all scopes (eligible and ineligible), deliveries, latest pre-cutoff outcome and "
                    "secondary reports, active/upcoming ad_limits, and deterministic baseline allocations."
                ),
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_ab_tests",
                "description": "Retrieve all completed A/B comparisons touching this case's deliveries on or before as_of.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_creative",
                "description": (
                    "Inspect ad copy, CTA, cached visual/video transcript (with timestamps), and "
                    "video_segment_metrics for the specified ad IDs (or all delivered ads if omitted)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ad_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of ad_ids to inspect, e.g. ['ad_12', 'ad_13'].",
                        }
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_peer_benchmarks",
                "description": "Retrieve peer/competitor ads and deliveries for this campaign.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "recompute_allocation",
                "description": (
                    "Deterministically recompute metrics and budget allocations using extracted per-ad "
                    "contribution values (for net_value) and/or creative/language/audit disqualifiers."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "per_ad_values_json": {
                            "type": "string",
                            "description": 'JSON object mapping ad_id to USD value, e.g. \'{"ad_09": 22, "ad_11": 25}\'.',
                        },
                        "disqualified_pairs_json": {
                            "type": "string",
                            "description": 'JSON array of [scope_id, ad_id] pairs to exclude, e.g. \'[["scope_10", "ad_03"]]\'.',
                        },
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit_campaign_plan",
                "description": (
                    "Submit the final verified campaign plan (creative recommendations, A/B comparisons, "
                    "evidence citations, and rationale). Deterministic allocations and metrics are attached automatically."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "creative_recommendations": {
                            "type": "array",
                            "description": "List of creative recommendation objects (empty [] if none needed).",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "ad_variant_id": {"type": ["string", "null"]},
                                    "element": {"type": "string"},
                                    "proposed_change": {"type": "string"},
                                    "reference": {"type": ["string", "null"]},
                                    "reason": {"type": ["string", "null"]},
                                    "source_id": {"type": ["string", "null"]},
                                },
                                "required": ["element", "proposed_change"],
                            },
                        },
                        "comparisons": {
                            "type": "array",
                            "description": "List of analyzed and/or proposed A/B comparison objects (empty [] if none).",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "status": {"type": "string", "enum": ["analyzed", "proposed"]},
                                    "comparison_id": {"type": ["string", "null"]},
                                    "arms": {"type": "array", "items": {"type": "string"}},
                                    "varied": {"type": "array", "items": {"type": "string"}},
                                    "held_fixed": {"type": "array", "items": {"type": "string"}},
                                    "finding": {"type": ["string", "null"]},
                                    "decision_rule": {"type": ["string", "null"]},
                                    "estimated_cost_usd": {"type": ["number", "null"]},
                                    "available_for_test_usd": {"type": ["number", "null"]},
                                    "fits_budget": {"type": ["boolean", "null"]},
                                    "fits_deadline": {"type": ["boolean", "null"]},
                                },
                                "required": ["status", "arms", "varied", "held_fixed"],
                            },
                        },
                        "evidence_refs": {
                            "type": "array",
                            "description": "List of grounded evidence reference objects citing exact tool source IDs.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "source_id": {"type": "string"},
                                    "detail": {"type": "string"},
                                },
                                "required": ["source_id", "detail"],
                            },
                        },
                        "rationale": {
                            "type": "string",
                            "description": "Concise 2-4 sentence explanation tying the plan to the objective, budget, and limit.",
                        },
                    },
                    "required": ["creative_recommendations", "comparisons", "evidence_refs", "rationale"],
                },
            },
        },
    ]
