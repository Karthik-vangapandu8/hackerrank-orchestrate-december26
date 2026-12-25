"""Tool definitions and deterministic verification gate for the parallel tool-calling agent."""

from __future__ import annotations

import json
from typing import Any

import google.ai.generativelanguage as glm

from creative_and_ab import CaseReasoningOutput
from data_loader import Dataset


def build_tool_declarations() -> glm.Tool:
    str_type = glm.Type.STRING
    obj_type = glm.Type.OBJECT

    def _one_arg(name: str, desc: str) -> glm.FunctionDeclaration:
        return glm.FunctionDeclaration(
            name=name,
            description=desc,
            parameters=glm.Schema(
                type=obj_type,
                properties={"case_id": glm.Schema(type=str_type, description="The case_id to inspect.")},
                required=["case_id"],
            ),
        )

    return glm.Tool(
        function_declarations=[
            _one_arg(
                "get_verified_metrics_and_limits",
                "Return deterministically computed allocations, unallocated_budget_usd, decision_metrics, and evidence_refs at as_of. Always call this first.",
            ),
            _one_arg(
                "get_creatives_and_media",
                "Return ad copy, CTA, cached media summaries (.jpg/.mp4), and video_segment_metrics for client ads in this case. Skip if the request only asks about budget/limits.",
            ),
            _one_arg(
                "get_ab_tests_and_peers",
                "Return completed A/B tests reported by as_of in eligible scopes plus comparable peer ads in the same campaign.",
            ),
            _one_arg(
                "get_campaign_brief",
                "Return the shared markdown campaign brief. Skip unless campaign-level rules beyond the request text are required.",
            ),
            glm.FunctionDeclaration(
                name="submit_campaign_plan",
                description="Submit the final creative_recommendations, comparisons, extra_evidence_refs, and rationale as a JSON string for deterministic verification.",
                parameters=glm.Schema(
                    type=obj_type,
                    properties={
                        "case_id": glm.Schema(type=str_type, description="The case_id being submitted."),
                        "plan_json": glm.Schema(
                            type=str_type,
                            description="Strict JSON string with keys: creative_recommendations, comparisons, extra_evidence_refs, rationale.",
                        ),
                    },
                    required=["case_id", "plan_json"],
                ),
            ),
        ]
    )


class AgentTools:
    def __init__(
        self,
        ds: Dataset,
        reqs_by_id: dict[str, dict[str, str]],
        num_results: dict[str, dict[str, Any]],
        media_cache: dict[str, dict],
    ) -> None:
        self.ds = ds
        self.reqs_by_id = reqs_by_id
        self.num_results = num_results
        self.media_cache = media_cache
        self.accepted_plans: dict[str, dict] = {}

    def _completed_ab_ids(self, case_id: str) -> set[str]:
        req = self.reqs_by_id[case_id]
        as_of = req["as_of"]
        ab_ids: set[str] = set()
        for sc in self.ds.scopes_by_case.get(case_id, []):
            if not sc.get("eligible"):
                continue
            for d in self.ds.deliveries_by_scope.get(sc["scope_id"], []):
                if d["delivery_date"] <= as_of:
                    for ab in self.ds.ab_tests_by_delivery.get(d["delivery_id"], []):
                        if (ab.get("reported_on") or "") <= as_of:
                            ab_ids.add(ab["comparison_id"])
        return ab_ids

    def get_verified_metrics_and_limits(self, case_id: str) -> dict[str, Any]:
        return self.num_results[case_id]

    def get_creatives_and_media(self, case_id: str) -> dict[str, Any]:
        req = self.reqs_by_id[case_id]
        as_of = req["as_of"]
        ad_ids: set[str] = set()
        video_segs: list[dict] = []
        for sc in self.ds.scopes_by_case.get(case_id, []):
            if not sc.get("eligible"):
                continue
            for d in self.ds.deliveries_by_scope.get(sc["scope_id"], []):
                if d["delivery_date"] <= as_of:
                    ad_ids.add(d["ad_id"])
                    for vs in self.ds.video_segs_by_delivery.get(d["delivery_id"], []):
                        if (vs.get("reported_on") or "") <= as_of:
                            video_segs.append(vs)

        creatives = []
        for aid in sorted(ad_ids):
            ad = self.ds.ads_by_id.get(aid)
            if not ad or ad.get("ad_source") == "peer":
                continue
            creatives.append({
                "ad_id": aid,
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_path": ad.get("media_path"),
                "media_summary": self.media_cache.get(ad.get("media_path") or "", {}),
            })
        return {"creatives": creatives, "video_segments": video_segs[:20]}

    def get_ab_tests_and_peers(self, case_id: str) -> dict[str, Any]:
        req = self.reqs_by_id[case_id]
        ab_ids = self._completed_ab_ids(case_id)
        ab_tests = {ab_id: self.ds.ab_tests_by_id[ab_id] for ab_id in sorted(ab_ids)}
        peers = [
            {
                "ad_id": ad["ad_id"],
                "brand": ad.get("brand"),
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_summary": self.media_cache.get(ad.get("media_path") or "", {}),
            }
            for ad in self.ds.ads_by_campaign.get(req["campaign_id"], [])
            if ad.get("ad_source") == "peer"
        ]
        return {"ab_tests_in_case": ab_tests, "peer_ads": peers}

    def get_campaign_brief(self, case_id: str) -> dict[str, Any]:
        req = self.reqs_by_id[case_id]
        cid = req["campaign_id"]
        # Match brief by brand or campaign_id mention
        for name, text in self.ds.briefs_by_campaign.items():
            if cid in text:
                return {"brief_file": name, "brief": text[:3000]}
        return {"brief_file": None, "brief": ""}

    def submit_campaign_plan(self, case_id: str, plan_json: str) -> dict[str, Any]:
        decoder = json.JSONDecoder()
        text = (plan_json or "").strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        try:
            raw, _ = decoder.raw_decode(text)
        except Exception as exc:
            return {"accepted": False, "errors": [f"Invalid JSON in plan_json: {exc}"]}
        if not isinstance(raw, dict):
            return {"accepted": False, "errors": ["plan_json must decode to a JSON object"]}

        # Normalize minor LLM quirks before Pydantic validation
        fixed_refs = []
        for ref in raw.get("extra_evidence_refs", []) or []:
            if isinstance(ref, dict) and "source_id" in ref:
                fixed_refs.append({"source_id": str(ref["source_id"]), "detail": str(ref.get("detail", ""))})
            elif isinstance(ref, dict) and len(ref) == 1:
                k, v = next(iter(ref.items()))
                fixed_refs.append({"source_id": str(k), "detail": str(v)})
        raw["extra_evidence_refs"] = fixed_refs

        fixed_recs = []
        for rec in raw.get("creative_recommendations", []) or []:
            if not isinstance(rec, dict):
                continue
            if "proposed_change" not in rec:
                rec["proposed_change"] = str(rec.get("action") or rec.get("change") or "keep")
            if "reason" not in rec:
                rec["reason"] = str(rec.get("rationale") or "")
            fixed_recs.append(rec)
        raw["creative_recommendations"] = fixed_recs

        for comp in raw.get("comparisons", []) or []:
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
                if comp.get("comparison_id"):
                    comp["status"] = "analyzed"
                elif comp.get("status") == "proposed":
                    comp["comparison_id"] = None

        try:
            validated = CaseReasoningOutput.model_validate(raw)
        except Exception as exc:
            return {"accepted": False, "errors": [f"Pydantic schema validation failed: {exc}"]}

        # Deterministic verification gate checks
        errors = []
        expected_ab = self._completed_ab_ids(case_id)
        cited_ab = {c.comparison_id for c in validated.comparisons if c.comparison_id}
        missing_ab = sorted(expected_ab - cited_ab)
        if missing_ab:
            errors.append(f"Missing analyzed comparison entries for completed ab_tests: {missing_ab}")
        if len(validated.rationale.strip()) < 15:
            errors.append("rationale must be a concise 2-4 sentence explanation (>= 15 chars)")

        if errors:
            return {"accepted": False, "errors": errors}

        self.accepted_plans[case_id] = validated.model_dump()
        return {"accepted": True}

    def dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_"):
            return {"error": f"Unknown tool: {name}"}
        try:
            return fn(**args)
        except Exception as exc:
            return {"error": f"Tool {name} failed: {exc}"}
