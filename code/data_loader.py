"""Deterministic SQLite and CSV data loader with strict `as_of` cutoff enforcement.

Loads all 8 SQLite databases and 30 campaign briefs once into memory, then
assembles a self-contained `CaseBundle` for any marketing request row with:
- Strict `reported_on <= as_of` filtering on outcome, secondary, ab_test,
  video_segment, and ad_limit records.
- Strict `effective_on <= as_of` filtering for active `ad_limits` (while
  retaining already-reported future releases separately for context).
- Latest-row deduplication for restated or settled `outcome_reports`,
  `secondary_reports`, and versioned `ad_limits`.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MarketingRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


@dataclass(frozen=True)
class ScopeRecord:
    scope_id: str
    case_id: str | None
    country: str
    region: str | None
    audience: str
    platform: str
    channel: str
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: int | None
    max_spend_usd: float | None


@dataclass(frozen=True)
class AdRecord:
    ad_id: str
    campaign_id: str
    ad_copy: str | None
    cta: str | None
    media_path: str
    ad_source: str  # 'campaign' | 'peer'
    brand: str


@dataclass(frozen=True)
class DeliveryRecord:
    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: float
    ad_id: str


@dataclass(frozen=True)
class OutcomeReportRecord:
    report_id: str
    delivery_id: str
    event: str
    stage: str  # 'funnel' | 'outcome'
    count: int | None
    reported_on: str
    settles_on: str | None
    measurement_definition: str | None


@dataclass(frozen=True)
class SecondaryReportRecord:
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int
    reported_on: str
    settles_on: str | None


@dataclass(frozen=True)
class AdLimitRecord:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None
    remaining_capacity: int | None
    effective_on: str
    reported_on: str
    reason: str


@dataclass(frozen=True)
class ABTestRow:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


@dataclass(frozen=True)
class VideoSegmentRecord:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    reported_on: str


@dataclass
class CaseBundle:
    request: MarketingRequest
    brief_path: str | None
    brief_text: str
    scopes: dict[str, ScopeRecord]
    ads: dict[str, AdRecord]
    deliveries: list[DeliveryRecord]
    # Latest pre-cutoff reports keyed by (delivery_id, event) and (delivery_id, metric)
    latest_outcomes: dict[tuple[str, str], OutcomeReportRecord]
    latest_secondaries: dict[tuple[str, str], SecondaryReportRecord]
    # All pre-cutoff outcome/secondary rows (for audit/citations)
    all_outcomes_by_delivery: dict[str, list[OutcomeReportRecord]]
    all_secondaries_by_delivery: dict[str, list[SecondaryReportRecord]]
    # Active ad limits (reported_on <= as_of AND effective_on <= as_of), latest per (scope_id, ad_id)
    active_ad_limits: dict[tuple[str, str], AdLimitRecord]
    # Future-effective ad limits already reported by as_of (for rationale/context only)
    upcoming_ad_limits: dict[tuple[str, str], list[AdLimitRecord]]
    # Completed A/B tests touching this case's deliveries (reported_on <= as_of)
    ab_tests: dict[str, list[ABTestRow]]
    # Video segment metrics for this case's deliveries (reported_on <= as_of)
    video_segments_by_delivery: dict[str, list[VideoSegmentRecord]]
    # Peer deliveries for the same campaign_id (if any)
    peer_deliveries: list[DeliveryRecord] = field(default_factory=list)
    peer_scopes: dict[str, ScopeRecord] = field(default_factory=dict)


def _opt_float(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    return float(val)


def load_requests(csv_path: Path) -> list[MarketingRequest]:
    requests: list[MarketingRequest] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            requests.append(
                MarketingRequest(
                    case_id=row["case_id"].strip(),
                    campaign_id=row["campaign_id"].strip(),
                    question=row["question"].strip(),
                    as_of=row["as_of"].strip(),
                    decision_deadline=row["decision_deadline"].strip(),
                    budget_usd=float(row["budget_usd"]),
                    objective=row["objective"].strip(),
                    success_event=row["success_event"].strip(),
                    outcome_value_usd=_opt_float(row.get("outcome_value_usd")),
                    incentive_cost_usd=_opt_float(row.get("incentive_cost_usd")),
                    secondary_metric=row["secondary_metric"].strip(),
                    secondary_operator=row["secondary_operator"].strip(),
                    secondary_limit_pct=float(row["secondary_limit_pct"]),
                )
            )
    return requests


class DatasetStore:
    """In-memory indexed view of all 8 SQLite databases and 30 campaign briefs."""

    def __init__(self, dataset_dir: Path = Path("dataset")) -> None:
        self.dataset_dir = dataset_dir
        self.briefs: dict[str, tuple[str, str]] = {}  # campaign_id -> (rel_path, text)
        self.scopes_by_case: dict[str, list[ScopeRecord]] = defaultdict(list)
        self.scopes_by_id: dict[str, ScopeRecord] = {}
        self.ads_by_campaign: dict[str, dict[str, AdRecord]] = defaultdict(dict)
        self.ads_by_id: dict[str, AdRecord] = {}
        self.deliveries_by_scope: dict[str, list[DeliveryRecord]] = defaultdict(list)
        self.deliveries_by_ad: dict[str, list[DeliveryRecord]] = defaultdict(list)
        self.outcomes_by_delivery: dict[str, list[OutcomeReportRecord]] = defaultdict(list)
        self.secondaries_by_delivery: dict[str, list[SecondaryReportRecord]] = defaultdict(list)
        self.ad_limits_by_scope: dict[str, list[AdLimitRecord]] = defaultdict(list)
        self.ab_tests_by_delivery: dict[str, list[ABTestRow]] = defaultdict(list)
        self.ab_tests_by_comp: dict[str, list[ABTestRow]] = defaultdict(list)
        self.video_segments_by_delivery: dict[str, list[VideoSegmentRecord]] = defaultdict(list)

        self._load_briefs()
        self._load_scopes()
        self._load_ads()
        self._load_deliveries()
        self._load_outcomes()
        self._load_secondaries()
        self._load_ad_limits()
        self._load_ab_tests()
        self._load_video_segments()

    def _load_briefs(self) -> None:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        if not briefs_dir.exists():
            return
        cid_re = re.compile(r"`(campaign_\d+)`")
        for md_path in sorted(briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            m = cid_re.search(text)
            if m:
                self.briefs[m.group(1)] = (str(md_path), text)

    def _query_all(self, db_name: str, sql: str) -> list[tuple[Any, ...]]:
        conn = sqlite3.connect(self.dataset_dir / db_name)
        try:
            return conn.execute(sql).fetchall()
        finally:
            conn.close()

    def _load_scopes(self) -> None:
        rows = self._query_all(
            "case_scopes.sqlite",
            "SELECT scope_id, case_id, country, region, audience, platform, channel, "
            "device, os, language, age_band, eligible, max_spend_usd FROM case_scopes",
        )
        for r in rows:
            rec = ScopeRecord(*r)
            self.scopes_by_id[rec.scope_id] = rec
            if rec.case_id is not None:
                self.scopes_by_case[rec.case_id].append(rec)

    def _load_ads(self) -> None:
        rows = self._query_all(
            "ads.sqlite",
            "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads",
        )
        for r in rows:
            rec = AdRecord(*r)
            self.ads_by_id[rec.ad_id] = rec
            self.ads_by_campaign[rec.campaign_id][rec.ad_id] = rec

    def _load_deliveries(self) -> None:
        rows = self._query_all(
            "delivery_report.sqlite",
            "SELECT delivery_id, scope_id, delivery_date, impressions, clicks, "
            "interactions, video_starts, spend_usd, ad_id FROM delivery_report",
        )
        for r in rows:
            rec = DeliveryRecord(*r)
            self.deliveries_by_scope[rec.scope_id].append(rec)
            self.deliveries_by_ad[rec.ad_id].append(rec)

    def _load_outcomes(self) -> None:
        rows = self._query_all(
            "outcome_reports.sqlite",
            "SELECT report_id, delivery_id, event, stage, count, reported_on, "
            "settles_on, measurement_definition FROM outcome_reports",
        )
        for r in rows:
            rec = OutcomeReportRecord(*r)
            self.outcomes_by_delivery[rec.delivery_id].append(rec)

    def _load_secondaries(self) -> None:
        rows = self._query_all(
            "secondary_reports.sqlite",
            "SELECT report_id, delivery_id, metric, numerator, denominator, "
            "window_days, reported_on, settles_on FROM secondary_reports",
        )
        for r in rows:
            rec = SecondaryReportRecord(*r)
            self.secondaries_by_delivery[rec.delivery_id].append(rec)

    def _load_ad_limits(self) -> None:
        rows = self._query_all(
            "ad_limits.sqlite",
            "SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, "
            "effective_on, reported_on, reason FROM ad_limits",
        )
        for r in rows:
            rec = AdLimitRecord(*r)
            self.ad_limits_by_scope[rec.scope_id].append(rec)

    def _load_ab_tests(self) -> None:
        rows = self._query_all(
            "ab_tests.sqlite",
            "SELECT comparison_id, arm_id, delivery_id, assignment_method, "
            "changed_element, held_fixed, reported_on FROM ab_tests",
        )
        for r in rows:
            rec = ABTestRow(*r)
            self.ab_tests_by_delivery[rec.delivery_id].append(rec)
            self.ab_tests_by_comp[rec.comparison_id].append(rec)

    def _load_video_segments(self) -> None:
        rows = self._query_all(
            "video_segment_metrics.sqlite",
            "SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms, "
            "playbacks_at_start, playbacks_at_end, cta_clicks, reported_on "
            "FROM video_segment_metrics",
        )
        for r in rows:
            rec = VideoSegmentRecord(*r)
            self.video_segments_by_delivery[rec.delivery_id].append(rec)

    def load_case_bundle(self, req: MarketingRequest) -> CaseBundle:
        as_of = req.as_of
        brief_path, brief_text = self.briefs.get(req.campaign_id, (None, ""))
        scopes = {s.scope_id: s for s in self.scopes_by_case.get(req.case_id, [])}
        ads = dict(self.ads_by_campaign.get(req.campaign_id, {}))

        # Client deliveries in case scopes with delivery_date <= as_of
        deliveries: list[DeliveryRecord] = []
        for sid in scopes:
            for d in self.deliveries_by_scope.get(sid, []):
                if d.delivery_date <= as_of:
                    deliveries.append(d)
        deliveries.sort(key=lambda d: (d.scope_id, d.ad_id, d.delivery_date, d.delivery_id))

        # Latest pre-cutoff outcome & secondary reports per delivery
        latest_outcomes: dict[tuple[str, str], OutcomeReportRecord] = {}
        all_outcomes_by_delivery: dict[str, list[OutcomeReportRecord]] = {}
        latest_secondaries: dict[tuple[str, str], SecondaryReportRecord] = {}
        all_secondaries_by_delivery: dict[str, list[SecondaryReportRecord]] = {}
        ab_comp_ids: set[str] = set()
        video_segs: dict[str, list[VideoSegmentRecord]] = {}

        for d in deliveries:
            outs = [o for o in self.outcomes_by_delivery.get(d.delivery_id, []) if o.reported_on <= as_of]
            outs.sort(key=lambda o: (o.reported_on, o.report_id))
            all_outcomes_by_delivery[d.delivery_id] = outs
            for o in outs:
                latest_outcomes[(d.delivery_id, o.event)] = o

            secs = [s for s in self.secondaries_by_delivery.get(d.delivery_id, []) if s.reported_on <= as_of]
            secs.sort(key=lambda s: (s.reported_on, s.report_id))
            all_secondaries_by_delivery[d.delivery_id] = secs
            for s in secs:
                latest_secondaries[(d.delivery_id, s.metric)] = s

            for ab in self.ab_tests_by_delivery.get(d.delivery_id, []):
                if ab.reported_on <= as_of:
                    ab_comp_ids.add(ab.comparison_id)

            segs = [v for v in self.video_segments_by_delivery.get(d.delivery_id, []) if v.reported_on <= as_of]
            if segs:
                segs.sort(key=lambda v: (v.segment_start_ms, v.segment_end_ms))
                video_segs[d.delivery_id] = segs

        ab_tests: dict[str, list[ABTestRow]] = {}
        for cid in sorted(ab_comp_ids):
            rows = [r for r in self.ab_tests_by_comp.get(cid, []) if r.reported_on <= as_of]
            rows.sort(key=lambda r: (r.arm_id, r.delivery_id))
            ab_tests[cid] = rows

        # Active ad limits: reported_on <= as_of AND effective_on <= as_of; latest wins
        active_ad_limits: dict[tuple[str, str], AdLimitRecord] = {}
        upcoming_ad_limits: dict[tuple[str, str], list[AdLimitRecord]] = defaultdict(list)
        for sid in scopes:
            lims = [lim for lim in self.ad_limits_by_scope.get(sid, []) if lim.reported_on <= as_of]
            lims.sort(key=lambda lim: (lim.effective_on, lim.reported_on, lim.limit_id))
            for lim in lims:
                key = (lim.scope_id, lim.ad_id)
                if lim.effective_on <= as_of:
                    active_ad_limits[key] = lim
                else:
                    upcoming_ad_limits[key].append(lim)

        # Peer deliveries for this campaign (case_id IS NULL scopes, delivery_date <= as_of)
        peer_deliveries: list[DeliveryRecord] = []
        peer_scopes: dict[str, ScopeRecord] = {}
        for aid, ad in ads.items():
            if ad.ad_source != "peer":
                continue
            for d in self.deliveries_by_ad.get(aid, []):
                sc = self.scopes_by_id.get(d.scope_id)
                if sc is not None and sc.case_id is None and d.delivery_date <= as_of:
                    peer_deliveries.append(d)
                    peer_scopes[sc.scope_id] = sc

        return CaseBundle(
            request=req,
            brief_path=brief_path,
            brief_text=brief_text,
            scopes=scopes,
            ads=ads,
            deliveries=deliveries,
            latest_outcomes=latest_outcomes,
            latest_secondaries=latest_secondaries,
            all_outcomes_by_delivery=all_outcomes_by_delivery,
            all_secondaries_by_delivery=all_secondaries_by_delivery,
            active_ad_limits=active_ad_limits,
            upcoming_ad_limits=dict(upcoming_ad_limits),
            ab_tests=ab_tests,
            video_segments_by_delivery=video_segs,
            peer_deliveries=peer_deliveries,
            peer_scopes=peer_scopes,
        )
