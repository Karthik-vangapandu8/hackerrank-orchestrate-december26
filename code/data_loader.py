"""Load all CSVs, 8 SQLite databases, and campaign briefs into fast lookup dicts."""

from __future__ import annotations

import csv
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _read_sqlite(db_path: Path, table: str) -> list[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(f'SELECT * FROM "{table}"').fetchall()]
    finally:
        conn.close()


@dataclass
class Dataset:
    scopes_by_case: dict[str, list[dict]]
    deliveries_by_scope: dict[str, list[dict]]
    deliveries_by_id: dict[str, dict]
    outcomes_by_delivery: dict[str, list[dict]]
    secondary_by_delivery: dict[str, list[dict]]
    limits_by_scope_ad: dict[tuple[str, str], list[dict]]
    ads_by_id: dict[str, dict]
    ads_by_campaign: dict[str, list[dict]]
    ab_tests_by_id: dict[str, list[dict]]
    ab_tests_by_delivery: dict[str, list[dict]]
    video_segs_by_delivery: dict[str, list[dict]]
    briefs_by_campaign: dict[str, str]


def load_dataset(ds: Path) -> Dataset:
    scopes_by_case: dict[str, list[dict]] = defaultdict(list)
    for r in _read_sqlite(ds / "case_scopes.sqlite", "case_scopes"):
        scopes_by_case[r["case_id"]].append(r)

    deliveries_by_scope: dict[str, list[dict]] = defaultdict(list)
    deliveries_by_id: dict[str, dict] = {}
    for r in _read_sqlite(ds / "delivery_report.sqlite", "delivery_report"):
        deliveries_by_scope[r["scope_id"]].append(r)
        deliveries_by_id[r["delivery_id"]] = r

    outcomes_by_delivery: dict[str, list[dict]] = defaultdict(list)
    for r in _read_sqlite(ds / "outcome_reports.sqlite", "outcome_reports"):
        outcomes_by_delivery[r["delivery_id"]].append(r)

    secondary_by_delivery: dict[str, list[dict]] = defaultdict(list)
    for r in _read_sqlite(ds / "secondary_reports.sqlite", "secondary_reports"):
        secondary_by_delivery[r["delivery_id"]].append(r)

    limits_by_scope_ad: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in _read_sqlite(ds / "ad_limits.sqlite", "ad_limits"):
        limits_by_scope_ad[(r["scope_id"], r["ad_id"])].append(r)

    ads_by_id: dict[str, dict] = {}
    ads_by_campaign: dict[str, list[dict]] = defaultdict(list)
    for r in _read_sqlite(ds / "ads.sqlite", "ads"):
        ads_by_id[r["ad_id"]] = r
        ads_by_campaign[r["campaign_id"]].append(r)

    ab_tests_by_id: dict[str, list[dict]] = defaultdict(list)
    ab_tests_by_delivery: dict[str, list[dict]] = defaultdict(list)
    for r in _read_sqlite(ds / "ab_tests.sqlite", "ab_tests"):
        ab_tests_by_id[r["comparison_id"]].append(r)
        ab_tests_by_delivery[r["delivery_id"]].append(r)

    video_segs_by_delivery: dict[str, list[dict]] = defaultdict(list)
    for r in _read_sqlite(ds / "video_segment_metrics.sqlite", "video_segment_metrics"):
        video_segs_by_delivery[r["delivery_id"]].append(r)

    briefs_by_campaign: dict[str, str] = {}
    for p in sorted((ds / "campaign_briefs").glob("*.md")):
        briefs_by_campaign[p.stem] = p.read_text(encoding="utf-8")

    return Dataset(
        scopes_by_case=scopes_by_case,
        deliveries_by_scope=deliveries_by_scope,
        deliveries_by_id=deliveries_by_id,
        outcomes_by_delivery=outcomes_by_delivery,
        secondary_by_delivery=secondary_by_delivery,
        limits_by_scope_ad=limits_by_scope_ad,
        ads_by_id=ads_by_id,
        ads_by_campaign=ads_by_campaign,
        ab_tests_by_id=ab_tests_by_id,
        ab_tests_by_delivery=ab_tests_by_delivery,
        video_segs_by_delivery=video_segs_by_delivery,
        briefs_by_campaign=briefs_by_campaign,
    )
