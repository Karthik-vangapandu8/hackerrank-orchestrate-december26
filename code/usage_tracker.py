"""Token usage logging and markdown report generation for Gemini API calls."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_USAGE_LOG = Path("code/.cache/usage_log.json")

# Estimated pricing per 1M tokens (USD) per model; overrideable
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o-mini": (0.15, 0.60),
}

_LOCK = threading.Lock()
_RATE_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0


def wait_for_rate_limit(min_interval_s: float | None = None) -> None:
    """Global thread-safe pacing across all Gemini calls (default 4.3s ~= 14 RPM for Free Tier)."""
    global _LAST_CALL_TS
    interval = (
        min_interval_s
        if min_interval_s is not None
        else float(os.environ.get("GEMINI_MIN_INTERVAL_S", "4.3"))
    )
    if interval <= 0:
        return
    with _RATE_LOCK:
        now = time.monotonic()
        wait = (_LAST_CALL_TS + interval) - now
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL_TS = time.monotonic()


def parse_retry_delay(exc: Exception, default_s: float) -> float:
    """Extract server-requested retryDelay (e.g. 'Please retry in 11.4s') if present."""
    msg = str(exc)
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if m:
        return float(m.group(1)) + 1.5
    m2 = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if m2:
        return float(m2.group(1)) + 1.5
    return default_s


def log_usage(
    *,
    stage: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
    subject_id: str = "",
    latency_ms: int = 0,
    provider: str = "google",
    log_path: Path = DEFAULT_USAGE_LOG,
) -> dict[str, Any]:
    """Append a single model call's token usage to `code/.cache/usage_log.json`."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "model": model,
        "stage": stage,
        "subject_id": subject_id,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "cached_tokens": int(cached_tokens),
        "total_tokens": int(input_tokens) + int(output_tokens),
        "latency_ms": int(latency_ms),
    }
    with _LOCK:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.exists():
            try:
                data = json.loads(log_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or "calls" not in data:
                    data = {"calls": []}
            except json.JSONDecodeError:
                data = {"calls": []}
        else:
            data = {"calls": []}
        data["calls"].append(entry)
        tmp = log_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(log_path)
    return entry


def load_usage(log_path: Path = DEFAULT_USAGE_LOG) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    data = json.loads(log_path.read_text(encoding="utf-8"))
    return list(data.get("calls", []))


def write_usage_report(
    num_requests: int,
    report_path: Path = Path("code/evaluation/usage_report.md"),
    log_path: Path = DEFAULT_USAGE_LOG,
) -> Path:
    """Generate `evaluation/usage_report.md` from logged model calls."""
    calls = load_usage(log_path)
    by_model: dict[str, dict[str, Any]] = {}
    for c in calls:
        m = c["model"]
        agg = by_model.setdefault(
            m,
            {"provider": c.get("provider", "google"), "calls": 0, "in": 0, "out": 0, "cached": 0},
        )
        agg["calls"] += 1
        agg["in"] += int(c.get("input_tokens", 0))
        agg["out"] += int(c.get("output_tokens", 0))
        agg["cached"] += int(c.get("cached_tokens", 0))

    total_calls = sum(v["calls"] for v in by_model.values())
    total_in = sum(v["in"] for v in by_model.values())
    total_out = sum(v["out"] for v in by_model.values())
    total_tokens = total_in + total_out
    total_cost = 0.0

    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- Requests in run: **{num_requests}**",
        f"- Total model calls: **{total_calls}**",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for model, agg in sorted(by_model.items()):
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.10, 0.40))
        cost = (agg["in"] / 1_000_000.0) * in_rate + (agg["out"] / 1_000_000.0) * out_rate
        total_cost += cost
        mtot = agg["in"] + agg["out"]
        lines.append(
            f"| {agg['provider']} | `{model}` | {agg['calls']} | {agg['in']:,} | {agg['out']:,} | "
            f"{agg['cached']:,} | {mtot:,} | ${cost:.4f} |"
        )

    avg_tokens = total_tokens / num_requests if num_requests > 0 else 0.0
    avg_cost = total_cost / num_requests if num_requests > 0 else 0.0
    lines.extend(
        [
            "",
            "## Overall Totals",
            "",
            f"- Total input tokens: **{total_in:,}**",
            f"- Total output tokens: **{total_out:,}**",
            f"- Total tokens: **{total_tokens:,}**",
            f"- Average tokens per request: **{avg_tokens:,.1f}**",
            f"- Estimated total cost: **${total_cost:.4f}**",
            f"- Estimated cost per request: **${avg_cost:.6f}**",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
