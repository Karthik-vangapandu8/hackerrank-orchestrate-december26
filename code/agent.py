"""Gemini parallel tool-calling agent with verification gate, caching, and deterministic fallback."""

from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent_tools import CaseToolRuntime, build_genai_tools, build_openai_tools
from data_loader import CaseBundle
from media_ai import DEFAULT_MEDIA_CACHE, DEFAULT_MODEL
from prompt_loader import PROMPT_VERSION, render_case_user_prompt, render_repair_prompt, render_system_prompt
from usage_tracker import DEFAULT_USAGE_LOG, log_usage, parse_retry_delay, wait_for_rate_limit

DEFAULT_CASE_CACHE_DIR = Path("code/.cache/cases")


@dataclass
class AgentRunResult:
    case_id: str
    row: dict[str, str]
    trace: list[dict[str, Any]] = field(default_factory=list)
    used_fallback: bool = False
    from_cache: bool = False
    model: str = DEFAULT_MODEL
    prompt_version: str = PROMPT_VERSION


def _format_unalloc(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}"


def _build_deterministic_fallback_row(runtime: CaseToolRuntime) -> dict[str, str]:
    p = runtime.current_plan
    req = runtime.bundle.request
    ev_refs = list(p.evidence_refs)
    seen = {e["source_id"] for e in ev_refs}
    for c in p.candidates:
        if c.eligible_scope:
            for eid in c.evidence_ids:
                if eid not in seen:
                    seen.add(eid)
                    ev_refs.append({"source_id": eid, "detail": f"Supporting record for {c.ad_id} in {c.scope_id}."})

    if p.allocations:
        alloc_desc = ", ".join(
            f"{a['ad_variant_id']} in {a['scope']['scope_id']} (${a['allocation_usd']})" for a in p.allocations
        )
        rationale = (
            f"Funded {alloc_desc} based on confirmed {req.objective} and {req.secondary_metric} "
            f"{req.secondary_operator} {req.secondary_limit_pct:g}% as of {req.as_of}; "
            f"${_format_unalloc(p.unallocated_budget_usd)} remains unallocated."
        )
    else:
        rationale = (
            f"Left all ${req.budget_usd:g} unallocated because no eligible placement had confirmed "
            f"evidence meeting {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}% "
            f"as of {req.as_of}."
        )

    return {
        "case_id": req.case_id,
        "allocations_json": json.dumps(p.allocations, separators=(",", ":")),
        "unallocated_budget_usd": _format_unalloc(p.unallocated_budget_usd),
        "decision_metrics_json": json.dumps(p.decision_metrics, separators=(",", ":")),
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps(ev_refs[:12], separators=(",", ":")),
        "rationale": rationale,
    }


def _build_verified_row(runtime: CaseToolRuntime) -> dict[str, str]:
    assert runtime.submitted_plan is not None
    p = runtime.current_plan
    sub = runtime.submitted_plan
    return {
        "case_id": runtime.bundle.request.case_id,
        "allocations_json": json.dumps(p.allocations, separators=(",", ":")),
        "unallocated_budget_usd": _format_unalloc(p.unallocated_budget_usd),
        "decision_metrics_json": json.dumps(p.decision_metrics, separators=(",", ":")),
        "creative_recommendations_json": json.dumps(
            [c.to_output_dict() for c in sub.creative_recommendations], separators=(",", ":"), ensure_ascii=False
        ),
        "comparisons_json": json.dumps(
            [c.to_output_dict() for c in sub.comparisons], separators=(",", ":"), ensure_ascii=False
        ),
        "evidence_refs_json": json.dumps(
            [e.model_dump() for e in sub.evidence_refs], separators=(",", ":"), ensure_ascii=False
        ),
        "rationale": sub.rationale,
    }


def _cache_file(cache_dir: Path, case_id: str, model: str, prompt_version: str) -> Path:
    safe_model = model.replace("/", "_")
    return cache_dir / f"{case_id}__{safe_model}__{prompt_version}.json"


def _find_cached_case(cache_dir: Path, case_id: str, model: str, prompt_version: str) -> Path | None:
    """Prefer exact model cache, else reuse any verified cached result for this case & prompt version."""
    exact = _cache_file(cache_dir, case_id, model, prompt_version)
    if exact.exists():
        return exact
    if not cache_dir.exists():
        return None
    for candidate in sorted(cache_dir.glob(f"{case_id}__*__{prompt_version}.json")):
        return candidate
    return None


def _run_openai_loop(
    *,
    runtime: CaseToolRuntime,
    case_id: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_turns: int,
    max_repairs: int,
    usage_log_path: Path,
) -> list[dict[str, Any]]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Add OPENAI_API_KEY=... to .env or run with --offline.")

    from openai import OpenAI

    client = OpenAI(api_key=api_key, timeout=60.0)
    tools = build_openai_tools()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    trace: list[dict[str, Any]] = []
    read_only = {"get_campaign_brief", "get_case_snapshot", "get_ab_tests", "inspect_creative", "get_peer_benchmarks"}

    for turn in range(1, max_turns + 1):
        resp = None
        last_err: Exception | None = None
        for attempt in range(5):
            t0 = time.monotonic()
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=tools,
                    temperature=0.0,
                    parallel_tool_calls=True,
                )
                latency_ms = int((time.monotonic() - t0) * 1000)
                usage = getattr(resp, "usage", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                details = getattr(usage, "prompt_tokens_details", None)
                cached_tok = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
                log_usage(
                    stage="agent_turn",
                    model=model,
                    provider="openai",
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_tokens=cached_tok,
                    subject_id=f"{case_id}:turn_{turn}",
                    latency_ms=latency_ms,
                    log_path=usage_log_path,
                )
                break
            except Exception as exc:
                last_err = exc
                if attempt < 4:
                    fallback_s = min(30.0, (2.0 ** (attempt + 1)) + random.uniform(0.2, 1.2))
                    time.sleep(parse_retry_delay(exc, fallback_s))

        if resp is None:
            trace.append({"turn": turn, "error": f"API failure: {last_err}"})
            break

        msg = resp.choices[0].message
        tool_calls = list(msg.tool_calls or [])

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.content}
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ]
        messages.append(assistant_msg)

        if not tool_calls:
            trace.append({"turn": turn, "text_only": (msg.content or "")[:300]})
            messages.append(
                {
                    "role": "user",
                    "content": "Please finish by calling the `submit_campaign_plan` tool with your verified plan.",
                }
            )
            continue

        ro_indices = [i for i, tc in enumerate(tool_calls) if tc.function.name in read_only]
        st_indices = [i for i, tc in enumerate(tool_calls) if tc.function.name not in read_only]
        indexed_results: dict[int, tuple[str, str, dict[str, Any], dict[str, Any], int]] = {}

        def _exec(idx: int) -> tuple[int, str, str, dict[str, Any], dict[str, Any], int]:
            tc = tool_calls[idx]
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            except json.JSONDecodeError:
                args = {}
            t0 = time.monotonic()
            res = runtime.dispatch(name, args)
            ms = int((time.monotonic() - t0) * 1000)
            return idx, tc.id, name, args, res, ms

        if len(ro_indices) > 1:
            with ThreadPoolExecutor(max_workers=min(5, len(ro_indices))) as pool:
                for idx, tc_id, name, args, res, ms in pool.map(_exec, ro_indices):
                    indexed_results[idx] = (tc_id, name, args, res, ms)
        else:
            for i in ro_indices:
                idx, tc_id, name, args, res, ms = _exec(i)
                indexed_results[idx] = (tc_id, name, args, res, ms)

        for i in st_indices:
            idx, tc_id, name, args, res, ms = _exec(i)
            indexed_results[idx] = (tc_id, name, args, res, ms)

        turn_trace_calls = []
        repair_errors: list[str] | None = None
        for i in range(len(tool_calls)):
            tc_id, name, args, res, ms = indexed_results[i]
            turn_trace_calls.append(
                {
                    "tool": name,
                    "args": args if name != "submit_campaign_plan" else {"rationale": str(args.get("rationale", ""))[:120]},
                    "latency_ms": ms,
                    "accepted": res.get("accepted") if name == "submit_campaign_plan" else None,
                    "errors": res.get("errors") if name == "submit_campaign_plan" else None,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": json.dumps(res, ensure_ascii=False),
                }
            )
            if name == "submit_campaign_plan" and not res.get("accepted"):
                repair_errors = res.get("errors", [])

        trace.append({"turn": turn, "parallel_calls": len(tool_calls), "calls": turn_trace_calls})

        if runtime.submitted_plan is not None:
            break

        if repair_errors is not None:
            if runtime.repair_attempts > max_repairs:
                trace.append({"turn": turn, "status": "max_repairs_exceeded_fallback"})
                break
            messages.append({"role": "user", "content": render_repair_prompt(repair_errors, PROMPT_VERSION)})

    return trace


def run_case_agent(
    bundle: CaseBundle,
    *,
    dataset_dir: Path = Path("dataset"),
    provider: str = "google",
    model: str = DEFAULT_MODEL,
    max_turns: int = 6,
    max_repairs: int = 2,
    offline: bool = False,
    use_cache: bool = True,
    cache_dir: Path = DEFAULT_CASE_CACHE_DIR,
    media_cache_path: Path = DEFAULT_MEDIA_CACHE,
    usage_log_path: Path = DEFAULT_USAGE_LOG,
) -> AgentRunResult:
    """Run the hybrid parallel tool-calling agent (Gemini or OpenAI) for a single case."""
    case_id = bundle.request.case_id

    if offline:
        runtime = CaseToolRuntime(
            bundle,
            dataset_dir=dataset_dir,
            media_cache_path=media_cache_path,
            media_model=model,
            allow_live_media=False,
        )
        row = _build_deterministic_fallback_row(runtime)
        return AgentRunResult(
            case_id=case_id,
            row=row,
            trace=[{"turn": 0, "mode": "offline_deterministic"}],
            used_fallback=True,
            from_cache=False,
            model="offline",
            prompt_version=PROMPT_VERSION,
        )

    existing_cache = _find_cached_case(cache_dir, case_id, model, PROMPT_VERSION) if use_cache else None
    if existing_cache is not None:
        cached = json.loads(existing_cache.read_text(encoding="utf-8"))
        return AgentRunResult(
            case_id=case_id,
            row=cached["row"],
            trace=cached.get("trace", []),
            used_fallback=cached.get("used_fallback", False),
            from_cache=True,
            model=cached.get("model", model),
            prompt_version=PROMPT_VERSION,
        )

    load_dotenv()
    runtime = CaseToolRuntime(
        bundle,
        dataset_dir=dataset_dir,
        media_cache_path=media_cache_path,
        media_model=DEFAULT_MODEL,
        allow_live_media=provider == "google",
    )
    system_prompt = render_system_prompt(PROMPT_VERSION)
    user_prompt = render_case_user_prompt(bundle.request, PROMPT_VERSION)

    if provider == "openai":
        trace = _run_openai_loop(
            runtime=runtime,
            case_id=case_id,
            model=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_turns=max_turns,
            max_repairs=max_repairs,
            usage_log_path=usage_log_path,
        )
        used_fallback = runtime.submitted_plan is None
        row = _build_deterministic_fallback_row(runtime) if used_fallback else _build_verified_row(runtime)
        result = AgentRunResult(
            case_id=case_id,
            row=row,
            trace=trace,
            used_fallback=used_fallback,
            from_cache=False,
            model=model,
            prompt_version=PROMPT_VERSION,
        )
        cfile = _cache_file(cache_dir, case_id, model, PROMPT_VERSION)
        if use_cache and not used_fallback:
            cfile.parent.mkdir(parents=True, exist_ok=True)
            tmp = cfile.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "case_id": case_id,
                        "model": model,
                        "prompt_version": PROMPT_VERSION,
                        "used_fallback": used_fallback,
                        "row": row,
                        "trace": trace,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            tmp.replace(cfile)
        return result

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add GEMINI_API_KEY=... to .env or run with --offline.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))
    tools = build_genai_tools()
    cfile = _cache_file(cache_dir, case_id, model, PROMPT_VERSION)

    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
    ]
    trace: list[dict[str, Any]] = []

    for turn in range(1, max_turns + 1):
        response = None
        last_err: Exception | None = None
        for attempt in range(5):
            wait_for_rate_limit()
            t0 = time.monotonic()
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        tools=tools,
                        temperature=0.0,
                    ),
                )
                latency_ms = int((time.monotonic() - t0) * 1000)
                usage = getattr(response, "usage_metadata", None)
                log_usage(
                    stage="agent_turn",
                    model=model,
                    input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
                    output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
                    cached_tokens=int(getattr(usage, "cached_content_token_count", 0) or 0),
                    subject_id=f"{case_id}:turn_{turn}",
                    latency_ms=latency_ms,
                    log_path=usage_log_path,
                )
                break
            except Exception as exc:
                last_err = exc
                if attempt < 4:
                    fallback_s = min(45.0, (2.0 ** (attempt + 1)) + random.uniform(0.2, 1.2))
                    time.sleep(parse_retry_delay(exc, fallback_s))

        if response is None:
            trace.append({"turn": turn, "error": f"API failure: {last_err}"})
            break

        cand = response.candidates[0] if response.candidates else None
        if cand is None or cand.content is None:
            trace.append({"turn": turn, "error": "Empty model candidate"})
            break

        contents.append(cand.content)
        fn_calls = [p.function_call for p in (cand.content.parts or []) if getattr(p, "function_call", None)]

        if not fn_calls:
            text_out = " ".join(p.text for p in (cand.content.parts or []) if getattr(p, "text", None))
            trace.append({"turn": turn, "text_only": text_out[:300]})
            # Prompt model to call submit_campaign_plan if it replied with prose
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text="Please finish by calling the `submit_campaign_plan` tool with your verified plan."
                        )
                    ],
                )
            )
            continue

        # Execute read-only tool calls in parallel; stateful calls sequentially after
        read_only = {"get_campaign_brief", "get_case_snapshot", "get_ab_tests", "inspect_creative", "get_peer_benchmarks"}
        indexed_results: dict[int, tuple[str, dict[str, Any], dict[str, Any], int]] = {}

        ro_indices = [i for i, fc in enumerate(fn_calls) if fc.name in read_only]
        st_indices = [i for i, fc in enumerate(fn_calls) if fc.name not in read_only]

        def _exec(idx: int) -> tuple[int, str, dict[str, Any], dict[str, Any], int]:
            fc = fn_calls[idx]
            args = dict(fc.args) if fc.args else {}
            t0 = time.monotonic()
            res = runtime.dispatch(fc.name, args)
            ms = int((time.monotonic() - t0) * 1000)
            return idx, fc.name, args, res, ms

        if len(ro_indices) > 1:
            with ThreadPoolExecutor(max_workers=min(5, len(ro_indices))) as pool:
                for idx, name, args, res, ms in pool.map(_exec, ro_indices):
                    indexed_results[idx] = (name, args, res, ms)
        else:
            for i in ro_indices:
                idx, name, args, res, ms = _exec(i)
                indexed_results[idx] = (name, args, res, ms)

        for i in st_indices:
            idx, name, args, res, ms = _exec(i)
            indexed_results[idx] = (name, args, res, ms)

        turn_trace_calls = []
        response_parts = []
        repair_errors: list[str] | None = None

        for i in range(len(fn_calls)):
            name, args, res, ms = indexed_results[i]
            turn_trace_calls.append(
                {
                    "tool": name,
                    "args": args if name != "submit_campaign_plan" else {"rationale": args.get("rationale", "")[:120]},
                    "latency_ms": ms,
                    "accepted": res.get("accepted") if name == "submit_campaign_plan" else None,
                    "errors": res.get("errors") if name == "submit_campaign_plan" else None,
                }
            )
            response_parts.append(types.Part.from_function_response(name=name, response=res))
            if name == "submit_campaign_plan" and not res.get("accepted"):
                repair_errors = res.get("errors", [])

        trace.append({"turn": turn, "parallel_calls": len(fn_calls), "calls": turn_trace_calls})

        if runtime.submitted_plan is not None:
            contents.append(types.Content(role="user", parts=response_parts))
            break

        if repair_errors is not None:
            if runtime.repair_attempts > max_repairs:
                trace.append({"turn": turn, "status": "max_repairs_exceeded_fallback"})
                break
            response_parts.append(types.Part.from_text(text=render_repair_prompt(repair_errors, PROMPT_VERSION)))

        contents.append(types.Content(role="user", parts=response_parts))

    used_fallback = runtime.submitted_plan is None
    row = _build_deterministic_fallback_row(runtime) if used_fallback else _build_verified_row(runtime)

    result = AgentRunResult(
        case_id=case_id,
        row=row,
        trace=trace,
        used_fallback=used_fallback,
        from_cache=False,
        model=model,
        prompt_version=PROMPT_VERSION,
    )

    if use_cache and not used_fallback:
        cfile.parent.mkdir(parents=True, exist_ok=True)
        tmp = cfile.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "case_id": case_id,
                    "model": model,
                    "prompt_version": PROMPT_VERSION,
                    "used_fallback": used_fallback,
                    "row": row,
                    "trace": trace,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp.replace(cfile)

    return result
