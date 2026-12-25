"""Bounded parallel tool-calling agent runtime with deterministic verification gate and caching."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import google.ai.generativelanguage as glm
import google.generativeai as genai

from agent_tools import AgentTools, build_tool_declarations
from media_ai import DEFAULT_MODEL, log_usage
from prompt_loader import render_prompt


class AgentRuntime:
    def __init__(
        self,
        tools: AgentTools,
        cache_dir: Path,
        model_name: str = DEFAULT_MODEL,
        max_turns: int = 6,
        offline: bool = False,
    ) -> None:
        self.tools = tools
        self.cache_dir = cache_dir
        self.model_name = model_name
        self.max_turns = max_turns
        self.offline = offline
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.out_cache_path = self.cache_dir / "agent_outputs.json"
        self.trace_cache_path = self.cache_dir / "agent_traces.json"
        self.outputs: dict[str, dict] = (
            json.loads(self.out_cache_path.read_text(encoding="utf-8"))
            if self.out_cache_path.exists()
            else {}
        )
        self.traces: dict[str, dict] = (
            json.loads(self.trace_cache_path.read_text(encoding="utf-8"))
            if self.trace_cache_path.exists()
            else {}
        )
        self._model: genai.GenerativeModel | None = None

    def _get_model(self) -> genai.GenerativeModel:
        if self._model is None:
            load_dotenv(self.cache_dir.parents[1] / ".env")
            api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
            if not api_key:
                raise RuntimeError("Missing GEMINI_API_KEY in .env")
            genai.configure(api_key=api_key)
            self._model = genai.GenerativeModel(
                self.model_name,
                system_instruction=render_prompt("system_agent.j2"),
                tools=[build_tool_declarations()],
                generation_config={"temperature": 0.0},
            )
        return self._model

    def _send_with_retry(self, chat: Any, payload: Any, task: str) -> Any:
        for attempt in range(5):
            try:
                resp = chat.send_message(payload)
                log_usage(self.cache_dir, task, self.model_name, getattr(resp, "usage_metadata", None))
                return resp
            except Exception as exc:
                msg = str(exc).lower()
                if "429" in msg or "quota" in msg or "rate" in msg:
                    wait = 15 * (attempt + 1)
                    print(f"[{task}] Rate limited, sleeping {wait}s...")
                    time.sleep(wait)
                    continue
                raise
        raise RuntimeError(f"Agent call {task} failed after rate-limit retries")

    def run_case(self, case_id: str) -> tuple[dict, dict]:
        if case_id in self.outputs:
            return self.outputs[case_id], self.traces.get(case_id, {"cached": True})

        req = self.tools.reqs_by_id[case_id]
        num = self.tools.num_results[case_id]
        if self.offline:
            fallback = {
                "creative_recommendations": [],
                "comparisons": [],
                "extra_evidence_refs": [],
                "rationale": f"Deterministic allocation leaving ${num['unallocated_budget_usd']} unallocated.",
            }
            return fallback, {"turns": 0, "tool_calls": [], "parallel_turns": 0, "fallback_used": True}

        model = self._get_model()
        chat = model.start_chat(enable_automatic_function_calling=False)
        user_msg = render_prompt("case_user.j2", **req)

        tool_calls_log: list[dict] = []
        parallel_turns = 0
        gate_attempts = 0
        resp = self._send_with_retry(chat, user_msg, f"agent_{case_id}_turn0")

        for turn in range(1, self.max_turns + 1):
            parts = resp.candidates[0].content.parts if resp.candidates else []
            fn_calls = [p.function_call for p in parts if getattr(p, "function_call", None) and p.function_call.name]
            if not fn_calls:
                break
            if len(fn_calls) > 1:
                parallel_turns += 1

            response_parts = []
            for fc in fn_calls:
                name = fc.name
                args = {k: v for k, v in fc.args.items()}
                result = self.tools.dispatch(name, args)
                if name == "submit_campaign_plan":
                    gate_attempts += 1
                tool_calls_log.append({"turn": turn, "tool": name, "accepted": result.get("accepted") if name == "submit_campaign_plan" else None})
                response_parts.append(
                    glm.Part(
                        function_response=glm.FunctionResponse(
                            name=name,
                            response={"result": result},
                        )
                    )
                )

            if case_id in self.tools.accepted_plans:
                break
            if gate_attempts >= 3:
                break
            resp = self._send_with_retry(chat, response_parts, f"agent_{case_id}_turn{turn}")

        if case_id in self.tools.accepted_plans:
            output = self.tools.accepted_plans[case_id]
            fallback_used = False
        else:
            output = {
                "creative_recommendations": [],
                "comparisons": [],
                "extra_evidence_refs": [],
                "rationale": f"Deterministic allocation leaving ${num['unallocated_budget_usd']} unallocated.",
            }
            fallback_used = True

        trace = {
            "turns": len({x["turn"] for x in tool_calls_log}),
            "parallel_turns": parallel_turns,
            "gate_attempts": gate_attempts,
            "tool_calls": tool_calls_log,
            "fallback_used": fallback_used,
        }
        self.outputs[case_id] = output
        self.traces[case_id] = trace
        self.out_cache_path.write_text(json.dumps(self.outputs, indent=2, ensure_ascii=False), encoding="utf-8")
        self.trace_cache_path.write_text(json.dumps(self.traces, indent=2, ensure_ascii=False), encoding="utf-8")
        return output, trace
