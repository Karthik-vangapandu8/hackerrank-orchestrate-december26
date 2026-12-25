"""Gemini Vision/Video extraction for media/ (.jpg and .mp4) with Pydantic + caching."""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import google.generativeai as genai
from PIL import Image
from pydantic import BaseModel


DEFAULT_MODEL = "gemini-3.5-flash-lite"
REASONING_MODEL = "gemini-3.5-flash-lite"
_LOCK = threading.Lock()


class MediaSummary(BaseModel):
    media_path: str
    media_type: str
    visual_summary: str
    on_screen_text: str
    opening_scene: str
    key_timestamps: list[str]
    cta_shown: str


MEDIA_PROMPT = """Inspect this ad creative (image or video) and transcribe ONLY what is visibly/audibly present.
Return strict JSON matching this schema:
{
  "media_path": string,
  "media_type": "image" or "video",
  "visual_summary": short factual description of scenes/subjects/product,
  "on_screen_text": exact on-screen text or headline visible,
  "opening_scene": what appears in the first 0-3 seconds (or main focal point for an image),
  "key_timestamps": list of "MM:SS-MM:SS: what happens" strings for videos (empty [] for images),
  "cta_shown": exact call-to-action visible or ""
}
Never invent details or timestamps not present in the media.
"""


def init_gemini(env_path: Path, json_mode: bool = True, model_name: str = DEFAULT_MODEL) -> genai.GenerativeModel:
    load_dotenv(env_path)
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(f"Missing GEMINI_API_KEY in {env_path}")
    genai.configure(api_key=api_key)
    cfg: dict[str, Any] = {"temperature": 0.0}
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    return genai.GenerativeModel(model_name, generation_config=cfg)


def log_usage(cache_dir: Path, task: str, model_name: str, usage_meta: Any) -> None:
    with _LOCK:
        cache_dir.mkdir(parents=True, exist_ok=True)
        log_path = cache_dir / "usage_log.json"
        entries = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
        entries.append({
            "task": task,
            "model": model_name,
            "input_tokens": int(getattr(usage_meta, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(usage_meta, "candidates_token_count", 0) or 0),
        })
        log_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def call_with_retry(model: genai.GenerativeModel, contents: Any, cache_dir: Path, task: str, pace_sec: float = 0.0) -> dict:
    model_name = getattr(model, "model_name", DEFAULT_MODEL).replace("models/", "")
    decoder = json.JSONDecoder()
    for attempt in range(5):
        try:
            resp = model.generate_content(contents)
            log_usage(cache_dir, task, model_name, getattr(resp, "usage_metadata", None))
            if pace_sec > 0:
                time.sleep(pace_sec)
            text = (resp.text or "").strip()
            if text.startswith("```"):
                text = text.strip("`").removeprefix("json").strip()
            obj, _ = decoder.raw_decode(text)
            return obj
        except json.JSONDecodeError:
            if attempt < 4:
                time.sleep(2)
                continue
            raise
        except Exception as exc:
            msg = str(exc).lower()
            if "429" in msg or "quota" in msg or "rate" in msg:
                wait = 15 * (attempt + 1)
                print(f"[{task}] Rate limited, sleeping {wait}s...")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"Failed {task} after retries")


def transcribe_media(
    media_paths: list[str],
    dataset_dir: Path,
    cache_dir: Path,
    offline: bool = False,
) -> dict[str, dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "media.json"
    cached: dict[str, dict] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    unique_paths = sorted({p for p in media_paths if p})
    missing = [p for p in unique_paths if p not in cached]
    if not missing or offline:
        return cached

    model = init_gemini(cache_dir.parents[1] / ".env")

    def process_one(rel: str) -> tuple[str, dict] | None:
        full_path = dataset_dir / rel
        if not full_path.exists():
            return None
        suffix = full_path.suffix.lower()
        prompt = f"{MEDIA_PROMPT}\nmedia_path: {rel}"
        if suffix in (".jpg", ".jpeg", ".png", ".webp"):
            with Image.open(full_path) as img:
                raw = call_with_retry(model, [prompt, img], cache_dir, f"media_{full_path.name}")
        elif suffix == ".mp4":
            video_part = {"mime_type": "video/mp4", "data": full_path.read_bytes()}
            raw = call_with_retry(model, [prompt, video_part], cache_dir, f"media_{full_path.name}")
        else:
            return None
        return rel, MediaSummary.model_validate(raw).model_dump()

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(process_one, rel) for rel in missing]
        for fut in as_completed(futures):
            res = fut.result()
            if res:
                rel, val = res
                with _LOCK:
                    cached[rel] = val
                    cache_path.write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")
    return cached
