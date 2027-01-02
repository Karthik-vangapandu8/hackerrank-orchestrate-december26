"""Multimodal creative transcription and caching for `.jpg` and `.mp4` assets.

Transcribes each creative asset once using `gemini-3.5-flash-lite` with inline
bytes (`image/jpeg` or `video/mp4`, never `upload_file`), validates the JSON
output with Pydantic, caches results in `code/.cache/media.json`, and logs
token usage to `code/.cache/usage_log.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from usage_tracker import DEFAULT_USAGE_LOG, log_usage, parse_retry_delay, wait_for_rate_limit

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MEDIA_CACHE = Path("code/.cache/media.json")

_CACHE_LOCK = threading.Lock()


class VideoScene(BaseModel):
    start_sec: str = Field(..., description="Timestamp start in MM:SS format, e.g. '00:00'")
    end_sec: str = Field(..., description="Timestamp end in MM:SS format, e.g. '00:03'")
    visual: str = Field(..., description="Concrete visual description of what appears on screen")
    on_screen_text: list[str] = Field(default_factory=list, description="Exact visible captions/overlays")
    audio_or_voiceover: str = Field(default="", description="Spoken dialogue or notable audio cue")
    product_demo_visible: bool = Field(default=False)
    cta_visible: bool = Field(default=False)


class MediaTranscript(BaseModel):
    media_path: str
    media_type: Literal["image", "video"]
    summary: str = Field(..., description="Concise factual summary of the creative")
    detected_language: str = Field(..., description="Primary language of text/audio, e.g. 'en', 'ko', 'te'")
    on_screen_text: list[str] = Field(default_factory=list, description="All prominent text lines shown")
    visual_elements: list[str] = Field(default_factory=list, description="Key objects, people, settings, UI shots")
    opening_hook: str = Field(..., description="What viewers see first (first 0-3s for video or focal point for image)")
    cta_detail: str = Field(default="", description="Visible CTA button/text or closing offer")
    potential_issues: list[str] = Field(
        default_factory=list,
        description="Any mismatches, late product demos, unclear offers, or market/language issues",
    )
    scenes: list[VideoScene] = Field(default_factory=list, description="Second-by-second scene log for videos")


MEDIA_PROMPT = """Analyze this marketing ad creative objectively and return ONLY valid JSON matching the schema.
Be exact about:
1. All visible on-screen text (copy verbatim).
2. Detected language of any text or voiceover.
3. For videos: break the entire video into sequential scenes with exact MM:SS timestamps measured from 00:00 of the video, noting when the product demo, phone/app UI, offer, or CTA first appears.
4. For images: leave `scenes` as `[]` and describe the focal visual, background, product, offer, and CTA.
5. Note any creative issues (e.g. product demo shown late, wrong city/market name, language mismatch, tiny/unclear offer).
"""


def _load_cache(cache_path: Path = DEFAULT_MEDIA_CACHE) -> dict[str, dict]:
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_cache_entry(media_path: str, transcript: MediaTranscript, cache_path: Path = DEFAULT_MEDIA_CACHE) -> None:
    with _CACHE_LOCK:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache = _load_cache(cache_path)
        cache[media_path] = transcript.model_dump()
        tmp = cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cache_path)


def get_cached_transcript(media_path: str, cache_path: Path = DEFAULT_MEDIA_CACHE) -> MediaTranscript | None:
    cache = _load_cache(cache_path)
    raw = cache.get(media_path)
    if raw is None:
        return None
    return MediaTranscript.model_validate(raw)


def _get_genai_client():
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add GEMINI_API_KEY=... to .env at the repository root.")
    from google import genai
    from google.genai import types

    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90_000))


def transcribe_media(
    media_path: str,
    dataset_dir: Path = Path("dataset"),
    *,
    model: str = DEFAULT_MODEL,
    cache_path: Path = DEFAULT_MEDIA_CACHE,
    usage_log_path: Path = DEFAULT_USAGE_LOG,
    force: bool = False,
    max_retries: int = 5,
) -> MediaTranscript:
    """Transcribe a single `.jpg` or `.mp4` creative (inline bytes) and cache it."""
    if not force:
        cached = get_cached_transcript(media_path, cache_path)
        if cached is not None:
            return cached

    full_path = dataset_dir / media_path
    if not full_path.exists():
        raise FileNotFoundError(f"Media file not found: {full_path}")

    ext = full_path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        mime_type = "image/jpeg"
        media_type: Literal["image", "video"] = "image"
    elif ext == ".mp4":
        mime_type = "video/mp4"
        media_type = "video"
    else:
        raise ValueError(f"Unsupported media extension: {ext}")

    raw_bytes = full_path.read_bytes()
    client = _get_genai_client()
    from google.genai import types

    last_err: Exception | None = None
    for attempt in range(max_retries):
        wait_for_rate_limit()
        t0 = time.monotonic()
        try:
            response = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
                    f"media_path: {media_path}\nmedia_type: {media_type}\n\n{MEDIA_PROMPT}",
                ],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=MediaTranscript,
                ),
            )
            latency_ms = int((time.monotonic() - t0) * 1000)
            usage = getattr(response, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            cached_tok = int(getattr(usage, "cached_content_token_count", 0) or 0)
            log_usage(
                stage="media_transcription",
                model=model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_tokens=cached_tok,
                subject_id=media_path,
                latency_ms=latency_ms,
                log_path=usage_log_path,
            )

            parsed = MediaTranscript.model_validate_json(response.text)
            # Ensure canonical media_path and media_type
            parsed = parsed.model_copy(update={"media_path": media_path, "media_type": media_type})
            _save_cache_entry(media_path, parsed, cache_path)
            return parsed
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                fallback_s = min(45.0, (2.0 ** (attempt + 1)) + random.uniform(0.2, 1.2))
                time.sleep(parse_retry_delay(exc, fallback_s))

    raise RuntimeError(f"Failed to transcribe {media_path} after {max_retries} attempts: {last_err}")


def discover_all_media(dataset_dir: Path = Path("dataset")) -> list[str]:
    media_root = dataset_dir / "media"
    paths: list[str] = []
    for p in sorted(media_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".mp4"):
            paths.append(p.relative_to(dataset_dir).as_posix())
    return paths


def transcribe_all_media(
    dataset_dir: Path = Path("dataset"),
    *,
    model: str = DEFAULT_MODEL,
    cache_path: Path = DEFAULT_MEDIA_CACHE,
    usage_log_path: Path = DEFAULT_USAGE_LOG,
    max_workers: int = 4,
    force: bool = False,
) -> dict[str, MediaTranscript]:
    media_paths = discover_all_media(dataset_dir)
    results: dict[str, MediaTranscript] = {}
    to_run: list[str] = []
    for mp in media_paths:
        if not force:
            cached = get_cached_transcript(mp, cache_path)
            if cached is not None:
                results[mp] = cached
                continue
        to_run.append(mp)

    if not to_run:
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                transcribe_media,
                mp,
                dataset_dir,
                model=model,
                cache_path=cache_path,
                usage_log_path=usage_log_path,
                force=force,
            ): mp
            for mp in to_run
        }
        for fut in as_completed(futs):
            mp = futs[fut]
            results[mp] = fut.result()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe and cache marketing creative media.")
    parser.add_argument("--all", action="store_true", help="Transcribe all 88 media files")
    parser.add_argument("--media-path", type=str, default=None, help="Single media path relative to dataset/")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.media_path:
        tr = transcribe_media(args.media_path, args.dataset_dir, model=args.model, force=args.force)
        print(tr.model_dump_json(indent=2))
    elif args.all:
        res = transcribe_all_media(args.dataset_dir, model=args.model, max_workers=args.workers, force=args.force)
        print(f"Transcribed/cached {len(res)} media files -> {DEFAULT_MEDIA_CACHE}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
