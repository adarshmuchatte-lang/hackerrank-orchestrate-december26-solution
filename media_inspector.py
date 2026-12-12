"""Multimodal Gemini VLM creative inspection for images (.jpg) and videos (.mp4)."""

from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from config import DATASET_DIR, MEDIA_CACHE_PATH, VLM_MODEL, get_gemini_api_key
from usage_tracker import UsageTracker

_IMAGE_PROMPT = """Analyze this marketing ad image carefully for campaign decision-making.
Ad context:
- Ad IDs using this asset: {ad_ids}
- Brand / Campaign: {brands}
- Ad copy: {ad_copies}
- CTA button: {ctas}

Return strict JSON with these exact keys:
- "media_type": "image"
- "summary": concise 2-3 sentence description of the entire image
- "products_and_subjects": list of specific products, SKU variants, colors, packaging, cup/item counts, people, hands, or objects visible
- "on_image_text": list of exact visible text overlays, headlines, prices, offers, badges, disclaimers, or store names
- "visual_cues_and_framing": framing (close-up vs wide, single vs multi-item, UI mockup vs lifestyle), background/setting, and any location/holiday/eligibility cues
- "cta_or_ui_elements": any visible button, QR code, URL, phone UI, or eligibility check
- "creative_observations": notable details that could affect placement eligibility, market fit (e.g. specific city/parlour/SKU), or A/B creative tests
"""

_VIDEO_PROMPT = """Analyze this marketing ad video carefully, frame-by-frame and with audio, for campaign decision-making.
Ad context:
- Ad IDs using this asset: {ad_ids}
- Brand / Campaign: {brands}
- Ad copy: {ad_copies}
- CTA button: {ctas}
- Tracked video segment windows in dataset (if any): {segment_windows}

Return strict JSON with these exact keys:
- "media_type": "video"
- "summary": concise 2-3 sentence overview of the video narrative and opening vs ending
- "timeline": array of objects {{"start": "MM:SS", "end": "MM:SS", "visual": "...", "on_screen_text": "...", "audio_or_vo": "..."}} covering every distinct scene from 00:00 to the end, paying close attention to the exact tracked segment windows if listed
- "opening_hook": exact description of the first 00:00-00:04 opening shot and on-screen text
- "products_and_ui_shown": list of products, SKUs, app screens, selectors, or demos shown and when they appear
- "on_screen_text_all": list of all verbatim text overlays/captions shown in the video
- "spoken_audio_summary": summary of voiceover/dialogue/sound cues
- "creative_observations": details relevant to placement approval, market/SKU accuracy, late demo placement, or follow-up opening/caption edits
"""


def _load_media_groups() -> dict[str, dict[str, Any]]:
    """Group all unique non-empty media_path values from ads.sqlite with segment hints."""
    con_a = sqlite3.connect(f"file:{DATASET_DIR / 'ads.sqlite'}?mode=ro", uri=True)
    con_a.row_factory = sqlite3.Row
    ads = [dict(r) for r in con_a.execute("SELECT * FROM ads WHERE media_path != ''").fetchall()]
    con_a.close()

    con_d = sqlite3.connect(f"file:{DATASET_DIR / 'delivery_report.sqlite'}?mode=ro", uri=True)
    con_d.row_factory = sqlite3.Row
    delivs = [dict(r) for r in con_d.execute("SELECT delivery_id, ad_id FROM delivery_report").fetchall()]
    con_d.close()

    con_v = sqlite3.connect(f"file:{DATASET_DIR / 'video_segment_metrics.sqlite'}?mode=ro", uri=True)
    con_v.row_factory = sqlite3.Row
    vsegs = [dict(r) for r in con_v.execute("SELECT delivery_id, segment_start_ms, segment_end_ms FROM video_segment_metrics").fetchall()]
    con_v.close()

    deliv_to_ad = {d["delivery_id"]: d["ad_id"] for d in delivs}
    ad_segments: dict[str, set[tuple[int, int]]] = {}
    for vs in vsegs:
        aid = deliv_to_ad.get(vs["delivery_id"])
        if aid:
            ad_segments.setdefault(aid, set()).add((vs["segment_start_ms"], vs["segment_end_ms"]))

    groups: dict[str, dict[str, Any]] = {}
    for ad in ads:
        mp = ad["media_path"]
        g = groups.setdefault(
            mp,
            {
                "media_path": mp,
                "ad_ids": [],
                "brands": set(),
                "ad_copies": set(),
                "ctas": set(),
                "segment_windows_ms": set(),
            },
        )
        g["ad_ids"].append(ad["ad_id"])
        g["brands"].add(f"{ad['brand']} ({ad['campaign_id']}, {ad['ad_source']})")
        if ad.get("ad_copy"):
            g["ad_copies"].add(ad["ad_copy"])
        if ad.get("cta"):
            g["ctas"].add(ad["cta"])
        g["segment_windows_ms"].update(ad_segments.get(ad["ad_id"], set()))
    return groups


class MediaInspector:
    """Caches and executes Gemini multimodal VLM inspection on dataset creatives."""

    def __init__(
        self,
        tracker: UsageTracker,
        cache_path: Path = MEDIA_CACHE_PATH,
        model: str = VLM_MODEL,
    ) -> None:
        self.tracker = tracker
        self.cache_path = cache_path
        self.model = model
        self._lock = threading.Lock()
        self._catalog: dict[str, dict[str, Any]] = {}
        self._client: genai.Client | None = None
        if self.cache_path.exists():
            self._catalog = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def _get_client(self) -> genai.Client:
        if self._client is None:
            self._client = genai.Client(api_key=get_gemini_api_key())
        return self._client

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.cache_path.write_text(
                json.dumps(self._catalog, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    def _inspect_single_asset(self, media_path: str, meta: dict[str, Any]) -> dict[str, Any]:
        full_path = DATASET_DIR / media_path
        if not full_path.exists():
            return {"media_path": media_path, "error": f"Missing file: {full_path}"}

        ext = full_path.suffix.lower()
        mime_type = "video/mp4" if ext == ".mp4" else "image/jpeg"
        raw_bytes = full_path.read_bytes()

        seg_str = ", ".join(
            f"{s/1000:.1f}s-{e/1000:.1f}s"
            for s, e in sorted(meta["segment_windows_ms"])
        ) or "none"

        template = _VIDEO_PROMPT if ext == ".mp4" else _IMAGE_PROMPT
        prompt = template.format(
            ad_ids=", ".join(sorted(meta["ad_ids"])),
            brands="; ".join(sorted(meta["brands"])),
            ad_copies=" | ".join(sorted(meta["ad_copies"]))[:1500],
            ctas=", ".join(sorted(meta["ctas"])),
            segment_windows=seg_str,
        )

        client = self._get_client()
        resp = client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        self.tracker.record_response(
            stage="vlm_media_catalog",
            model=self.model,
            case_id=None,
            response=resp,
            extra={"media_path": media_path},
        )
        try:
            parsed = json.loads(resp.text)
        except Exception:
            parsed = {"raw_text": resp.text}
        parsed["media_path"] = media_path
        parsed["ad_ids"] = sorted(meta["ad_ids"])
        return parsed

    def ensure_catalog(self, refresh: bool = False, max_workers: int = 4) -> dict[str, dict[str, Any]]:
        """Inspect all uncached media assets in dataset/media/ with Gemini VLM."""
        groups = _load_media_groups()
        to_process = [
            (mp, meta)
            for mp, meta in sorted(groups.items())
            if refresh or mp not in self._catalog or "error" in self._catalog[mp]
        ]
        if not to_process:
            return self._catalog

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(self._inspect_single_asset, mp, meta): mp
                for mp, meta in to_process
            }
            for fut in as_completed(futs):
                mp = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {"media_path": mp, "error": str(exc)}
                with self._lock:
                    self._catalog[mp] = res
                self._save_cache()
        return self._catalog

    def get_cached_description(self, media_path: str) -> dict[str, Any] | None:
        """Return cached VLM description if available."""
        return self._catalog.get(media_path)

    def inspect_media_for_question(
        self,
        *,
        media_path: str,
        ad_id: str,
        question_focus: str,
        case_id: str,
    ) -> dict[str, Any]:
        """On-demand targeted VLM inspection for a specific creative question."""
        if not media_path:
            return {"ad_id": ad_id, "media_type": "text_only", "detail": "This ad has no image or video asset."}
        full_path = DATASET_DIR / media_path
        if not full_path.exists():
            return {"ad_id": ad_id, "error": f"Media file not found: {media_path}"}

        ext = full_path.suffix.lower()
        mime_type = "video/mp4" if ext == ".mp4" else "image/jpeg"
        raw_bytes = full_path.read_bytes()

        prompt = (
            f"Inspect this creative asset for {ad_id} ({media_path}) to answer this specific verification question:\n"
            f"{question_focus}\n\n"
            "Report only directly observed visual details, exact on-screen text, and exact timestamps (MM:SS) if video. "
            "Return JSON with keys: observed_details (string), exact_text_or_timestamps (list of strings), relevance_note (string)."
        )
        client = self._get_client()
        resp = client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        self.tracker.record_response(
            stage="vlm_ondemand_inspect",
            model=self.model,
            case_id=case_id,
            response=resp,
            extra={"ad_id": ad_id, "media_path": media_path},
        )
        try:
            data = json.loads(resp.text)
        except Exception:
            data = {"observed_details": resp.text}
        data["ad_id"] = ad_id
        data["media_path"] = media_path
        return data
