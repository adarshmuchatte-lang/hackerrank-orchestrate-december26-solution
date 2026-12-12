"""Thread-safe Gemini token and cost tracker plus usage_report.md generator."""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import MODEL_PRICING_USD_PER_1M, USAGE_EVENTS_PATH, estimate_cost_usd


class UsageTracker:
    """Tracks model calls, token counts, and estimated costs across pipeline stages."""

    def __init__(self, log_path: Path = USAGE_EVENTS_PATH) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Clear in-memory and on-disk events for a fresh scored run."""
        with self._lock:
            self._events = []
            if self.log_path.exists():
                self.log_path.unlink()

    def load_existing(self) -> None:
        """Load prior events from disk when resuming an interrupted run."""
        with self._lock:
            self._events = []
            if not self.log_path.exists():
                return
            with self.log_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self._events.append(json.loads(line))

    def record_response(
        self,
        *,
        stage: str,
        model: str,
        case_id: str | None,
        response: Any,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Extract usage_metadata from a google-genai response and persist it."""
        meta = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(meta, "prompt_token_count", 0) or 0)
        candidates_tokens = int(getattr(meta, "candidates_token_count", 0) or 0)
        thoughts_tokens = int(getattr(meta, "thoughts_token_count", 0) or 0)
        cached_tokens = int(getattr(meta, "cached_content_token_count", 0) or 0)
        output_tokens = candidates_tokens + thoughts_tokens
        total_tokens = int(getattr(meta, "total_token_count", 0) or (input_tokens + output_tokens))
        cost_usd = estimate_cost_usd(model, input_tokens, output_tokens, cached_tokens)

        event = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "provider": "Google Gemini API",
            "stage": stage,
            "model": model,
            "case_id": case_id,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "candidates_tokens": candidates_tokens,
            "thoughts_tokens": thoughts_tokens,
            "cached_tokens": cached_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": round(cost_usd, 8),
        }
        if extra:
            event["extra"] = extra

        with self._lock:
            self._events.append(event)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def summarize(self, num_requests: int) -> dict[str, Any]:
        """Aggregate per-model, per-stage, and overall token/cost metrics."""
        with self._lock:
            events = list(self._events)

        by_model: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "thoughts_tokens": 0,
                "cached_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            }
        )
        by_stage: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
            }
        )

        total_calls = 0
        total_in = 0
        total_out = 0
        total_tok = 0
        total_cost = 0.0

        for ev in events:
            m = ev["model"]
            st = ev["stage"]
            in_t = ev["input_tokens"]
            out_t = ev["output_tokens"]
            tot_t = ev["total_tokens"]
            c_usd = ev["estimated_cost_usd"]

            total_calls += 1
            total_in += in_t
            total_out += out_t
            total_tok += tot_t
            total_cost += c_usd

            bm = by_model[m]
            bm["calls"] += 1
            bm["input_tokens"] += in_t
            bm["output_tokens"] += out_t
            bm["thoughts_tokens"] += ev.get("thoughts_tokens", 0)
            bm["cached_tokens"] += ev.get("cached_tokens", 0)
            bm["total_tokens"] += tot_t
            bm["cost_usd"] += c_usd

            bs = by_stage[st]
            bs["calls"] += 1
            bs["input_tokens"] += in_t
            bs["output_tokens"] += out_t
            bs["total_tokens"] += tot_t
            bs["cost_usd"] += c_usd

        denom = max(1, num_requests)
        return {
            "num_requests": num_requests,
            "total_calls": total_calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tok,
            "avg_tokens_per_request": total_tok / denom,
            "estimated_total_cost_usd": total_cost,
            "estimated_cost_per_request_usd": total_cost / denom,
            "by_model": dict(by_model),
            "by_stage": dict(by_stage),
        }

    def write_markdown_report(self, output_path: Path, num_requests: int) -> None:
        """Write evaluation/usage_report.md with per-model and overall breakdowns."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        s = self.summarize(num_requests)

        lines = [
            "# Token Usage and Cost Analysis",
            "",
            f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
            "- **Model Provider:** Google Gemini API (`google-genai`)" + (" *(offline deterministic mode — no API calls made)*" if s["total_calls"] == 0 else ""),
            f"- **Scored Requests in Run:** {s['num_requests']}",
            f"- **Total Model Calls:** {s['total_calls']}",
            f"- **Total Input Tokens:** {s['total_input_tokens']:,}",
            f"- **Total Output Tokens (incl. reasoning):** {s['total_output_tokens']:,}",
            f"- **Total Tokens:** {s['total_tokens']:,}",
            f"- **Average Tokens per Request:** {s['avg_tokens_per_request']:,.2f}",
            f"- **Estimated Total Cost (USD):** ${s['estimated_total_cost_usd']:.4f}",
            f"- **Estimated Cost per Request (USD):** ${s['estimated_cost_per_request_usd']:.6f}",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Cached Tokens | Total Tokens | Avg Tokens/Req | Est. Cost (USD) | Est. Cost/Req (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]

        denom = max(1, s["num_requests"])
        if not s["by_model"]:
            lines.append(
                f"| None (Offline) | `offline-deterministic-tools` | 0 | 0 | 0 | 0 | 0 | 0.00 | $0.0000 | $0.000000 |"
            )
        for model, d in sorted(s["by_model"].items()):
            lines.append(
                f"| Google Gemini API | `{model}` | {d['calls']:,} | {d['input_tokens']:,} | "
                f"{d['output_tokens']:,} | {d['cached_tokens']:,} | {d['total_tokens']:,} | "
                f"{d['total_tokens'] / denom:,.2f} | ${d['cost_usd']:.4f} | ${d['cost_usd'] / denom:.6f} |"
            )

        lines.extend(
            [
                "",
                "## Per-Stage Breakdown",
                "",
                "| Pipeline Stage | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for stage, d in sorted(s["by_stage"].items()):
            lines.append(
                f"| `{stage}` | {d['calls']:,} | {d['input_tokens']:,} | "
                f"{d['output_tokens']:,} | {d['total_tokens']:,} | ${d['cost_usd']:.4f} |"
            )

        lines.extend(
            [
                "",
                "## Pricing Assumptions (USD per 1M tokens)",
                "",
                "| Model | Input | Cached Input | Output |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for model, rates in sorted(MODEL_PRICING_USD_PER_1M.items()):
            lines.append(
                f"| `{model}` | ${rates['input']:.3f} | ${rates['cached_input']:.3f} | ${rates['output']:.3f} |"
            )
        lines.append("")

        with output_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines))
