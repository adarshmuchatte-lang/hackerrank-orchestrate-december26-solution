"""Configuration, paths, model defaults, and pricing metadata."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
MEDIA_DIR = DATASET_DIR / "media"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"

CACHE_DIR = CODE_DIR / "cache"
TRACES_DIR = CODE_DIR / "traces"
EVAL_DIR = CODE_DIR / "evaluation"

MEDIA_CACHE_PATH = CACHE_DIR / "media_catalog.json"
SCORED_TRACES_PATH = TRACES_DIR / "scored_traces.jsonl"
SAMPLE_TRACES_PATH = TRACES_DIR / "sample_traces.jsonl"
USAGE_EVENTS_PATH = TRACES_DIR / "usage_events.jsonl"
CHECKPOINT_PATH = CACHE_DIR / "scored_checkpoint.jsonl"
SAMPLE_CHECKPOINT_PATH = CACHE_DIR / "sample_checkpoint.jsonl"

DEFAULT_OUTPUT_PATH = REPO_ROOT / "output.csv"
SAMPLE_OUTPUT_PRED_PATH = CACHE_DIR / "sample_predictions.csv"

# Load .env from repo root or code/ without overriding explicit shell env vars.
load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(CODE_DIR / ".env", override=False)

DEFAULT_AGENT_MODEL = os.environ.get("GEMINI_AGENT_MODEL", "gemini-2.5-flash")
PRO_AGENT_MODEL = os.environ.get("GEMINI_PRO_MODEL", "gemini-2.5-pro")
VLM_MODEL = os.environ.get("GEMINI_VLM_MODEL", "gemini-2.5-flash")
EVAL_MODEL = os.environ.get("GEMINI_EVAL_MODEL", "gemini-2.5-flash")

# Standard published Gemini API rates (USD per 1M tokens) for cost estimation.
MODEL_PRICING_USD_PER_1M: dict[str, dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50, "cached_input": 0.03},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40, "cached_input": 0.01},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00, "cached_input": 0.125},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40, "cached_input": 0.025},
}


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY from environment or raise a clear setup error."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Set it in your environment or in "
            f"{REPO_ROOT / '.env'} (excluded from submission archives)."
        )
    return key


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> float:
    """Estimate USD cost for a single Gemini API call."""
    rates = MODEL_PRICING_USD_PER_1M.get(
        model, MODEL_PRICING_USD_PER_1M["gemini-2.5-flash"]
    )
    billable_uncached = max(0, input_tokens - cached_tokens)
    cost = (
        (billable_uncached / 1_000_000.0) * rates["input"]
        + (cached_tokens / 1_000_000.0) * rates["cached_input"]
        + (output_tokens / 1_000_000.0) * rates["output"]
    )
    return cost
