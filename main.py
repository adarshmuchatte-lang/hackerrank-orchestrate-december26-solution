"""Main entry point to run VLM media inspection, the Gemini campaign agent, and evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import os

import db_tools
from config import (
    CHECKPOINT_PATH,
    DATASET_DIR,
    DEFAULT_AGENT_MODEL,
    DEFAULT_OUTPUT_PATH,
    EVAL_DIR,
    PRO_AGENT_MODEL,
    SAMPLE_CHECKPOINT_PATH,
    SAMPLE_OUTPUT_PRED_PATH,
    SAMPLE_TRACES_PATH,
    SCORED_TRACES_PATH,
)
from evaluation.main import evaluate_run
from offline_solver import solve_case_offline
from usage_tracker import UsageTracker

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _format_number(val: float | int) -> str:
    if isinstance(val, int):
        return str(val)
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return str(round(val, 2))


def _plan_to_csv_row(case_id: str, plan: dict[str, Any]) -> dict[str, str]:
    unalloc = db_tools._parse_float(plan.get("unallocated_budget_usd"))
    if unalloc is None:
        unalloc = 0.0
    return {
        "case_id": case_id,
        "allocations_json": json.dumps(plan.get("allocations_json", []), separators=(",", ":"), ensure_ascii=False),
        "unallocated_budget_usd": _format_number(unalloc),
        "decision_metrics_json": json.dumps(plan.get("decision_metrics_json", []), separators=(",", ":"), ensure_ascii=False),
        "creative_recommendations_json": json.dumps(plan.get("creative_recommendations_json", []), separators=(",", ":"), ensure_ascii=False),
        "comparisons_json": json.dumps(plan.get("comparisons_json", []), separators=(",", ":"), ensure_ascii=False),
        "evidence_refs_json": json.dumps(plan.get("evidence_refs_json", []), separators=(",", ":"), ensure_ascii=False),
        "rationale": str(plan.get("rationale", "")).replace("\r", " ").replace("\n", " ").strip(),
    }


def _compare_against_sample(predictions_csv: Path, ground_truth_csv: Path) -> None:
    with predictions_csv.open("r", encoding="utf-8") as f:
        preds = {r["case_id"]: r for r in csv.DictReader(f)}
    with ground_truth_csv.open("r", encoding="utf-8") as f:
        gt = {r["case_id"]: r for r in csv.DictReader(f)}

    exact_alloc = 0
    exact_unalloc = 0
    for cid, expected in gt.items():
        got = preds.get(cid)
        if not got:
            continue
        exp_a = sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
            for a in json.loads(expected["allocations_json"])
        )
        got_a = sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
            for a in json.loads(got["allocations_json"])
        )
        if exp_a == got_a:
            exact_alloc += 1
        else:
            print(f"  [SAMPLE DIFF] {cid}: expected={exp_a}, got={got_a}")
        if abs(float(expected["unallocated_budget_usd"]) - float(got["unallocated_budget_usd"])) < 1e-4:
            exact_unalloc += 1

    print(f"Sample Accuracy ({len(gt)} cases): exact_allocations={exact_alloc}/{len(gt)}, exact_unallocated={exact_unalloc}/{len(gt)}")


def run_pipeline(args: argparse.Namespace) -> None:
    is_sample = args.sample
    requests_path = DATASET_DIR / ("sample_marketing_requests.csv" if is_sample else "marketing_requests.csv")
    output_csv_path = SAMPLE_OUTPUT_PRED_PATH if is_sample else Path(args.output)
    checkpoint_path = SAMPLE_CHECKPOINT_PATH if is_sample else CHECKPOINT_PATH
    traces_path = SAMPLE_TRACES_PATH if is_sample else SCORED_TRACES_PATH

    tracker = UsageTracker()
    if args.resume and checkpoint_path.exists():
        tracker.load_existing()
    else:
        tracker.reset()
        if checkpoint_path.exists():
            checkpoint_path.unlink()
        if traces_path.exists():
            traces_path.unlink()

    with requests_path.open("r", encoding="utf-8") as f:
        requests = list(csv.DictReader(f))
    if args.limit:
        requests = requests[: args.limit]

    offline_mode = args.offline or not os.environ.get("GEMINI_API_KEY", "").strip()
    if offline_mode:
        print("Running in OFFLINE deterministic tool-orchestration mode (no GEMINI_API_KEY set).")
        agent = None
    else:
        # Import the external Gemini SDK only for online runs so the offline
        # solver remains usable in clean environments without API dependencies.
        from agent import MarketingAgent
        from media_inspector import MediaInspector
        # Step 1: Multimodal VLM media inspection cache
        media_inspector = MediaInspector(tracker=tracker)
        print("Ensuring VLM media catalog (60 images + 28 videos)...")
        media_inspector.ensure_catalog(refresh=args.refresh_media, max_workers=min(4, args.workers))
        agent = MarketingAgent(
            tracker=tracker,
            media_inspector=media_inspector,
            default_model=args.model,
            pro_model=args.pro_model,
            enable_pro_escalation=not args.no_pro_escalation,
        )

    # Load existing checkpoint if resuming
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and checkpoint_path.exists():
        with checkpoint_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    completed[item["case_id"]] = item
        print(f"Resumed {len(completed)} completed cases from checkpoint.")

    pending_reqs = [r for r in requests if r["case_id"] not in completed]
    mode_label = "offline solver" if offline_mode else "Gemini agent"
    print(f"Running {mode_label} on {len(pending_reqs)}/{len(requests)} requests (workers={args.workers})...")

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    io_lock = threading.Lock()
    done_count = len(completed)

    def _process(req: dict[str, Any]) -> dict[str, Any]:
        if offline_mode or agent is None:
            return solve_case_offline(req)
        return agent.solve_case(req)

    if pending_reqs:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_process, req): req["case_id"] for req in pending_reqs}
            for fut in as_completed(futs):
                cid = futs[fut]
                result = fut.result()
                with io_lock:
                    completed[cid] = result
                    done_count += 1
                    with checkpoint_path.open("a", encoding="utf-8", newline="\n") as cf:
                        cf.write(json.dumps(result, ensure_ascii=False) + "\n")
                    with traces_path.open("a", encoding="utf-8", newline="\n") as tf:
                        tf.write(
                            json.dumps(
                                {
                                    "case_id": result["case_id"],
                                    "model_used": result["model_used"],
                                    "verification_errors": result["verification_errors"],
                                    "trace_steps": result["trace_steps"],
                                    "plan": result["plan"],
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    if done_count % 10 == 0 or done_count == len(requests):
                        errs = len(result["verification_errors"])
                        print(f"  Progress: {done_count}/{len(requests)} (last={cid}, model={result['model_used']}, verify_errs={errs})")

    # Write output CSV in exact request order with UTF-8 LF line endings
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with output_csv_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for req in requests:
            res = completed[req["case_id"]]
            writer.writerow(_plan_to_csv_row(req["case_id"], res["plan"]))

    print(f"Wrote {len(requests)} rows to {output_csv_path}")

    if is_sample:
        _compare_against_sample(output_csv_path, DATASET_DIR / "sample_output.csv")

    if not args.skip_eval and not is_sample:
        print("Running whole-agent evaluator -> code/evaluation/evaluation.md ...")
        eval_summary = evaluate_run(
            requests_csv=requests_path,
            predictions_csv=output_csv_path,
            traces_jsonl=traces_path,
            output_md=EVAL_DIR / "evaluation.md",
            tracker=tracker,
            use_llm_judge=(not args.no_llm_judge) and (not offline_mode),
            max_workers=args.workers,
            limit=args.limit,
        )
        print("Evaluator summary:", eval_summary)

    if not is_sample:
        usage_md = EVAL_DIR / "usage_report.md"
        tracker.write_markdown_report(usage_md, num_requests=len(requests))
        print(f"Wrote token usage report to {usage_md}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate Marketing Agent.")
    parser.add_argument("--sample", action="store_true", help="Run on the 37 sample requests and check accuracy.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N requests.")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent worker threads.")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if present.")
    parser.add_argument("--refresh-media", action="store_true", help="Re-run Gemini VLM on all 88 media files.")
    parser.add_argument("--model", type=str, default=DEFAULT_AGENT_MODEL, help="Primary Gemini agent model.")
    parser.add_argument("--pro-model", type=str, default=PRO_AGENT_MODEL, help="Escalation model on verification failure.")
    parser.add_argument("--no-pro-escalation", action="store_true", help="Disable escalation to Pro model.")
    parser.add_argument("--offline", action="store_true", help="Run offline deterministic solver without Gemini API.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip evaluator pass.")
    parser.add_argument("--no-llm-judge", action="store_true", help="Run deterministic evaluator only.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output CSV path.")
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
