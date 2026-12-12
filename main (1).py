#!/usr/bin/env python3
"""Independent, source-aware evaluator for the marketing campaign agent.

It validates output structure and request coverage, then independently rebuilds
cutoff-aware evidence and invokes the deterministic hard-constraint verifier
for every case. It also checks the recorded execution trace. It does not claim
an official HackerRank score and deliberately does not call an external LLM.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import db_tools

OUTPUT_COLUMNS = [
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
]
JSON_COLUMNS = [
    "allocations_json", "decision_metrics_json", "creative_recommendations_json",
    "comparisons_json", "evidence_refs_json",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _parse_array(raw: Any, field: str, issues: list[str]) -> list[Any]:
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except Exception as exc:
        issues.append(f"{field}: invalid JSON ({type(exc).__name__})")
        return []
    if not isinstance(value, list):
        issues.append(f"{field}: value must be a JSON array")
        return []
    if any(not isinstance(item, dict) for item in value):
        issues.append(f"{field}: every array item must be an object")
    return value


def _float(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def evaluate_run(
    *, requests_csv: Path, predictions_csv: Path, traces_jsonl: Path,
    output_md: Path, tracker: Any = None, use_llm_judge: bool = False,
    max_workers: int = 1, limit: int | None = None,
) -> dict[str, Any]:
    requests = _read_csv(Path(requests_csv))
    if limit and limit > 0:
        requests = requests[:limit]
    predictions = _read_csv(Path(predictions_csv))
    trace_path = Path(traces_jsonl)
    traces: dict[str, dict[str, Any]] = {}
    if trace_path.exists():
        with trace_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                    if isinstance(item, dict) and item.get("case_id") is not None:
                        traces[str(item["case_id"])] = item
                except json.JSONDecodeError:
                    continue

    issues_global: list[str] = []
    pred_ids = [str(row.get("case_id", "")) for row in predictions]
    expected_ids = [str(row.get("case_id", "")) for row in requests]
    if not predictions or list(predictions[0].keys()) != OUTPUT_COLUMNS:
        issues_global.append("output header/order does not match the required eight-column contract")
    if len(predictions) != len(requests):
        issues_global.append(f"row count mismatch: output={len(predictions)} requests={len(requests)}")
    if pred_ids != expected_ids:
        issues_global.append("output case IDs/order do not exactly match the request CSV")
    if len(set(pred_ids)) != len(pred_ids):
        issues_global.append("duplicate case_id rows detected")
    pred_by_id = {str(r.get("case_id", "")): r for r in predictions}

    verdicts: list[dict[str, Any]] = []
    categories: Counter[str] = Counter()
    for request in requests:
        case_id = str(request.get("case_id", ""))
        row = pred_by_id.get(case_id)
        issues: list[str] = []
        parsed: dict[str, list[Any]] = {}
        if row is None:
            issues.append("missing output row")
        else:
            for field in JSON_COLUMNS:
                parsed[field] = _parse_array(row.get(field, ""), field, issues)
            if not str(row.get("rationale", "")).strip():
                issues.append("rationale is empty")
            unallocated = _float(row.get("unallocated_budget_usd"))
            if unallocated is None or unallocated < -1e-6:
                issues.append("unallocated_budget_usd is invalid or negative")

            # Independent hard-constraint reconstruction from the source SQLite records.
            try:
                bundle = db_tools.get_case_evidence_bundle(request)
                plan = {field: parsed.get(field, []) for field in JSON_COLUMNS}
                plan["unallocated_budget_usd"] = unallocated
                plan["rationale"] = str(row.get("rationale", ""))
                errors = db_tools.verify_plan_deterministically(plan, bundle)
                issues.extend(f"constraint: {e}" for e in errors)
                # Do an explicit independent budget reconciliation check.
                budget = _float(request.get("budget_usd"))
                allocations = parsed.get("allocations_json", [])
                allocated = sum((_float(a.get("allocation_usd")) or 0.0) for a in allocations if isinstance(a, dict))
                if budget is not None and unallocated is not None and abs(allocated + unallocated - budget) > 0.011:
                    issues.append(f"budget reconciliation failed: allocated={allocated:.2f}, unallocated={unallocated:.2f}, budget={budget:.2f}")
            except Exception as exc:
                issues.append(f"source evidence reconstruction failed: {type(exc).__name__}: {exc}")

        trace = traces.get(case_id)
        if trace is None:
            issues.append("missing scored trace for case")
        else:
            for err in trace.get("verification_errors", []) or []:
                issues.append(f"agent verifier: {err}")
            if not isinstance(trace.get("trace_steps", []), list):
                issues.append("trace_steps is not an array")

        verdict = "PASS" if not issues else "WARN"
        categories.update(x.split(":", 1)[0] for x in issues)
        verdicts.append({
            "case_id": case_id, "verdict": verdict,
            "funded_pairs": len(parsed.get("allocations_json", [])),
            "allocated_usd": round(sum((_float(a.get("allocation_usd")) or 0.0) for a in parsed.get("allocations_json", []) if isinstance(a, dict)), 2),
            "unallocated_usd": _float(row.get("unallocated_budget_usd")) if row else None,
            "issues": issues,
            "trace_steps": len(trace.get("trace_steps", [])) if trace and isinstance(trace.get("trace_steps", []), list) else 0,
        })

    passed = sum(v["verdict"] == "PASS" for v in verdicts)
    warned = len(verdicts) - passed
    summary = {
        "requests": len(verdicts), "pass": passed, "warn": warned,
        "aggregate_issues": dict(categories), "global_issues": issues_global,
        "evaluated_with_llm_judge": False,
        "allocations": sum(v["funded_pairs"] for v in verdicts),
    }
    if issues_global:
        summary["global_issues"] = issues_global

    lines = [
        "# Full-run Evaluation Report", "",
        f"Scored requests: **{len(verdicts)}** · PASS: **{passed}** · WARN: **{warned}**", "",
        "## Evaluation method", "",
        "The evaluator parses the exact output schema and request coverage, checks JSON arrays and rationale, reconstructs each case's cutoff-aware evidence from the supplied SQLite records, runs the deterministic eligibility/cap/secondary-metric/evidence-reference verifier, reconciles each budget, and confirms a trace exists for every request.", "",
        "This is a local constraint and evidence-integrity audit, not an official HackerRank score or rank prediction. No separate LLM judge was run by this evaluator.", "",
        "## Per-case verdicts", "",
        "| case_id | Verdict | Funded pairs | Allocated USD | Unallocated USD | Trace steps | Checks / reason |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for v in verdicts:
        reasons = "; ".join(v["issues"]) if v["issues"] else "schema valid; source constraints pass; budget reconciles; trace present"
        reasons = reasons.replace("|", "\\|")
        unalloc = "n/a" if v["unallocated_usd"] is None else f"{v['unallocated_usd']:.2f}"
        lines.append(f"| {v['case_id']} | {v['verdict']} | {v['funded_pairs']} | {v['allocated_usd']:.2f} | {unalloc} | {v['trace_steps']} | {reasons} |")
    lines += ["", "## Summary", "", f"- PASS: {passed}", f"- WARN: {warned}", f"- Global issues: {len(issues_global)}"]
    if issues_global:
        lines += ["", "### Global issues", ""] + [f"- {x}" for x in issues_global]
    if categories:
        lines += ["", "### Issue categories", ""] + [f"- {k}: {n}" for k, n in sorted(categories.items())]
    output_md = Path(output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary_path = output_md.with_name("evaluation_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate an agent CSV and trace")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--trace", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    eval_run = evaluate_run(
        requests_csv=root / "dataset" / "marketing_requests.csv",
        predictions_csv=args.output or root / "output.csv",
        traces_jsonl=args.trace or root / "code" / "traces" / "scored_traces.jsonl",
        output_md=root / "code" / "evaluation" / "evaluation.md",
    )
    print(json.dumps(eval_run, indent=2))
