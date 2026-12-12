"""Verify output.csv and build clean submission archives (code.zip, chat_transcript.zip)."""

from __future__ import annotations

import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"

REQUIRED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]

EXCLUDE_NAMES = {"__pycache__", "cache", ".venv", "venv", "node_modules", ".env", ".git", ".pytest_cache"}


def validate_output_csv(output_csv: Path, requests_csv: Path) -> None:
    assert output_csv.exists(), f"Missing {output_csv}"
    raw = output_csv.read_bytes()
    assert b"\r\n" not in raw, "output.csv must use LF line endings, not CRLF"

    with requests_csv.open("r", encoding="utf-8") as f:
        expected_ids = [r["case_id"] for r in csv.DictReader(f)]

    with output_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == REQUIRED_COLUMNS, f"Bad header: {reader.fieldnames}"
        rows = list(reader)

    assert len(rows) == len(expected_ids), f"Row count mismatch: {len(rows)} != {len(expected_ids)}"
    got_ids = [r["case_id"] for r in rows]
    assert got_ids == expected_ids, "case_id ordering or set mismatch"

    for row in rows:
        for col in JSON_COLUMNS:
            val = json.loads(row[col])
            assert isinstance(val, list), f"{row['case_id']} {col} must be JSON array"
        float(row["unallocated_budget_usd"])
        assert row["rationale"].strip(), f"{row['case_id']} has empty rationale"
    print(f"output.csv validated: {len(rows)} rows, UTF-8 LF, all JSON arrays valid.")


def build_code_zip() -> Path:
    stage = REPO_ROOT / "submission-stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    def _ignore(directory: str, names: list[str]) -> set[str]:
        ignored = set()
        for n in names:
            if n in EXCLUDE_NAMES or n.endswith(".pyc") or n.endswith(".pyo"):
                ignored.add(n)
            # Exclude temporary checkpoints from code.zip to keep archive lean
            if n == "sample_traces.jsonl":
                ignored.add(n)
        return ignored

    shutil.copytree(CODE_DIR, stage, dirs_exist_ok=True, ignore=_ignore)
    assert (stage / "evaluation" / "evaluation.md").exists(), "Missing evaluation/evaluation.md"
    assert (stage / "evaluation" / "usage_report.md").exists(), "Missing evaluation/usage_report.md"

    zip_path = REPO_ROOT / "code.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(stage))
    shutil.rmtree(stage)
    print(f"Built {zip_path} ({zip_path.stat().st_size:,} bytes)")
    return zip_path


if __name__ == "__main__":
    validate_output_csv(REPO_ROOT / "output.csv", DATASET_DIR / "marketing_requests.csv")
    build_code_zip()
