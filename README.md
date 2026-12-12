# Marketing Campaign Orchestration Agent

This solution combines a Gemini tool-calling agent, multimodal creative inspection, cutoff-aware SQLite evidence retrieval, deterministic plan verification, and an independent local evaluator. If no `GEMINI_API_KEY` is set, the runner uses the included offline solver; that fallback is useful for reproducible checks but is not the same as a Gemini/VLM run.

## Setup

From the repository root (the `dataset/` directory must remain beside `code/`):

```powershell
py -m pip install -r code/requirements.txt
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
py code/main.py --sample --workers 2
py code/main.py --workers 2
```

For a no-API smoke test, run `py code/main.py --sample --offline --workers 2` and then `py code/main.py --offline --workers 2`. Keep credentials out of all submission files. The runner writes `output.csv`, scored traces, an evaluation report, and a token usage report.

## Design

- `db_tools.py` retrieves case scopes, campaign ads, cutoff-visible delivery/outcome/secondary reports, current ad limits, A/B tests, peer references, and video segments from the provided SQLite stores. Metric math and eligible source IDs are exposed as tools.
- `agent.py` instructs Gemini to use those tools, follow `as_of` cutoffs, respect scope/ad/shared caps and secondary-metric limits, distinguish causal from confounded A/B evidence, and cite source IDs. Every candidate plan passes a deterministic verifier, with repair/escalation on constraint failures.
- `media_inspector.py` uses Gemini multimodal analysis of the 88 local creative assets. The catalog is cached so repeat runs do not need to re-inspect assets unless refreshed.
- `offline_solver.py` is a rule-based fallback for environments without an API key. Do not treat an offline run as proof that the Gemini-powered branch executed.
- `evaluation/main.py` independently reconstructs source evidence for each scored request and audits schema, budgets, caps, eligibility, metric constraints, citations, and traces. It is a deterministic audit, not an official score predictor or an LLM judge.

## Reproducibility and costs

The Gemini branch may vary in prose and proposed tests and can incur API costs for the agent, vision inspections, and optional escalation. `usage_tracker.py` records reported token usage and estimated costs. The offline branch makes no model calls. The `evaluation/evaluation.md` and `evaluation/usage_report.md` included in a submission should correspond to the exact run that generated `output.csv`.
