"""Gemini tool-calling marketing decision agent with deterministic verification & repair."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from google import genai
from google.genai import types

import db_tools
from config import DEFAULT_AGENT_MODEL, PRO_AGENT_MODEL, get_gemini_api_key
from media_inspector import MediaInspector
from usage_tracker import UsageTracker

SYSTEM_INSTRUCTION = """You are a senior marketing analytics & media allocation agent.
Your job is to inspect all evidence available ON OR BEFORE `as_of`, answer the client's specific request, and output a strictly grounded campaign plan in JSON.

CRITICAL RULES:
1. CUTOFF DISCIPLINE (`as_of`):
   - Only use reports (`reported_on <= as_of`), deliveries (`delivery_date <= as_of`), A/B tests (`reported_on <= as_of`), and ad limits (`reported_on <= as_of` AND `effective_on <= as_of`).
   - Treat `pending` (`null`) primary or secondary reports as NOT settled; NEVER fund a placement whose required primary outcome or secondary limit metric is pending or unavailable at `as_of`.
   - Upcoming limits (`effective_on > as_of`) are NOT active today, though you may mention them in rationale if relevant.

2. ELIGIBILITY, CAPS, AND SPECIAL CONSTRAINTS:
   - Only fund `ad_source == "campaign"` ads (never `"peer"` ads) in `eligible == 1` scopes.
   - Respect `scope.max_spend_usd`, active `ad_limit.max_spend_usd`, and any `remaining_capacity` or `shared cap` described in the request/limit reason effective by `as_of`.
   - When the request asks for a single **indivisible block** or **full-budget reservation** ("Book at most one complete block at its signed amount. No partial blocks", or "full-budget alternatives"):
     * Check `ad_limit.reason` for the signed reservation/block quote, contribution per qualifying order, or setup fees.
     * Follow the exact projection formula stated in the request (e.g. `floor(reservation_price * historical_outcomes / historical_spend)`), check the settled historical secondary rate, and if `net_value <= 0` when positive net value is required (or no option qualifies), leave budget unallocated (`[]`).
   - When the request says "Require at least N confirmed outcomes before funding an unproven option", do not fund any ad/scope whose confirmed qualifying outcomes < N.
   - `unallocated_budget_usd` MUST equal `budget_usd - sum(allocation_usd)` from `allocations_json` (proposed future tests do NOT count as rollout allocations).
   - If the request budget is 0 (or no eligible ad passes constraints), `allocations_json` must be `[]` and `unallocated_budget_usd` equals `budget_usd`.

3. OBJECTIVE RANKING:
   - `cost_per_outcome`: prefer lowest confirmed `spend_usd / qualifying_outcomes` among qualifying placements.
   - `max_confirmed_outcomes`: prefer highest outcomes per dollar (`qualifying_outcomes / spend_usd`) among qualifying placements.
   - `net_value`: compute `qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd` (or per signed terms in request/limits). Rank across markets by net value per dollar of spend (`net_value / spend_usd`).

4. CREATIVE, MULTIMODAL & PLACEMENT REVIEWS:
   - Inspect ad copy, CTA, language vs audience language, AND the VLM image/video descriptions & `video_segment_metrics`.
   - When the request involves placement approval, creative framing, SKU/market mismatch, or video timestamps, cite exact timestamps (`MM:SS-MM:SS`), image details, or lines of copy in `creative_recommendations_json` and `evidence_refs_json`.
   - Call `inspect_media_deeply` if you need a finer visual/timestamp check on any image or video.

5. A/B COMPARISONS & PROPOSED TESTS:
   - For completed A/B tests (`ab_tests`), ALWAYS inspect `assignment_method`, `changed_element`, and `held_fixed`.
   - Pool multi-delivery arms ONLY when `assignment_method` confirms valid disjoint/distinct assignment; if audience expansion, overlapping CRM IDs, or unlinked replay accounts confounded a refill delivery, report that and do NOT pool confounded deliveries!
   - Credit a specific creative element ONLY when the comparison isolates it; if multiple variables changed (e.g., flavor + cup count), state what the test actually varied and propose a clean controlled follow-up test.
   - For peer benchmarks (`ad_source == "peer"` or `reference_deliveries`), check `measurement_definition`, audience, market, and bundled incentives before accepting or rejecting the benchmark.
   - For proposed tests (`status: "proposed"`), include `arms`, `varied`, `held_fixed`, `decision_rule`, and whenever the request/limit gives test prices or deadlines, include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` (when a deadline is stated).

6. STRICT JSON OUTPUT CONTRACT:
   Return a single JSON object with these exact 7 keys:
   - `allocations_json`: list of `{"ad_variant_id": "...", "scope": {"scope_id": "..."}, "allocation_usd": <number>}`
   - `unallocated_budget_usd`: number (`budget_usd - sum(allocations)`)
   - `decision_metrics_json`: list of objects for every relevant (ad, scope) evaluated, each with:
     `ad_variant_id`, `scope: {"scope_id": "..."}`, `spend_usd`, `qualifying_outcomes`,
     `primary: {"name": ..., "value": <number|null>, "unit": "USD"|"count", "status": "confirmed"|"pending"|"unavailable"|"partial_window"|"projected"}`,
     `secondary: {"name": ..., "value": <number|null>, "unit": "percent", "status": ..., "operator": "<="|">=", "limit": <number>, "meets_limit": <true|false|null>}`
   - `creative_recommendations_json`: list of objects (`ad_variant_id` or `null`, `element`, `proposed_change`, and optional `reference`, `reason`, `source_id`), or `[]` if none requested/needed
   - `comparisons_json`: list of analyzed/proposed test objects (with `status`: `"analyzed"` or `"proposed"`, `comparison_id`, `arms`, `varied`, `held_fixed`, `finding` or `decision_rule`, plus cost/feasibility fields when applicable), or `[]`
   - `evidence_refs_json`: list of `{"source_id": "...", "detail": "..."}` citing ONLY exact IDs returned by your tools
   - `rationale`: concise, accurate 2-4 sentence summary directly answering every part of the client's question with exact numbers.
"""


def _retry_api(fn, max_retries: int = 5):
    delay = 2.0
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            retryable = any(k in msg for k in ("429", "503", "500", "resource_exhausted", "unavailable", "timeout", "deadline"))
            if not retryable or attempt == max_retries - 1:
                raise
            time.sleep(delay)
            delay = min(30.0, delay * 2.0)


def _extract_json_from_text(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def _compact_bundle_summary(bundle: dict[str, Any]) -> dict[str, Any]:
    """Build concise, structured evidence JSON for tool responses (saves tokens without losing facts)."""
    deliveries_out = []
    for item in bundle["deliveries"]:
        d = item["delivery"]
        sc = item["scope"]
        ad = item["ad"]
        deliveries_out.append(
            {
                "delivery_id": d["delivery_id"],
                "delivery_date": d["delivery_date"],
                "scope_id": sc["scope_id"],
                "scope_eligible": sc["eligible"],
                "scope_max_spend_usd": sc["max_spend_usd"],
                "market": f"{sc['country']} / {sc['region']}",
                "audience": sc["audience"],
                "platform_channel": f"{sc['platform']} / {sc['channel']}",
                "device_os_lang_age": f"{sc['device']} / {sc['os']} / {sc['language']} / {sc['age_band']}",
                "ad_id": d["ad_id"],
                "ad_source": ad.get("ad_source"),
                "impressions": d["impressions"],
                "clicks": d["clicks"],
                "interactions": d["interactions"],
                "video_starts": d["video_starts"],
                "spend_usd": d["spend_usd"],
                "primary_outcome_report": item["primary_outcome_report"],
                "funnel_reports": item["funnel_reports"],
                "secondary_report": item["secondary_report"],
                "other_secondary_reports": item["other_secondary_reports"],
                "active_ad_limit": item["ad_limit"],
                "upcoming_ad_limits": item["upcoming_ad_limits"],
                "video_segments": item["video_segments"],
                "computed_metrics": item["computed_metrics"],
            }
        )
    return {
        "scopes": bundle["scopes"],
        "deliveries": deliveries_out,
        "extra_active_limits": bundle["extra_active_limits"],
    }


class MarketingAgent:
    """Tool-calling Gemini agent with deterministic audit and Pro fallback."""

    def __init__(
        self,
        *,
        tracker: UsageTracker,
        media_inspector: MediaInspector,
        default_model: str = DEFAULT_AGENT_MODEL,
        pro_model: str = PRO_AGENT_MODEL,
        enable_pro_escalation: bool = True,
    ) -> None:
        self.tracker = tracker
        self.media_inspector = media_inspector
        self.default_model = default_model
        self.pro_model = pro_model
        self.enable_pro_escalation = enable_pro_escalation
        self._client = genai.Client(api_key=get_gemini_api_key())

    def _build_toolset(
        self,
        request_row: dict[str, Any],
        bundle: dict[str, Any],
        trace_steps: list[dict[str, Any]],
    ) -> tuple[list[Any], dict[str, Any]]:
        """Create per-case Python callable tools for Gemini automatic/manual function calling."""
        case_id = request_row["case_id"]
        ad_by_id = {a["ad_id"]: a for a in bundle["campaign_ads"]}

        def get_campaign_brief() -> dict[str, Any]:
            """Retrieve the campaign brief markdown including goals, target audience, attribution windows, and total budget."""
            res = bundle["brief"]
            trace_steps.append({"tool": "get_campaign_brief", "args": {}, "ok": True})
            return res

        def get_scopes_and_deliveries() -> dict[str, Any]:
            """Retrieve all case scopes, cutoff-filtered deliveries, funnel/outcome/secondary reports, computed metrics, active/upcoming ad limits, and video segment metrics."""
            res = _compact_bundle_summary(bundle)
            trace_steps.append(
                {
                    "tool": "get_scopes_and_deliveries",
                    "args": {},
                    "num_scopes": len(res["scopes"]),
                    "num_deliveries": len(res["deliveries"]),
                }
            )
            return res

        def get_ab_tests() -> dict[str, Any]:
            """Retrieve all reported A/B comparisons for this case by as_of, including per-delivery metrics, pooled arm summaries, assignment_method, changed_element, and held_fixed."""
            res = {"ab_tests": bundle["ab_tests"]}
            trace_steps.append(
                {"tool": "get_ab_tests", "args": {}, "num_tests": len(bundle["ab_tests"])}
            )
            return res

        def get_creatives_and_visuals(ad_ids: list[str] | None = None) -> dict[str, Any]:
            """Retrieve ad copy, CTA, brand, ad_source (campaign vs peer), media_path, and cached Gemini VLM visual/video timeline descriptions."""
            target_ads = bundle["campaign_ads"]
            if ad_ids:
                wanted = set(ad_ids)
                target_ads = [a for a in target_ads if a["ad_id"] in wanted]
            out = []
            for ad in target_ads:
                mp = ad.get("media_path", "")
                vlm = self.media_inspector.get_cached_description(mp) if mp else None
                out.append({"ad": ad, "vlm_visual_analysis": vlm})
            trace_steps.append(
                {"tool": "get_creatives_and_visuals", "args": {"ad_ids": ad_ids}, "count": len(out)}
            )
            return {"creatives": out}

        def get_peer_and_reference_deliveries() -> dict[str, Any]:
            """Retrieve peer brand deliveries and any explicitly referenced delivery_XXXX extracts up to as_of, including scope, ad, measurement_definition, and metrics."""
            res = {
                "reference_deliveries": bundle["reference_deliveries"],
                "peer_deliveries": bundle["peer_deliveries"],
            }
            trace_steps.append(
                {
                    "tool": "get_peer_and_reference_deliveries",
                    "args": {},
                    "num_refs": len(res["reference_deliveries"]),
                    "num_peers": len(res["peer_deliveries"]),
                }
            )
            return res

        def inspect_media_deeply(ad_id: str, focus_question: str) -> dict[str, Any]:
            """Run a live Gemini VLM inspection directly on an ad's image or video to answer a specific visual, text-overlay, SKU, or timestamp question."""
            ad = ad_by_id.get(ad_id)
            if not ad:
                res = {"error": f"Unknown ad_id {ad_id}"}
            else:
                res = self.media_inspector.inspect_media_for_question(
                    media_path=ad.get("media_path", ""),
                    ad_id=ad_id,
                    question_focus=focus_question,
                    case_id=case_id,
                )
            trace_steps.append(
                {"tool": "inspect_media_deeply", "args": {"ad_id": ad_id, "focus_question": focus_question}}
            )
            return res

        def verify_candidate_plan(plan_json: str) -> dict[str, Any]:
            """Deterministically verify a candidate JSON plan against eligibility, budget reconciliation, scope/ad caps, secondary limits, and valid source_ids."""
            try:
                parsed = _extract_json_from_text(plan_json)
                errs = db_tools.verify_plan_deterministically(parsed, bundle)
                res = {"valid": len(errs) == 0, "errors": errs}
            except Exception as exc:
                res = {"valid": False, "errors": [f"JSON parse error: {exc}"]}
            trace_steps.append({"tool": "verify_candidate_plan", "result": res})
            return res

        tools = [
            get_campaign_brief,
            get_scopes_and_deliveries,
            get_ab_tests,
            get_creatives_and_visuals,
            get_peer_and_reference_deliveries,
            inspect_media_deeply,
            verify_candidate_plan,
        ]
        tool_map = {fn.__name__: fn for fn in tools}
        return tools, tool_map

    def _run_model_conversation(
        self,
        *,
        model: str,
        request_row: dict[str, Any],
        bundle: dict[str, Any],
        trace_steps: list[dict[str, Any]],
        extra_feedback: str | None = None,
    ) -> dict[str, Any]:
        case_id = request_row["case_id"]
        tools, tool_map = self._build_toolset(request_row, bundle, trace_steps)

        user_prompt = (
            f"Evaluate marketing request `{case_id}` and produce the final JSON campaign plan.\n\n"
            f"Request fields:\n{json.dumps(request_row, indent=2, ensure_ascii=False)}\n\n"
            "Start by calling the retrieval tools in parallel (`get_campaign_brief`, `get_scopes_and_deliveries`, "
            "`get_creatives_and_visuals`, and `get_ab_tests` / `get_peer_and_reference_deliveries` as needed). "
            "If any visual/video detail or timestamp is relevant to the question, inspect it carefully (call `inspect_media_deeply` if needed). "
            "Before returning your final JSON, you may call `verify_candidate_plan` to confirm zero constraint or citation errors. "
            "Your final response MUST be ONLY the raw JSON object (no markdown fences) with the 7 required keys."
        )
        if extra_feedback:
            user_prompt += f"\n\nPREVIOUS ATTEMPT HAD VERIFICATION ERRORS — FIX ALL OF THEM:\n{extra_feedback}"

        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])
        ]

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=tools,
            temperature=0.1,
        )

        # Manual tool-calling loop (max 8 turns) so every tool call is traced & token-tracked cleanly
        final_text = ""
        for turn in range(8):
            resp = _retry_api(
                lambda: self._client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            )
            self.tracker.record_response(
                stage="agent_turn",
                model=model,
                case_id=case_id,
                response=resp,
                extra={"turn": turn},
            )

            cand = resp.candidates[0]
            contents.append(cand.content)

            fn_calls = [p.function_call for p in cand.content.parts if getattr(p, "function_call", None)]
            if not fn_calls:
                final_text = resp.text or ""
                break

            fn_responses: list[types.Part] = []
            for fc in fn_calls:
                fn = tool_map.get(fc.name)
                args = dict(fc.args) if fc.args else {}
                if fn is None:
                    result = {"error": f"Unknown tool: {fc.name}"}
                else:
                    try:
                        result = fn(**args)
                    except Exception as exc:
                        result = {"error": str(exc)}
                fn_responses.append(
                    types.Part.from_function_response(
                        name=fc.name,
                        response={"result": result},
                    )
                )
            contents.append(types.Content(role="user", parts=fn_responses))
        else:
            # Force final JSON answer if loop hit max turns
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Output ONLY the final 7-key JSON object now.")],
                )
            )
            resp = _retry_api(
                lambda: self._client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
            )
            self.tracker.record_response(
                stage="agent_finalize",
                model=model,
                case_id=case_id,
                response=resp,
            )
            final_text = resp.text or ""

        try:
            return _extract_json_from_text(final_text)
        except Exception:
            # One structured JSON repair pass
            repair_resp = _retry_api(
                lambda: self._client.models.generate_content(
                    model=model,
                    contents=[
                        *contents,
                        types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text="Reformat your final answer strictly as a valid JSON object with the exact 7 keys: allocations_json, unallocated_budget_usd, decision_metrics_json, creative_recommendations_json, comparisons_json, evidence_refs_json, rationale."
                                )
                            ],
                        ),
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
            )
            self.tracker.record_response(
                stage="agent_json_repair",
                model=model,
                case_id=case_id,
                response=repair_resp,
            )
            return _extract_json_from_text(repair_resp.text or "{}")

    def solve_case(self, request_row: dict[str, Any]) -> dict[str, Any]:
        """Solve one marketing request end-to-end with verification, repair, and optional Pro escalation."""
        case_id = request_row["case_id"]
        bundle = db_tools.get_case_evidence_bundle(request_row)
        trace_steps: list[dict[str, Any]] = []

        plan = self._run_model_conversation(
            model=self.default_model,
            request_row=request_row,
            bundle=bundle,
            trace_steps=trace_steps,
        )
        errors = db_tools.verify_plan_deterministically(plan, bundle)
        model_used = self.default_model

        if errors:
            trace_steps.append({"verification_errors_initial": errors})
            next_model = self.pro_model if self.enable_pro_escalation else self.default_model
            model_used = next_model
            plan = self._run_model_conversation(
                model=next_model,
                request_row=request_row,
                bundle=bundle,
                trace_steps=trace_steps,
                extra_feedback="\n".join(f"- {e}" for e in errors),
            )
            errors = db_tools.verify_plan_deterministically(plan, bundle)
            if errors:
                trace_steps.append({"verification_errors_after_repair": errors})

        return {
            "case_id": case_id,
            "model_used": model_used,
            "plan": plan,
            "verification_errors": errors,
            "trace_steps": trace_steps,
        }
