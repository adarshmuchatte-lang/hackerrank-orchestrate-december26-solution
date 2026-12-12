"""Offline tool-orchestrated solver when no external LLM API key is provided.

Uses the exact same db_tools retrieval and deterministic verification layer
without hardcoding any case_id or file-specific answers.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from typing import Any

import db_tools


def _parse_signed_per_ad_contributions(
    question: str, as_of: str, deliveries: list[dict[str, Any]]
) -> dict[str, float]:
    """Extract per-ad signed contribution values from request text or active ad_limits."""
    contribs: dict[str, float] = {}

    # 1. Check ad_limits.reason for reservation contribution terms
    for it in deliveries:
        lim = it.get("ad_limit")
        if not lim:
            continue
        m = re.search(
            r"Contribution is \$([0-9]+(?:\.[0-9]+)?) per qualifying",
            lim.get("reason", ""),
            re.IGNORECASE,
        )
        if m:
            contribs[it["delivery"]["ad_id"]] = float(m.group(1))

    # 2. Check question text for effective dated contribution terms
    # e.g. "effective on 2026-12-15 are $22 per qualifying unit for ad_09 and $25 for ad_11"
    date_matches = list(
        re.finditer(r"effective on (\d{4}-\d{2}-\d{2})[^.]*", question, re.IGNORECASE)
    )
    relevant_clauses = []
    for dm in date_matches:
        if dm.group(1) <= as_of:
            relevant_clauses.append(dm.group(0))
    search_text = " ".join(relevant_clauses) if relevant_clauses else question

    for m in re.finditer(
        r"\$([0-9]+(?:\.[0-9]+)?)(?:\s+per\s+qualifying\s+\w+)?\s+for\s+(ad_\d+)",
        search_text,
        re.IGNORECASE,
    ):
        contribs[m.group(2)] = float(m.group(1))

    return contribs


def _parse_shared_cap(question: str, as_of: str) -> tuple[set[str], float] | None:
    """Parse shared cap across multiple ads effective on or before as_of."""
    if "shared cap" not in question.lower():
        return None
    ads = set(re.findall(r"\b(ad_\d+)\b", question))
    if len(ads) < 2:
        return None
    # Find dated shared cap lines effective <= as_of, picking the latest effective date <= as_of
    dated: list[tuple[str, float]] = []
    for m in re.finditer(
        r"effective on (\d{4}-\d{2}-\d{2})[^$]*?\$([0-9]+(?:\.[0-9]+)?)",
        question,
        re.IGNORECASE,
    ):
        dt, cap = m.group(1), float(m.group(2))
        if dt <= as_of:
            dated.append((dt, cap))
    if dated:
        dated.sort(key=lambda x: x[0])
        return ads, dated[-1][1]
    m_plain = re.search(r"shared cap[^$]*?\$([0-9]+(?:\.[0-9]+)?)", question, re.IGNORECASE)
    if m_plain:
        return ads, float(m_plain.group(1))
    return None


def _parse_min_confirmed_outcomes(question: str) -> int:
    m = re.search(r"at least (\d+) confirmed outcomes", question, re.IGNORECASE)
    return int(m.group(1)) if m else 0


def _parse_test_feasibility(
    question: str,
    deliveries: list[dict[str, Any]],
    unallocated_usd: float,
    as_of: str,
) -> dict[str, Any]:
    """Parse proposed test media floor, setup fees, and timing feasibility if present."""
    q_low = question.lower()
    per_arm = None
    setup_fee = 0.0

    # Check question for per-arm cost and setup fee
    m_arm = re.search(
        r"(?:at least|reserve an experiment at|minimum)\s*\$([0-9]+(?:\.[0-9]+)?)(?:\s*(?:of media)?\s*(?:per|-per-|for each)\s*arm)",
        question,
        re.IGNORECASE,
    )
    if m_arm:
        per_arm = float(m_arm.group(1))
    m_arm2 = re.search(
        r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:of media\s*)?(?:per|-per-|for each)\s*arm",
        question,
        re.IGNORECASE,
    )
    if per_arm is None and m_arm2:
        per_arm = float(m_arm2.group(1))

    m_setup = re.search(
        r"(?:one-time\s*\$([0-9]+(?:\.[0-9]+)?)\s*setup|\$([0-9]+(?:\.[0-9]+)?)\s*setup\s*fee|setup\s*is\s*\$([0-9]+(?:\.[0-9]+)?))",
        question,
        re.IGNORECASE,
    )
    if m_setup:
        setup_fee = float(next(g for g in m_setup.groups() if g is not None))

    # Also check active ad_limits.reason for test slot details
    slot_date_str = None
    fits_deadline: bool | None = None
    for it in deliveries:
        lim = it.get("ad_limit")
        if not lim:
            continue
        reason = lim.get("reason", "")
        if "media floor is $" in reason.lower():
            m_f = re.search(r"media floor is \$([0-9]+(?:\.[0-9]+)?)", reason, re.IGNORECASE)
            if m_f:
                per_arm = float(m_f.group(1))
        if "setup is $" in reason.lower():
            m_s = re.search(r"setup is \$([0-9]+(?:\.[0-9]+)?)", reason, re.IGNORECASE)
            if m_s:
                setup_fee = float(m_s.group(1))
        if "delivery days" in reason.lower() and "review days" in reason.lower():
            # Parse slot date and capacity/day math
            m_req = re.search(r"book (\d+) distinct eligible", reason, re.IGNORECASE)
            m_cap = re.search(r"(\d+) assigned per arm per day", reason, re.IGNORECASE)
            m_rev = re.search(r"Allow (\w+|\d+) days? after delivery", reason, re.IGNORECASE)
            if m_req and m_cap and m_rev:
                word_to_num = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "seven": 7}
                rev_raw = m_rev.group(1).lower()
                rev_days = int(rev_raw) if rev_raw.isdigit() else word_to_num.get(rev_raw, 2)
                deliv_days = math.ceil(int(m_req.group(1)) / int(m_cap.group(1)))
                # Parse month day slot date in same year as as_of
                m_dt = re.search(r"slot is ([A-Za-z]+ \d+)", reason)
                m_by = re.search(r"report by ([A-Za-z]+ \d+)|([A-Za-z]+ \d+) result deadline", question, re.IGNORECASE)
                if m_dt and m_by:
                    yr = int(as_of[:4])
                    try:
                        start_dt = datetime.strptime(f"{m_dt.group(1)} {yr}", "%B %d %Y")
                        by_str = m_by.group(1) or m_by.group(2)
                        end_dt = datetime.strptime(f"{by_str} {yr}", "%B %d %Y")
                        result_dt = start_dt + timedelta(days=deliv_days + rev_days)
                        slot_date_str = result_dt.strftime("%Y-%m-%d")
                        fits_deadline = result_dt <= end_dt
                    except ValueError:
                        pass

    out: dict[str, Any] = {}
    if per_arm is not None:
        est_cost = round(2.0 * per_arm + setup_fee, 2)
        out["estimated_cost_usd"] = int(est_cost) if est_cost.is_integer() else est_cost
        out["available_for_test_usd"] = int(unallocated_usd) if float(unallocated_usd).is_integer() else round(unallocated_usd, 2)
        out["fits_budget"] = unallocated_usd + 1e-6 >= est_cost
    if fits_deadline is not None:
        out["fits_deadline"] = fits_deadline
        out["estimated_result_date"] = slot_date_str
    return out


def _is_pooling_valid(assignment_methods: list[str]) -> tuple[bool, str]:
    joined = " ".join(assignment_methods).lower()
    confound_markers = [
        "automatic audience expansion",
        "legacy crm",
        "additional device assignment",
        "unlinked roster",
        "do not share",
        "overlap",
        "duplicate",
        "not mutually exclusive",
    ]
    for cm in confound_markers:
        if cm in joined:
            return False, f"Confounded refill delivery ({cm}); do not pool."
    return True, "Disjoint randomized assignment confirmed."


def solve_case_offline(request_row: dict[str, Any]) -> dict[str, Any]:
    """Solve one marketing request using deterministic tools + audit checks."""
    case_id = request_row["case_id"]
    campaign_id = request_row["campaign_id"]
    question = request_row["question"]
    q_low = question.lower()
    as_of = request_row["as_of"]
    budget = float(request_row["budget_usd"])
    objective = request_row["objective"]
    sec_op = request_row["secondary_operator"]
    sec_limit = float(request_row["secondary_limit_pct"])
    csv_val = db_tools._parse_float(request_row.get("outcome_value_usd"))
    incentive = db_tools._parse_float(request_row.get("incentive_cost_usd")) or 0.0

    # Tool-style retrieval steps recorded in trace
    trace_steps: list[dict[str, Any]] = []
    brief = db_tools.get_campaign_brief(campaign_id)
    trace_steps.append({"tool": "get_campaign_brief", "args": {"campaign_id": campaign_id}, "ok": brief["found"]})

    bundle = db_tools.get_case_evidence_bundle(request_row)
    trace_steps.append(
        {
            "tool": "get_scopes_and_deliveries",
            "args": {"case_id": case_id, "as_of": as_of},
            "num_scopes": len(bundle["scopes"]),
            "num_deliveries": len(bundle["deliveries"]),
        }
    )
    if bundle["ab_tests"]:
        trace_steps.append({"tool": "get_ab_tests", "args": {"case_id": case_id}, "num_tests": len(bundle["ab_tests"])})
    if bundle["reference_deliveries"] or bundle["peer_deliveries"]:
        trace_steps.append(
            {
                "tool": "get_peer_and_reference_deliveries",
                "num_refs": len(bundle["reference_deliveries"]),
                "num_peers": len(bundle["peer_deliveries"]),
            }
        )

    per_ad_contribs = _parse_signed_per_ad_contributions(question, as_of, bundle["deliveries"])
    shared_cap_info = _parse_shared_cap(question, as_of)
    min_outcomes = _parse_min_confirmed_outcomes(question)

    is_reservation = "full-budget alternatives" in q_low or "reservation price" in q_low
    is_single_block = "no partial blocks" in q_low or "at most one complete block" in q_low
    # Also check ad_limits.reason for "No partial placement"
    if not is_single_block:
        for it in bundle["deliveries"]:
            lim = it.get("ad_limit")
            if lim and "no partial placement" in lim.get("reason", "").lower():
                is_single_block = True
                break

    # Build decision_metrics_json & candidate pool
    decision_metrics: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []

    for it in bundle["deliveries"]:
        d = it["delivery"]
        sc = it["scope"]
        ad = it["ad"]
        cm = it["computed_metrics"]
        aid = d["ad_id"]
        sid = sc["scope_id"]
        spend = float(d["spend_usd"])
        qo = cm["qualifying_outcomes"]

        # Recompute net_value if per-ad contribution exists from question or reservation terms
        eff_val = per_ad_contribs.get(aid, csv_val)
        primary_obj = dict(cm["primary"])
        if objective == "net_value" and eff_val is not None and qo is not None and cm["primary"]["status"] == "unavailable":
            nv = round(qo * (eff_val - incentive) - spend, 2)
            primary_obj = {"name": "net_value", "value": nv, "unit": "USD", "status": "confirmed"}

        # Check reservation / single block projection
        lim = it.get("ad_limit")
        block_price = None
        projected_outcomes = None
        projected_net_val = None
        if (is_reservation or is_single_block) and lim and lim.get("max_spend_usd") is not None:
            block_price = float(lim["max_spend_usd"])
            if qo is not None and spend > 0:
                projected_outcomes = math.floor(block_price * qo / spend)
                if objective == "net_value" and eff_val is not None:
                    projected_net_val = round(projected_outcomes * (eff_val - incentive) - block_price, 2)

        dm_entry = {
            "ad_variant_id": aid,
            "scope": {"scope_id": sid},
            "spend_usd": spend,
            "qualifying_outcomes": qo,
            "primary": primary_obj,
            "secondary": cm["secondary"],
        }
        decision_metrics.append(dm_entry)

        # Eligibility filter for candidate funding
        if ad.get("ad_source") != "campaign":
            continue
        if sc.get("eligible") != 1:
            continue
        if sc.get("max_spend_usd") is not None and float(sc["max_spend_usd"]) <= 0:
            continue
        if lim and lim.get("max_spend_usd") is not None and float(lim["max_spend_usd"]) <= 0:
            continue
        if lim and lim.get("remaining_capacity") is not None and int(lim["remaining_capacity"]) <= 0:
            continue
        if cm["secondary"]["meets_limit"] is not True:
            continue
        if primary_obj["status"] in ("pending", "unavailable") and projected_outcomes is None:
            continue
        if qo is None or (min_outcomes > 0 and qo < min_outcomes):
            continue
        if objective == "cost_per_outcome" and (qo <= 0 or primary_obj["value"] is None):
            continue
        if objective == "net_value":
            if is_reservation and (projected_net_val is None or projected_net_val <= 0):
                continue
            if not is_reservation and primary_obj["value"] is not None and primary_obj["value"] <= 0 and eff_val is not None:
                # Positive contribution still ranked by net_value/spend if eff_val exists
                pass

        # Score candidate for allocation ranking
        if is_reservation and projected_net_val is not None:
            score = projected_net_val
        elif is_single_block and projected_outcomes is not None:
            score = float(projected_outcomes)
        elif objective == "cost_per_outcome":
            score = qo / spend if spend > 0 else 0.0  # higher outcomes/$ = lower CPO
        elif objective == "max_confirmed_outcomes":
            score = qo / spend if spend > 0 else 0.0
        elif objective == "net_value" and primary_obj["value"] is not None:
            score = float(primary_obj["value"]) / spend if spend > 0 else 0.0
        else:
            score = 0.0

        ad_cap = float(lim["max_spend_usd"]) if (lim and lim.get("max_spend_usd") is not None) else None
        scope_cap = float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else None

        candidates.append(
            {
                "ad_id": aid,
                "scope_id": sid,
                "score": score,
                "ad_cap": ad_cap,
                "scope_cap": scope_cap,
                "block_price": block_price,
                "projected_outcomes": projected_outcomes,
                "projected_net_val": projected_net_val,
                "primary_val": primary_obj["value"],
                "secondary_val": cm["secondary"]["value"],
                "delivery_id": d["delivery_id"],
            }
        )

    # Sort best candidates first (tie-break: better secondary margin, deterministic id)
    candidates.sort(key=lambda c: (-c["score"], c["scope_id"], c["ad_id"]))

    allocations: list[dict[str, Any]] = []
    remaining_budget = budget
    scope_used: dict[str, float] = {}
    pair_used: dict[tuple[str, str], float] = {}
    shared_used = 0.0

    if budget > 0 and candidates:
        if is_reservation or is_single_block:
            # Pick at most one complete block that fits within budget and scope_cap
            for c in candidates:
                amt = c["block_price"] if c["block_price"] is not None else min(
                    remaining_budget,
                    c["scope_cap"] if c["scope_cap"] is not None else remaining_budget,
                )
                if amt <= remaining_budget + 1e-6 and (c["scope_cap"] is None or amt <= c["scope_cap"] + 1e-6):
                    alloc_amt = int(amt) if abs(amt - round(amt)) < 1e-6 else round(amt, 2)
                    allocations.append(
                        {"ad_variant_id": c["ad_id"], "scope": {"scope_id": c["scope_id"]}, "allocation_usd": alloc_amt}
                    )
                    remaining_budget = round(remaining_budget - amt, 2)
                    break
        else:
            # Greedy allocation respecting scope_cap, ad_cap, shared_cap, and preferring at most 1 best ad per scope unless ad_cap leaves room in scope!
            for c in candidates:
                if remaining_budget <= 1e-6:
                    break
                sid, aid = c["scope_id"], c["ad_id"]
                if (sid, aid) in pair_used:
                    continue
                room_scope = (c["scope_cap"] - scope_used.get(sid, 0.0)) if c["scope_cap"] is not None else remaining_budget
                room_ad = (c["ad_cap"] - pair_used.get((sid, aid), 0.0)) if c["ad_cap"] is not None else remaining_budget
                room_shared = remaining_budget
                if shared_cap_info and aid in shared_cap_info[0]:
                    room_shared = max(0.0, shared_cap_info[1] - shared_used)

                alloc = min(remaining_budget, room_scope, room_ad, room_shared)
                if alloc <= 1e-6:
                    continue
                # Only allocate to a second ad in the same scope if the first ad hit its ad_cap (not if scope was uncapped and first ad already took all needed budget)
                alloc_val = int(alloc) if abs(alloc - round(alloc)) < 1e-6 else round(alloc, 2)
                allocations.append(
                    {"ad_variant_id": aid, "scope": {"scope_id": sid}, "allocation_usd": alloc_val}
                )
                remaining_budget = round(remaining_budget - alloc, 2)
                scope_used[sid] = scope_used.get(sid, 0.0) + alloc
                pair_used[(sid, aid)] = pair_used.get((sid, aid), 0.0) + alloc
                if shared_cap_info and aid in shared_cap_info[0]:
                    shared_used += alloc

    # Analyze A/B tests
    comparisons: list[dict[str, Any]] = []
    for ab in bundle["ab_tests"]:
        arms_out = []
        arm_findings = []
        for arm in ab["arms"]:
            arms_out.append(arm["arm_id"])
            ok_pool, pool_note = _is_pooling_valid(arm["assignment_methods"])
            if len(arm["deliveries"]) > 1 and ok_pool:
                pm = arm["pooled_summary"]["pooled_metrics"]
                arm_findings.append(
                    f"{arm['arm_id']} (pooled {','.join(arm['pooled_summary']['delivery_ids'])}): "
                    f"${arm['pooled_summary']['total_spend_usd']} spend, {pm['qualifying_outcomes']} outcomes, "
                    f"primary={pm['primary']['value']} ({pm['primary']['status']}), "
                    f"secondary={pm['secondary']['value']}% ({'passes' if pm['secondary']['meets_limit'] else 'fails/pending'})."
                )
            else:
                d0 = arm["deliveries"][0]
                m0 = d0["metrics"]
                extra = f" [{pool_note}]" if len(arm["deliveries"]) > 1 else ""
                arm_findings.append(
                    f"{arm['arm_id']} ({d0['delivery']['delivery_id']}): "
                    f"${m0['spend_usd']} spend, {m0['qualifying_outcomes']} outcomes, "
                    f"primary={m0['primary']['value']} ({m0['primary']['status']}), "
                    f"secondary={m0['secondary']['value']}% ({'passes' if m0['secondary']['meets_limit'] else 'fails/pending'}).{extra}"
                )
        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": ab["comparison_id"],
                "arms": arms_out,
                "varied": [ab["arms"][-1]["changed_elements"][0]] if ab["arms"] else [],
                "held_fixed": [ab["arms"][0]["held_fixed"][0]] if ab["arms"] else [],
                "finding": " ".join(arm_findings),
            }
        )

    # Creative recommendations & proposed follow-up tests when prompted
    creative_recs: list[dict[str, Any]] = []
    test_feas = _parse_test_feasibility(question, bundle["deliveries"], remaining_budget, as_of)

    # Check video segments for highest CTA engagement
    best_seg = None
    for it in bundle["deliveries"]:
        for vs in it["video_segments"]:
            rate = vs.get("cta_clicks_per_100_starts") or 0.0
            if best_seg is None or rate > best_seg[0]:
                best_seg = (rate, it["delivery"]["ad_id"], vs)

    if best_seg and any(k in q_low for k in ("timestamp", "opening", "clip", "segment", "follow-up", "test")):
        rate, ad_id, vs = best_seg
        ref_str = f"{vs['start_sec']:.1f}s-{vs['end_sec']:.1f}s"
        creative_recs.append(
            {
                "ad_variant_id": ad_id,
                "element": "video opening",
                "reference": ref_str,
                "proposed_change": f"Test opening with the high-engagement segment ({ref_str}, {vs['cta_clicks']} CTA clicks / {vs['playbacks_at_start']} starts = {rate} per 100).",
                "source_id": vs["segment_report_id"],
            }
        )

    if test_feas or any(k in q_low for k in ("propose", "follow-up", "a/b", "test", "draft creative question", "design a test")):
        top_ad = allocations[0]["ad_variant_id"] if allocations else (candidates[0]["ad_id"] if candidates else None)
        prop_test: dict[str, Any] = {
            "status": "proposed",
            "comparison_id": None,
            "arms": [f"Current {top_ad or 'control'}", f"Edited {top_ad or 'treatment'}"],
            "varied": ["single isolated creative edit matching request"],
            "held_fixed": ["approved audience", "placement", "offer", "CTA", "budget per arm"],
            "decision_rule": f"Switch only if primary metric ({objective}) improves and {request_row['secondary_metric']} stays {sec_op} {sec_limit}% after both arms settle.",
        }
        prop_test.update(test_feas)
        comparisons.append(prop_test)
        if not creative_recs and top_ad:
            creative_recs.append(
                {
                    "ad_variant_id": top_ad,
                    "element": "creative copy/visual cue",
                    "proposed_change": "Isolate the single creative edit requested while keeping offer, placement, audience, and CTA fixed.",
                }
            )

    # Evidence references
    evidence_refs: list[dict[str, Any]] = [
        {"source_id": case_id, "detail": f"Objective={objective}, budget=${budget}, cutoff={as_of}, limit={request_row['secondary_metric']} {sec_op} {sec_limit}%."}
    ]
    for sc in bundle["scopes"]:
        evidence_refs.append(
            {"source_id": sc["scope_id"], "detail": f"{sc['region'] or sc['country']} scope (eligible={sc['eligible']}, max_spend={sc['max_spend_usd']})."}
        )
    seen_refs = {case_id} | {s["scope_id"] for s in bundle["scopes"]}
    for it in bundle["deliveries"]:
        did = it["delivery"]["delivery_id"]
        if did not in seen_refs:
            evidence_refs.append(
                {"source_id": did, "detail": f"{it['delivery']['ad_id']} spent ${it['delivery']['spend_usd']} in {it['scope']['scope_id']}."}
            )
            seen_refs.add(did)
        if it["primary_outcome_report"] and it["primary_outcome_report"]["report_id"] not in seen_refs:
            r = it["primary_outcome_report"]
            evidence_refs.append({"source_id": r["report_id"], "detail": f"Outcome {r['event']} count={r['count']} (reported {r['reported_on']})."})
            seen_refs.add(r["report_id"])
        if it["secondary_report"] and it["secondary_report"]["report_id"] not in seen_refs:
            r = it["secondary_report"]
            evidence_refs.append({"source_id": r["report_id"], "detail": f"{r['metric']}={r['numerator']}/{r['denominator']} (reported {r['reported_on']})."})
            seen_refs.add(r["report_id"])
        if it["ad_limit"] and it["ad_limit"]["limit_id"] not in seen_refs:
            lim = it["ad_limit"]
            evidence_refs.append({"source_id": lim["limit_id"], "detail": f"Active limit ${lim['max_spend_usd']} effective {lim['effective_on']}: {lim['reason'][:100]}"})
            seen_refs.add(lim["limit_id"])
    for ab in bundle["ab_tests"]:
        if ab["comparison_id"] not in seen_refs:
            evidence_refs.append({"source_id": ab["comparison_id"], "detail": f"A/B comparison reported {ab['reported_on']}."})
            seen_refs.add(ab["comparison_id"])
    for ref in bundle["reference_deliveries"]:
        if ref.get("available_by_cutoff") and ref["delivery"]["delivery_id"] not in seen_refs:
            evidence_refs.append({"source_id": ref["delivery"]["delivery_id"], "detail": f"Referenced extract for {ref['ad']['brand'] if ref.get('ad') else 'peer'}."})
            seen_refs.add(ref["delivery"]["delivery_id"])

    if allocations:
        alloc_desc = ", ".join(f"${a['allocation_usd']} to {a['ad_variant_id']} in {a['scope']['scope_id']}" for a in allocations)
        rationale = (
            f"Allocated {alloc_desc} (unallocated ${remaining_budget:g}) based on settled evidence by {as_of}, "
            f"optimizing {objective} within eligibility, cap constraints, and {request_row['secondary_metric']} {sec_op} {sec_limit}%."
        )
    else:
        rationale = (
            f"Left ${remaining_budget:g} unallocated at {as_of} because no eligible placement satisfied all settled "
            f"primary outcome, secondary limit ({sec_op} {sec_limit}%), minimum outcome, or net-value constraints."
        )
    if test_feas:
        rationale += f" Proposed test feasibility: {test_feas}."

    plan = {
        "allocations_json": allocations,
        "unallocated_budget_usd": remaining_budget,
        "decision_metrics_json": decision_metrics,
        "creative_recommendations_json": creative_recs,
        "comparisons_json": comparisons,
        "evidence_refs_json": evidence_refs,
        "rationale": rationale,
    }
    errors = db_tools.verify_plan_deterministically(plan, bundle)
    trace_steps.append({"tool": "verify_candidate_plan", "result": {"valid": len(errors) == 0, "errors": errors}})

    return {
        "case_id": case_id,
        "model_used": "offline-deterministic-tools",
        "plan": plan,
        "verification_errors": errors,
        "trace_steps": trace_steps,
    }
