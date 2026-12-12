"""Read-only SQLite and brief retrieval tools with cutoff-aware metric math."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from config import BRIEFS_DIR, DATASET_DIR


def _connect(db_name: str) -> sqlite3.Connection:
    path = DATASET_DIR / db_name
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _load_brief_map() -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for p in sorted(BRIEFS_DIR.glob("*.md")):
        txt = p.read_text(encoding="utf-8")
        m = re.search(r"`(campaign_\d+)`", txt)
        if m:
            mapping[m.group(1)] = p
    return mapping


_BRIEF_MAP = _load_brief_map()


def _parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def parse_signed_per_ad_contributions(
    question: str,
    as_of: str,
    active_limits_by_ad: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Extract per-ad signed contribution values from request text or active ad_limits."""
    contribs: dict[str, float] = {}

    if active_limits_by_ad:
        for aid, lim in active_limits_by_ad.items():
            m = re.search(
                r"Contribution is \$([0-9]+(?:\.[0-9]+)?) per qualifying",
                lim.get("reason", ""),
                re.IGNORECASE,
            )
            if m:
                contribs[aid] = float(m.group(1))

    date_matches = list(
        re.finditer(r"effective on (\d{4}-\d{2}-\d{2})[^.]*", question, re.IGNORECASE)
    )
    relevant_clauses = [dm.group(0) for dm in date_matches if dm.group(1) <= as_of]
    search_text = " ".join(relevant_clauses) if relevant_clauses else question

    for m in re.finditer(
        r"\$([0-9]+(?:\.[0-9]+)?)(?:\s+per\s+qualifying\s+\w+)?\s+for\s+(ad_\d+)",
        search_text,
        re.IGNORECASE,
    ):
        contribs[m.group(2)] = float(m.group(1))

    return contribs


def check_limit_operator(value: float | None, operator: str, limit: float | None) -> bool | None:
    """Evaluate a secondary metric against operator and limit."""
    if value is None or limit is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    return None


def compute_metrics_bundle(
    *,
    spend_usd: float,
    outcome_count: int | None,
    outcome_status: str,
    sec_num: int | None,
    sec_den: int | None,
    sec_status: str,
    objective: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Compute primary & secondary metric objects matching dataset/output_json.md."""
    # Secondary metric
    sec_rate: float | None = None
    if sec_status == "confirmed" and sec_num is not None and sec_den is not None and sec_den > 0:
        sec_rate = round(100.0 * sec_num / sec_den, 2)
    elif sec_status == "confirmed" and (sec_den == 0 or sec_den is None):
        sec_status = "unavailable"

    meets_limit = check_limit_operator(sec_rate, secondary_operator, secondary_limit_pct)

    # Sensitivity: +1 failure / +1 rejection in the same cohort
    plus_one_rate: float | None = None
    plus_one_meets: bool | None = None
    max_tolerable_failures: int | None = None
    if sec_den is not None and sec_den > 0 and sec_num is not None:
        if secondary_operator in ("<=", "<"):
            plus_one_rate = round(100.0 * min(sec_den, sec_num + 1) / sec_den, 2)
            plus_one_meets = check_limit_operator(plus_one_rate, secondary_operator, secondary_limit_pct)
            max_tolerable_failures = int((secondary_limit_pct / 100.0) * sec_den + 1e-9)
        elif secondary_operator in (">=", ">"):
            # One fewer success in the same cohort
            plus_one_rate = round(100.0 * max(0, sec_num - 1) / sec_den, 2)
            plus_one_meets = check_limit_operator(plus_one_rate, secondary_operator, secondary_limit_pct)
            max_tolerable_failures = sec_den - int(-(-(secondary_limit_pct / 100.0) * sec_den // 1))

    # Primary metric
    if objective == "cost_per_outcome":
        p_name = "cost_per_outcome"
        p_unit = "USD"
        if outcome_status == "confirmed" and outcome_count is not None:
            if outcome_count > 0:
                p_val: float | int | None = round(spend_usd / outcome_count, 2)
                p_status = "confirmed"
            else:
                p_val = None
                p_status = "unavailable"
        else:
            p_val = None
            p_status = outcome_status
    elif objective == "max_confirmed_outcomes":
        p_name = "max_confirmed_outcomes"
        p_unit = "count"
        p_val = outcome_count if outcome_status == "confirmed" else None
        p_status = outcome_status
    elif objective == "net_value":
        p_name = "net_value"
        p_unit = "USD"
        if outcome_status == "confirmed" and outcome_count is not None and outcome_value_usd is not None:
            inc = incentive_cost_usd or 0.0
            p_val = round(outcome_count * (outcome_value_usd - inc) - spend_usd, 2)
            p_status = "confirmed"
        else:
            p_val = None
            p_status = outcome_status if outcome_value_usd is not None else "unavailable"
    else:
        p_name = objective
        p_unit = "USD"
        p_val = None
        p_status = outcome_status

    efficiency_per_dollar: float | None = None
    if spend_usd > 0 and outcome_count is not None and outcome_status == "confirmed":
        if objective == "net_value" and isinstance(p_val, (int, float)):
            efficiency_per_dollar = round(p_val / spend_usd, 4)
        else:
            efficiency_per_dollar = round(outcome_count / spend_usd, 4)

    return {
        "spend_usd": spend_usd,
        "qualifying_outcomes": outcome_count if outcome_status == "confirmed" else None,
        "primary": {
            "name": p_name,
            "value": p_val,
            "unit": p_unit,
            "status": p_status,
        },
        "secondary": {
            "name": secondary_metric,
            "value": sec_rate,
            "unit": "percent",
            "status": sec_status,
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": meets_limit,
        },
        "diagnostics": {
            "secondary_numerator": sec_num,
            "secondary_denominator": sec_den,
            "plus_one_adverse_rate_pct": plus_one_rate,
            "plus_one_adverse_meets_limit": plus_one_meets,
            "max_tolerable_adverse_count": max_tolerable_failures,
            "outcomes_or_net_value_per_dollar": efficiency_per_dollar,
        },
    }


def get_campaign_brief(campaign_id: str) -> dict[str, Any]:
    """Retrieve the markdown brief for a campaign_id."""
    p = _BRIEF_MAP.get(campaign_id)
    if not p or not p.exists():
        return {"campaign_id": campaign_id, "found": False, "brief_markdown": ""}
    return {
        "campaign_id": campaign_id,
        "found": True,
        "filename": p.name,
        "brief_markdown": p.read_text(encoding="utf-8"),
    }


def get_case_scopes(case_id: str) -> list[dict[str, Any]]:
    """Retrieve all delivery scopes associated with a case_id."""
    con = _connect("case_scopes.sqlite")
    rows = [
        dict(r)
        for r in con.execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY eligible DESC, scope_id",
            (case_id,),
        ).fetchall()
    ]
    con.close()
    return rows


def get_campaign_ads(campaign_id: str) -> list[dict[str, Any]]:
    """Retrieve all campaign and peer ads for a campaign_id."""
    con = _connect("ads.sqlite")
    rows = [
        dict(r)
        for r in con.execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_source, ad_id",
            (campaign_id,),
        ).fetchall()
    ]
    con.close()
    return rows


def _latest_outcome_reports(
    con: sqlite3.Connection, delivery_ids: list[str], as_of: str
) -> dict[str, dict[str, dict[str, Any]]]:
    if not delivery_ids:
        return {}
    placeholders = ",".join("?" for _ in delivery_ids)
    rows = [
        dict(r)
        for r in con.execute(
            f"""
            SELECT * FROM outcome_reports
            WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
            ORDER BY delivery_id, event, reported_on ASC, report_id ASC
            """,
            (*delivery_ids, as_of),
        ).fetchall()
    ]
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["delivery_id"], {})[r["event"]] = r
    return out


def _latest_secondary_reports(
    con: sqlite3.Connection, delivery_ids: list[str], as_of: str
) -> dict[str, dict[str, dict[str, Any]]]:
    if not delivery_ids:
        return {}
    placeholders = ",".join("?" for _ in delivery_ids)
    rows = [
        dict(r)
        for r in con.execute(
            f"""
            SELECT * FROM secondary_reports
            WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
            ORDER BY delivery_id, metric, reported_on ASC, report_id ASC
            """,
            (*delivery_ids, as_of),
        ).fetchall()
    ]
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["delivery_id"], {})[r["metric"]] = r
    return out


def _limits_for_scopes(
    scope_ids: list[str], as_of: str
) -> dict[tuple[str, str], dict[str, Any]]:
    """Return active (effective_on <= as_of) and upcoming (effective_on > as_of) ad limits."""
    if not scope_ids:
        return {}
    con = _connect("ad_limits.sqlite")
    placeholders = ",".join("?" for _ in scope_ids)
    rows = [
        dict(r)
        for r in con.execute(
            f"""
            SELECT * FROM ad_limits
            WHERE scope_id IN ({placeholders}) AND reported_on <= ?
            ORDER BY effective_on ASC, reported_on ASC, limit_id ASC
            """,
            (*scope_ids, as_of),
        ).fetchall()
    ]
    con.close()

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        key = (r["scope_id"], r["ad_id"])
        bucket = grouped.setdefault(
            key, {"active_limit": None, "history": [], "upcoming_limits": []}
        )
        if r["effective_on"] <= as_of:
            bucket["history"].append(r)
            bucket["active_limit"] = r
        else:
            bucket["upcoming_limits"].append(r)
    return grouped


def _video_segments_for_deliveries(
    delivery_ids: list[str], as_of: str
) -> dict[str, list[dict[str, Any]]]:
    if not delivery_ids:
        return {}
    con = _connect("video_segment_metrics.sqlite")
    placeholders = ",".join("?" for _ in delivery_ids)
    rows = [
        dict(r)
        for r in con.execute(
            f"""
            SELECT * FROM video_segment_metrics
            WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
            ORDER BY delivery_id, segment_start_ms ASC
            """,
            (*delivery_ids, as_of),
        ).fetchall()
    ]
    con.close()
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        starts = r["playbacks_at_start"] or 0
        clicks = r["cta_clicks"] or 0
        r["cta_clicks_per_100_starts"] = round(100.0 * clicks / starts, 2) if starts > 0 else None
        r["start_sec"] = round(r["segment_start_ms"] / 1000.0, 2)
        r["end_sec"] = round(r["segment_end_ms"] / 1000.0, 2)
        out.setdefault(r["delivery_id"], []).append(r)
    return out


def get_case_evidence_bundle(request_row: dict[str, Any]) -> dict[str, Any]:
    """Retrieve complete cutoff-filtered evidence for a marketing request row."""
    case_id = request_row["case_id"]
    campaign_id = request_row["campaign_id"]
    as_of = request_row["as_of"]
    objective = request_row["objective"]
    success_event = request_row["success_event"]
    secondary_metric = request_row["secondary_metric"]
    secondary_operator = request_row["secondary_operator"]
    secondary_limit_pct = float(request_row["secondary_limit_pct"])
    outcome_value_usd = _parse_float(request_row.get("outcome_value_usd"))
    incentive_cost_usd = _parse_float(request_row.get("incentive_cost_usd"))

    scopes = get_case_scopes(case_id)
    scope_by_id = {s["scope_id"]: s for s in scopes}
    scope_ids = list(scope_by_id.keys())

    # Deliveries in case scopes up to as_of
    deliveries: list[dict[str, Any]] = []
    if scope_ids:
        con_d = _connect("delivery_report.sqlite")
        placeholders = ",".join("?" for _ in scope_ids)
        deliveries = [
            dict(r)
            for r in con_d.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({placeholders}) AND delivery_date <= ?
                ORDER BY scope_id, ad_id, delivery_date ASC, delivery_id ASC
                """,
                (*scope_ids, as_of),
            ).fetchall()
        ]
        con_d.close()

    delivery_ids = [d["delivery_id"] for d in deliveries]

    con_a = _connect("ads.sqlite")
    ads_by_id = {
        r["ad_id"]: dict(r)
        for r in con_a.execute(
            "SELECT * FROM ads WHERE campaign_id = ?", (campaign_id,)
        ).fetchall()
    }
    con_a.close()

    con_o = _connect("outcome_reports.sqlite")
    outcomes_by_deliv = _latest_outcome_reports(con_o, delivery_ids, as_of)
    con_o.close()

    con_s = _connect("secondary_reports.sqlite")
    secs_by_deliv = _latest_secondary_reports(con_s, delivery_ids, as_of)
    con_s.close()

    limits_map = _limits_for_scopes(scope_ids, as_of)
    vsegs_map = _video_segments_for_deliveries(delivery_ids, as_of)

    active_limits_by_ad: dict[str, dict[str, Any]] = {}
    for (_, aid), lim_info in limits_map.items():
        if lim_info.get("active_limit"):
            active_limits_by_ad[aid] = lim_info["active_limit"]
    per_ad_contribs = parse_signed_per_ad_contributions(
        request_row["question"], as_of, active_limits_by_ad
    )

    enriched_deliveries: list[dict[str, Any]] = []
    for d in deliveries:
        did = d["delivery_id"]
        sid = d["scope_id"]
        aid = d["ad_id"]
        sc = scope_by_id[sid]
        ad = ads_by_id.get(aid, {})

        deliv_outcomes = outcomes_by_deliv.get(did, {})
        primary_rep = deliv_outcomes.get(success_event)
        funnel_reps = [v for v in deliv_outcomes.values() if v["stage"] == "funnel"]
        other_outcome_reps = [
            v for k, v in deliv_outcomes.items() if v["stage"] == "outcome" and k != success_event
        ]

        if primary_rep is None:
            o_count = None
            o_status = "unavailable"
        elif primary_rep["count"] is None:
            o_count = None
            o_status = "pending"
        else:
            o_count = int(primary_rep["count"])
            o_status = "confirmed"

        deliv_secs = secs_by_deliv.get(did, {})
        sec_rep = deliv_secs.get(secondary_metric)
        if sec_rep is None:
            s_num, s_den, s_status = None, None, "unavailable"
        elif sec_rep["numerator"] is None:
            s_num = None
            s_den = sec_rep["denominator"]
            s_status = "pending"
        else:
            s_num = int(sec_rep["numerator"])
            s_den = int(sec_rep["denominator"])
            s_status = "confirmed"

        eff_outcome_val = per_ad_contribs.get(aid, outcome_value_usd)
        metrics = compute_metrics_bundle(
            spend_usd=float(d["spend_usd"]),
            outcome_count=o_count,
            outcome_status=o_status,
            sec_num=s_num,
            sec_den=s_den,
            sec_status=s_status,
            objective=objective,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            outcome_value_usd=eff_outcome_val,
            incentive_cost_usd=incentive_cost_usd,
        )

        lim_info = limits_map.get((sid, aid), {})
        enriched_deliveries.append(
            {
                "delivery": d,
                "scope": sc,
                "ad": ad,
                "primary_outcome_report": primary_rep,
                "funnel_reports": funnel_reps,
                "other_outcome_reports": other_outcome_reps,
                "secondary_report": sec_rep,
                "other_secondary_reports": [
                    v for k, v in deliv_secs.items() if k != secondary_metric
                ],
                "ad_limit": lim_info.get("active_limit"),
                "upcoming_ad_limits": lim_info.get("upcoming_limits", []),
                "video_segments": vsegs_map.get(did, []),
                "computed_metrics": metrics,
            }
        )

    # Also check any ad_limits on scopes even if no delivery exists
    extra_limits: list[dict[str, Any]] = []
    seen_pairs = {(d["scope_id"], d["ad_id"]) for d in deliveries}
    for (sid, aid), info in limits_map.items():
        if (sid, aid) not in seen_pairs and info.get("active_limit"):
            extra_limits.append(info["active_limit"])

    # A/B tests touching any delivery in this case (or same scopes)
    ab_tests = get_ab_tests_for_deliveries(
        delivery_ids=delivery_ids,
        as_of=as_of,
        objective=objective,
        success_event=success_event,
        secondary_metric=secondary_metric,
        secondary_operator=secondary_operator,
        secondary_limit_pct=secondary_limit_pct,
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
    )

    # Check explicit delivery_XXXX mentions in question (e.g., peer/reference extracts)
    mentioned_deliv_ids = sorted(set(re.findall(r"\bdelivery_\d+\b", request_row["question"])))
    reference_deliveries = []
    seen_ref_ids = set(delivery_ids)
    for ref_did in mentioned_deliv_ids:
        if ref_did not in seen_ref_ids:
            ref_bundle = get_reference_delivery(ref_did, as_of)
            if ref_bundle:
                reference_deliveries.append(ref_bundle)
                seen_ref_ids.add(ref_did)

    # Also retrieve peer deliveries for this campaign_id up to as_of
    peer_ad_ids = [aid for aid, ad in ads_by_id.items() if ad.get("ad_source") == "peer"]
    peer_deliveries: list[dict[str, Any]] = []
    if peer_ad_ids:
        con_pd = _connect("delivery_report.sqlite")
        p_ph = ",".join("?" for _ in peer_ad_ids)
        peer_deliv_rows = [
            dict(r)
            for r in con_pd.execute(
                f"""
                SELECT delivery_id FROM delivery_report
                WHERE ad_id IN ({p_ph}) AND delivery_date <= ?
                ORDER BY delivery_date DESC, delivery_id ASC
                """,
                (*peer_ad_ids, as_of),
            ).fetchall()
        ]
        con_pd.close()
        for pd_row in peer_deliv_rows:
            pd_id = pd_row["delivery_id"]
            if pd_id not in seen_ref_ids:
                ref_bundle = get_reference_delivery(pd_id, as_of)
                if ref_bundle:
                    peer_deliveries.append(ref_bundle)
                    seen_ref_ids.add(pd_id)

    return {
        "request": request_row,
        "brief": get_campaign_brief(campaign_id),
        "scopes": scopes,
        "deliveries": enriched_deliveries,
        "extra_active_limits": extra_limits,
        "ab_tests": ab_tests,
        "reference_deliveries": reference_deliveries,
        "peer_deliveries": peer_deliveries,
        "campaign_ads": list(ads_by_id.values()),
    }


def get_ab_tests_for_deliveries(
    *,
    delivery_ids: list[str],
    as_of: str,
    objective: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
) -> list[dict[str, Any]]:
    """Retrieve completed/reported A/B tests involving the given deliveries."""
    if not delivery_ids:
        return []
    con_ab = _connect("ab_tests.sqlite")
    placeholders = ",".join("?" for _ in delivery_ids)
    comp_ids = [
        r[0]
        for r in con_ab.execute(
            f"""
            SELECT DISTINCT comparison_id FROM ab_tests
            WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
            ORDER BY comparison_id
            """,
            (*delivery_ids, as_of),
        ).fetchall()
    ]
    if not comp_ids:
        con_ab.close()
        return []

    c_ph = ",".join("?" for _ in comp_ids)
    ab_rows = [
        dict(r)
        for r in con_ab.execute(
            f"""
            SELECT * FROM ab_tests
            WHERE comparison_id IN ({c_ph}) AND reported_on <= ?
            ORDER BY comparison_id, arm_id, delivery_id
            """,
            (*comp_ids, as_of),
        ).fetchall()
    ]
    con_ab.close()

    all_dids = sorted({r["delivery_id"] for r in ab_rows})
    con_d = _connect("delivery_report.sqlite")
    d_ph = ",".join("?" for _ in all_dids)
    deliv_map = {
        r["delivery_id"]: dict(r)
        for r in con_d.execute(
            f"SELECT * FROM delivery_report WHERE delivery_id IN ({d_ph})", all_dids
        ).fetchall()
    }
    con_d.close()

    scope_ids = sorted({d["scope_id"] for d in deliv_map.values()})
    con_sc = _connect("case_scopes.sqlite")
    s_ph = ",".join("?" for _ in scope_ids)
    scope_map = {
        r["scope_id"]: dict(r)
        for r in con_sc.execute(
            f"SELECT * FROM case_scopes WHERE scope_id IN ({s_ph})", scope_ids
        ).fetchall()
    }
    con_sc.close()

    con_o = _connect("outcome_reports.sqlite")
    out_map = _latest_outcome_reports(con_o, all_dids, as_of)
    con_o.close()

    con_s = _connect("secondary_reports.sqlite")
    sec_map = _latest_secondary_reports(con_s, all_dids, as_of)
    con_s.close()

    by_comp: dict[str, dict[str, Any]] = {}
    for row in ab_rows:
        cid = row["comparison_id"]
        comp = by_comp.setdefault(
            cid,
            {
                "comparison_id": cid,
                "reported_on": row["reported_on"],
                "arms": {},
            },
        )
        arm = comp["arms"].setdefault(
            row["arm_id"],
            {
                "arm_id": row["arm_id"],
                "assignment_methods": [],
                "changed_elements": [],
                "held_fixed": [],
                "deliveries": [],
            },
        )
        arm["assignment_methods"].append(row["assignment_method"])
        arm["changed_elements"].append(row["changed_element"])
        arm["held_fixed"].append(row["held_fixed"])

        did = row["delivery_id"]
        d = deliv_map.get(did, {})
        sc = scope_map.get(d.get("scope_id", ""), {})
        o_rep = out_map.get(did, {}).get(success_event)
        s_rep = sec_map.get(did, {}).get(secondary_metric)

        o_count = int(o_rep["count"]) if (o_rep and o_rep["count"] is not None) else None
        o_status = "confirmed" if o_count is not None else ("pending" if o_rep else "unavailable")
        s_num = int(s_rep["numerator"]) if (s_rep and s_rep["numerator"] is not None) else None
        s_den = int(s_rep["denominator"]) if (s_rep and s_rep["denominator"] is not None) else None
        s_status = "confirmed" if s_num is not None else ("pending" if s_rep else "unavailable")

        m = compute_metrics_bundle(
            spend_usd=float(d.get("spend_usd", 0.0)),
            outcome_count=o_count,
            outcome_status=o_status,
            sec_num=s_num,
            sec_den=s_den,
            sec_status=s_status,
            objective=objective,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )
        arm["deliveries"].append(
            {
                "delivery": d,
                "scope": sc,
                "outcome_report": o_rep,
                "secondary_report": s_rep,
                "metrics": m,
            }
        )

    # Compute naive pooled summary per arm (LLM evaluates assignment_method to decide if pooling is valid)
    for comp in by_comp.values():
        for arm in comp["arms"].values():
            ds = arm["deliveries"]
            total_spend = round(sum(float(x["delivery"].get("spend_usd", 0.0)) for x in ds), 2)
            total_imp = sum(int(x["delivery"].get("impressions", 0)) for x in ds)
            total_clicks = sum(int(x["delivery"].get("clicks", 0)) for x in ds)
            all_out_confirmed = all(x["metrics"]["primary"]["status"] != "pending" and x["metrics"]["qualifying_outcomes"] is not None for x in ds)
            all_sec_confirmed = all(x["metrics"]["secondary"]["status"] == "confirmed" for x in ds)
            pooled_out = sum(x["metrics"]["qualifying_outcomes"] for x in ds) if all_out_confirmed else None
            pooled_snum = sum(x["metrics"]["diagnostics"]["secondary_numerator"] for x in ds) if all_sec_confirmed else None
            pooled_sden = sum(x["metrics"]["diagnostics"]["secondary_denominator"] for x in ds) if all_sec_confirmed else None
            arm["pooled_summary"] = {
                "delivery_ids": [x["delivery"].get("delivery_id") for x in ds],
                "total_spend_usd": total_spend,
                "total_impressions": total_imp,
                "total_clicks": total_clicks,
                "pooled_metrics": compute_metrics_bundle(
                    spend_usd=total_spend,
                    outcome_count=pooled_out,
                    outcome_status="confirmed" if pooled_out is not None else "pending",
                    sec_num=pooled_snum,
                    sec_den=pooled_sden,
                    sec_status="confirmed" if pooled_snum is not None else "pending",
                    objective=objective,
                    secondary_metric=secondary_metric,
                    secondary_operator=secondary_operator,
                    secondary_limit_pct=secondary_limit_pct,
                    outcome_value_usd=outcome_value_usd,
                    incentive_cost_usd=incentive_cost_usd,
                ),
            }
        comp["arms"] = list(comp["arms"].values())

    return list(by_comp.values())


def get_reference_delivery(delivery_id: str, as_of: str) -> dict[str, Any] | None:
    """Retrieve a specific delivery (often a peer or historical reference extract)."""
    con_d = _connect("delivery_report.sqlite")
    d = con_d.execute("SELECT * FROM delivery_report WHERE delivery_id = ?", (delivery_id,)).fetchone()
    con_d.close()
    if not d:
        return None
    d_dict = dict(d)
    if d_dict["delivery_date"] > as_of:
        return {"delivery_id": delivery_id, "available_by_cutoff": False, "delivery_date": d_dict["delivery_date"]}

    con_sc = _connect("case_scopes.sqlite")
    sc = con_sc.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (d_dict["scope_id"],)).fetchone()
    con_sc.close()

    con_a = _connect("ads.sqlite")
    ad = con_a.execute("SELECT * FROM ads WHERE ad_id = ?", (d_dict["ad_id"],)).fetchone()
    con_a.close()

    con_o = _connect("outcome_reports.sqlite")
    outs = _latest_outcome_reports(con_o, [delivery_id], as_of).get(delivery_id, {})
    con_o.close()

    con_s = _connect("secondary_reports.sqlite")
    secs = _latest_secondary_reports(con_s, [delivery_id], as_of).get(delivery_id, {})
    con_s.close()

    vsegs = _video_segments_for_deliveries([delivery_id], as_of).get(delivery_id, [])
    return {
        "available_by_cutoff": True,
        "delivery": d_dict,
        "scope": dict(sc) if sc else None,
        "ad": dict(ad) if ad else None,
        "outcomes": list(outs.values()),
        "secondary_reports": list(secs.values()),
        "video_segments": vsegs,
    }


def collect_valid_source_ids(bundle: dict[str, Any]) -> set[str]:
    """Collect all valid source_ids present in a case evidence bundle."""
    ids: set[str] = {bundle["request"]["case_id"], bundle["request"]["campaign_id"]}
    for sc in bundle["scopes"]:
        ids.add(sc["scope_id"])
    for item in bundle["deliveries"]:
        ids.add(item["delivery"]["delivery_id"])
        if item["ad"].get("ad_id"):
            ids.add(item["ad"]["ad_id"])
        if item["primary_outcome_report"]:
            ids.add(item["primary_outcome_report"]["report_id"])
        for rep in item["funnel_reports"] + item["other_outcome_reports"]:
            ids.add(rep["report_id"])
        if item["secondary_report"]:
            ids.add(item["secondary_report"]["report_id"])
        for rep in item["other_secondary_reports"]:
            ids.add(rep["report_id"])
        if item["ad_limit"]:
            ids.add(item["ad_limit"]["limit_id"])
        for lim in item.get("upcoming_ad_limits", []):
            ids.add(lim["limit_id"])
        for vs in item["video_segments"]:
            ids.add(vs["segment_report_id"])
    for lim in bundle.get("extra_active_limits", []):
        ids.add(lim["limit_id"])
    for ab in bundle["ab_tests"]:
        ids.add(ab["comparison_id"])
        for arm in ab["arms"]:
            ids.add(arm["arm_id"])
            for x in arm["deliveries"]:
                if x["delivery"].get("delivery_id"):
                    ids.add(x["delivery"]["delivery_id"])
                if x["delivery"].get("ad_id"):
                    ids.add(x["delivery"]["ad_id"])
                if x["delivery"].get("scope_id"):
                    ids.add(x["delivery"]["scope_id"])
                if x.get("outcome_report"):
                    ids.add(x["outcome_report"]["report_id"])
                if x.get("secondary_report"):
                    ids.add(x["secondary_report"]["report_id"])
    for ref in bundle["reference_deliveries"] + bundle.get("peer_deliveries", []):
        if ref.get("available_by_cutoff"):
            ids.add(ref["delivery"]["delivery_id"])
            if ref.get("scope"):
                ids.add(ref["scope"]["scope_id"])
            if ref.get("ad"):
                ids.add(ref["ad"]["ad_id"])
            for rep in ref.get("outcomes", []):
                ids.add(rep["report_id"])
            for rep in ref.get("secondary_reports", []):
                ids.add(rep["report_id"])
            for vs in ref.get("video_segments", []):
                ids.add(vs["segment_report_id"])
    for ad in bundle["campaign_ads"]:
        ids.add(ad["ad_id"])
    return ids


def verify_plan_deterministically(
    plan: dict[str, Any], bundle: dict[str, Any]
) -> list[str]:
    """Verify structural, mathematical, eligibility, and constraint invariants on a plan."""
    errors: list[str] = []
    req = bundle["request"]
    budget = float(req["budget_usd"])

    required_array_cols = [
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ]
    for col in required_array_cols:
        if not isinstance(plan.get(col), list):
            errors.append(f"{col} must be a JSON array")

    if not isinstance(plan.get("rationale"), str) or not plan["rationale"].strip():
        errors.append("rationale must be a non-empty string")

    unalloc = _parse_float(plan.get("unallocated_budget_usd"))
    if unalloc is None or unalloc < -1e-6:
        errors.append(f"unallocated_budget_usd must be a non-negative number, got {plan.get('unallocated_budget_usd')}")

    if errors:
        return errors

    scope_map = {s["scope_id"]: s for s in bundle["scopes"]}
    ad_map = {a["ad_id"]: a for a in bundle["campaign_ads"]}

    # Build lookup of best delivery metrics and active limits per (scope_id, ad_id)
    deliv_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in bundle["deliveries"]:
        key = (item["delivery"]["scope_id"], item["delivery"]["ad_id"])
        deliv_by_pair.setdefault(key, []).append(item)

    scope_spend: dict[str, float] = {}
    total_alloc = 0.0

    for idx, alloc in enumerate(plan["allocations_json"]):
        if not isinstance(alloc, dict):
            errors.append(f"allocations_json[{idx}] must be an object")
            continue
        ad_id = alloc.get("ad_variant_id")
        sc_obj = alloc.get("scope")
        sc_id = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None
        amt = _parse_float(alloc.get("allocation_usd"))

        if ad_id not in ad_map:
            errors.append(f"Allocation {idx}: unknown ad_variant_id '{ad_id}' for {req['campaign_id']}")
            continue
        if ad_map[ad_id]["ad_source"] != "campaign":
            errors.append(f"Allocation {idx}: cannot fund peer ad '{ad_id}'")
        if sc_id not in scope_map:
            errors.append(f"Allocation {idx}: scope '{sc_id}' does not belong to {req['case_id']}")
            continue
        if scope_map[sc_id]["eligible"] != 1:
            errors.append(f"Allocation {idx}: scope '{sc_id}' is not eligible (eligible={scope_map[sc_id]['eligible']})")
        if amt is None or amt <= 0:
            errors.append(f"Allocation {idx}: allocation_usd must be > 0, got {amt}")
            continue

        total_alloc += amt
        scope_spend[sc_id] = scope_spend.get(sc_id, 0.0) + amt

        # Check active ad_limit
        pair_items = deliv_by_pair.get((sc_id, ad_id), [])
        active_lims = [it["ad_limit"] for it in pair_items if it.get("ad_limit")]
        for extra in bundle.get("extra_active_limits", []):
            if extra["scope_id"] == sc_id and extra["ad_id"] == ad_id:
                active_lims.append(extra)
        if active_lims:
            lim = active_lims[-1]
            if lim.get("max_spend_usd") is not None and amt > float(lim["max_spend_usd"]) + 1e-6:
                errors.append(
                    f"Allocation {idx}: ({ad_id}, {sc_id}) amount ${amt} exceeds active ad limit "
                    f"${lim['max_spend_usd']} ({lim['limit_id']}: {lim['reason']})"
                )

        # Check secondary metric passes on confirmed evidence (unless explicitly reservation/unproven?)
        if pair_items:
            meets_list = [
                it["computed_metrics"]["secondary"]["meets_limit"] for it in pair_items
            ]
            statuses = [it["computed_metrics"]["secondary"]["status"] for it in pair_items]
            if any(m is False for m in meets_list):
                errors.append(
                    f"Allocation {idx}: ({ad_id}, {sc_id}) fails secondary limit "
                    f"({secondary_metric_str(pair_items[0]['computed_metrics'])})"
                )
            elif all(st == "pending" for st in statuses):
                errors.append(
                    f"Allocation {idx}: ({ad_id}, {sc_id}) secondary metric is pending at cutoff {req['as_of']}"
                )
            elif all(st == "unavailable" for st in statuses):
                errors.append(
                    f"Allocation {idx}: ({ad_id}, {sc_id}) secondary metric is unavailable at cutoff {req['as_of']}"
                )
            # Check primary outcome is not pending/unavailable
            p_statuses = [it["computed_metrics"]["primary"]["status"] for it in pair_items]
            if all(st in ("pending", "unavailable") for st in p_statuses):
                errors.append(
                    f"Allocation {idx}: ({ad_id}, {sc_id}) primary metric is {p_statuses[0]} at cutoff {req['as_of']}"
                )

    for sc_id, sc_total in scope_spend.items():
        cap = scope_map[sc_id].get("max_spend_usd")
        if cap is not None and sc_total > float(cap) + 1e-6:
            errors.append(f"Scope {sc_id} total allocation ${sc_total} exceeds scope cap ${cap}")

    if unalloc is not None and abs((total_alloc + unalloc) - budget) > 1e-4:
        errors.append(
            f"Budget mismatch: sum(allocations)={total_alloc} + unallocated={unalloc} != budget={budget}"
        )

    # Validate source_ids in evidence_refs_json
    valid_ids = collect_valid_source_ids(bundle)
    for idx, ref in enumerate(plan["evidence_refs_json"]):
        if not isinstance(ref, dict):
            errors.append(f"evidence_refs_json[{idx}] must be an object")
            continue
        sid = ref.get("source_id")
        if sid not in valid_ids:
            errors.append(f"evidence_refs_json[{idx}] cites unknown/future source_id '{sid}'")

    return errors


def secondary_metric_str(metrics: dict[str, Any]) -> str:
    sec = metrics["secondary"]
    return f"{sec['name']}={sec['value']}% {sec['operator']} {sec['limit']}%"
