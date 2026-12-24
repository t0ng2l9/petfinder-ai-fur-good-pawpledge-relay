"""Budget allocation optimizer + transparent abuse-risk scoring.

Allocation is greedy marginal-utility: each ringgit goes where
(match propensity x urgency weight x funding-gap pressure) is highest,
subject to (a) never overfunding a need, (b) a per-rescuer diversity
cap so one rescuer cannot absorb the whole budget, and (c) a minimum
meaningful pledge. Greedy is not globally optimal; we say so in the
writeup and bound the loss by the small need count in practice.
"""
from __future__ import annotations

import re


def allocate(budget_rm, needs, match_scores, success_probs,
             cap_fraction=0.45, min_pledge_rm=5.0, match_multiplier=1.0):
    """needs: dicts with id, rescuer_id, amount_rm, pledged_rm, days_left.

    Returns list of allocation dicts; total donor spend <= budget.
    match_multiplier models a sponsor matching pool (donor pays 1x,
    need receives multiplier x) without changing donor cost.
    """
    budget = max(0.0, float(budget_rm))
    remaining = budget
    per_rescuer: dict[str, float] = {}
    cap = budget * cap_fraction if budget > 0 else 0.0
    scored = []
    for need in needs:
        gap = max(0.0, float(need["amount_rm"]) - float(need.get("pledged_rm", 0)))
        if gap <= 0:
            continue
        days = max(0.0, float(need.get("days_left", 14)))
        urgency_w = 1.0 + 1.6 / (1.0 + days)          # deadline pressure
        gap_pressure = 1.0 + 0.5 * min(1.0, gap / max(1.0, float(need["amount_rm"])))
        # Prefer needs the model thinks can actually close, but do not
        # abandon hard cases: floor the success factor at 0.35.
        success_w = 0.35 + 0.65 * float(success_probs.get(need["id"], 0.5))
        utility = float(match_scores.get(need["id"], 0.3)) * urgency_w * gap_pressure * success_w
        scored.append((utility, need, gap))
    scored.sort(key=lambda t: -t[0])

    out = []
    for utility, need, gap in scored:
        if remaining < min_pledge_rm:
            break
        rescuer = str(need.get("rescuer_id", need["id"]))
        room_cap = cap - per_rescuer.get(rescuer, 0.0)
        # Donor cost to fully close the gap under matching:
        donor_to_close = gap / max(1.0, match_multiplier)
        give = min(remaining, donor_to_close, room_cap)
        if give < min_pledge_rm:
            continue
        give = round(give, 2)
        received = round(give * match_multiplier, 2)
        per_rescuer[rescuer] = per_rescuer.get(rescuer, 0.0) + give
        remaining = round(remaining - give, 2)
        out.append({
            "need_id": need["id"], "rescuer_id": rescuer,
            "donor_rm": give, "received_rm": received,
            "utility": round(utility, 4),
            "match_score": round(float(match_scores.get(need["id"], 0)), 4),
            "success_prob": round(float(success_probs.get(need["id"], 0)), 4),
            "closes_gap": received >= gap - 0.01,
            "care_days_funded": round(received / max(1.0, float(need.get("cost_per_day_rm", 12))), 1),
        })
    return {"allocations": out, "donor_total_rm": round(budget - remaining, 2),
            "unallocated_rm": remaining,
            "received_total_rm": round(sum(a["received_rm"] for a in out), 2),
            "care_days_total": round(sum(a["care_days_funded"] for a in out), 1)}


def _norm_text(s: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


def abuse_risk(need: dict, existing_needs=()) -> dict:
    """Transparent rule score 0-100 with human-readable reasons.

    This is a triage flag for human review, never an auto-rejection:
    new rescuers legitimately look 'risky' to rules like these.
    """
    score, reasons = 0, []
    amount = float(need.get("amount_rm", 0))
    desc = str(need.get("description", ""))
    if not need.get("verified"):
        score += 22; reasons.append("rescuer identity not yet verified (+22)")
    if amount > 3000:
        score += 16; reasons.append("amount above RM3,000 needs itemised quote (+16)")
    if amount > 0 and amount % 1000 == 0:
        score += 6; reasons.append("suspiciously round amount (+6)")
    if len(desc) < 80:
        score += 14; reasons.append("description under 80 characters (+14)")
    if int(need.get("photo_amt", 0)) == 0:
        score += 14; reasons.append("no photos attached (+14)")
    if float(need.get("updates_per_week", 0)) == 0:
        score += 8; reasons.append("no update cadence promised (+8)")
    if float(need.get("prior_success_rate", 0.5)) < 0.25 and float(need.get("rescuer_tenure_months", 0)) > 12:
        score += 10; reasons.append("long tenure but low completion history (+10)")
    words = _norm_text(desc)
    for other in existing_needs:
        if other.get("id") == need.get("id"):
            continue
        ow = _norm_text(str(other.get("description", "")))
        if words and ow:
            jaccard = len(words & ow) / len(words | ow)
            if jaccard > 0.75:
                score += 20
                reasons.append(f"description near-duplicate of {other.get('id')} (+20)")
                break
    score = min(100, score)
    band = "low" if score < 30 else ("review" if score < 55 else "hold-for-review")
    return {"score": score, "band": band, "reasons": reasons or ["no rule triggered"]}
