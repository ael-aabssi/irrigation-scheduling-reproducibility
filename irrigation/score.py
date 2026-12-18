"""Signed flux decomposition and symmetric, unrounded stage comparisons."""

STAGES = ("winter_induction", "spring", "fruit_enlargement", "maturation")


def classify(stage, storage, margin):
    if min(stage) >= -margin and max(stage) > margin and storage >= -margin:
        return "candidate"
    if max(stage) <= margin and min(stage) < -margin and storage <= margin:
        return "control"
    if max(map(abs, stage)) <= margin and abs(storage) <= margin:
        return "tie"
    return "trade-off"


def compare(a, b):
    stage = [a[s] - b[s] for s in STAGES]
    end = a["end_mm"] - b["end_mm"]
    t = a["T_mm"] - b["T_mm"]
    evap = b["E_mm"] - a["E_mm"]
    drainage = b["D_mm"] - a["D_mm"]
    assert (
        abs(a["applied_mm"] - b["applied_mm"]) < 1e-7
        and abs(a["scoring_start_storage_mm"] - b["scoring_start_storage_mm"]) < 1e-7
    )
    assert abs(t - sum(stage)) < 1e-7 and abs(t + end - evap - drainage) < 1e-7
    row = dict(
        delta_T_mm=t,
        storage_drawdown_contribution_mm=-end,
        avoided_B3_evaporation_conditional_mm=evap,
        avoided_drainage_mm=drainage,
        conditional_evaporation_share_pct=100 * evap / t if t > 1e-7 else None,
        candidate_return_mm=a["return_mm"],
        control_return_mm=b["return_mm"],
        delta_return_mm=a["return_mm"] - b["return_mm"],
        end_storage_vs_control_mm=end,
        passes_end_storage_2mm=end >= -2,
    )
    for who, summary in (("candidate", a), ("control", b)):
        # Match the development table's exploratory starting-storage comparison.
        change = summary["season_start_change_mm"]
        row[who + "_end_minus_start_mm"] = change
        row[who + "_passes_exploratory_start_check"] = change >= -2
    row.update({s + "_delta_T_mm": x for s, x in zip(STAGES, stage)})
    for m in (1, 2, 5):
        winner = classify(stage, end, m)
        row[f"dominance_{m}mm"] = winner
        direction = {"candidate": 1, "control": -1}.get(winner, 0)
        excess = max(direction * x for x in stage) - m if direction else None
        row[f"exploratory_net_positive_{m}mm"] = winner if direction * t > m else "neither"
        row[f"fragile_stage_gain_{m}mm"] = excess <= 1 if direction else None
        row[f"deciding_gain_excess_mm_at_{m}mm"] = excess
    return row
