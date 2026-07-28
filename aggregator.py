"""
Step 5: Test Suite Aggregator & A/B Comparison Engine.
Turns a list of per-case verdicts into macro metrics, and compares two
configs (e.g. prompt v1 vs v2, or model A vs B) to declare a winner.
"""
import numpy as np
import pandas as pd


def pointwise_suite_report(results: list[dict]) -> dict:
    """
    results: list of {"case_id": str, "verdict": PointwiseVerdict-as-dict, "cost_usd": float}
    """
    rows = []
    for r in results:
        v = r["verdict"]
        row = {"case_id": r["case_id"], "overall_score": v["overall_score"],
               "verdict": v["verdict"], "confidence": v["confidence"], "cost_usd": r["cost_usd"]}
        for cs in v["criteria_scores"]:
            row[f"score_{cs['criterion']}"] = cs["score"]
        rows.append(row)
    df = pd.DataFrame(rows)

    criterion_cols = [c for c in df.columns if c.startswith("score_")]
    report = {
        "n_cases": len(df),
        "pass_rate": float((df["verdict"] == "pass").mean()) if len(df) else 0.0,
        "fail_rate": float((df["verdict"] == "fail").mean()) if len(df) else 0.0,
        "borderline_rate": float((df["verdict"] == "borderline").mean()) if len(df) else 0.0,
        "mean_overall_score": float(df["overall_score"].mean()) if len(df) else 0.0,
        "mean_confidence": float(df["confidence"].mean()) if len(df) else 0.0,
        "mean_scores_per_criterion": {c.replace("score_", ""): float(df[c].mean()) for c in criterion_cols},
        "total_cost_usd": float(df["cost_usd"].sum()) if len(df) else 0.0,
    }
    return report


def pairwise_suite_report(bias_checked_results: list[dict]) -> dict:
    """
    bias_checked_results: list of dicts as returned by judge_pairwise_bias_checked,
    each also tagged with "case_id".
    """
    n = len(bias_checked_results)
    if n == 0:
        return {"n_cases": 0}

    wins_a = sum(1 for r in bias_checked_results if r["resolved_winner"] == "A")
    wins_b = sum(1 for r in bias_checked_results if r["resolved_winner"] == "B")
    ties = sum(1 for r in bias_checked_results if r["resolved_winner"] == "tie")
    flips = sum(1 for r in bias_checked_results if r["flipped"])

    return {
        "n_cases": n,
        "win_rate_a": wins_a / n,
        "win_rate_b": wins_b / n,
        "tie_rate": ties / n,
        "position_bias_flip_rate": flips / n,
        "total_cost_usd": sum(r["cost_usd"] for r in bias_checked_results),
    }


def compare_configs_ab(report_v1: dict, report_v2: dict, metric: str = "mean_overall_score") -> dict:
    """
    Step 5: declare a statistical winner between two pointwise suite reports
    (e.g. baseline prompt vs optimized prompt, or model A vs model B run
    through the SAME pointwise rubric).

    Uses a simple two-proportion-style effect size + pass-rate delta since we
    typically don't have paired per-case data here; for a more rigorous test
    with paired cases, see `compare_configs_paired`.
    """
    delta = report_v2[metric] - report_v1[metric]
    pass_rate_delta = report_v2["pass_rate"] - report_v1["pass_rate"]

    if abs(delta) < 0.05 and abs(pass_rate_delta) < 0.02:
        winner = "tie"
    else:
        winner = "v2" if delta > 0 else "v1"

    return {
        "metric_used": metric,
        "v1_value": report_v1[metric],
        "v2_value": report_v2[metric],
        "delta": delta,
        "pass_rate_v1": report_v1["pass_rate"],
        "pass_rate_v2": report_v2["pass_rate"],
        "pass_rate_delta": pass_rate_delta,
        "winner": winner,
    }


def compare_configs_paired(scores_v1: list[float], scores_v2: list[float]) -> dict:
    """
    Paired comparison when the SAME test cases were scored under both configs.
    Uses a paired t-test style summary (mean diff, std, simple significance
    heuristic) without requiring scipy.
    """
    a = np.array(scores_v1, dtype=float)
    b = np.array(scores_v2, dtype=float)
    assert len(a) == len(b), "paired comparison requires equal-length, matched score lists"

    diffs = b - a
    mean_diff = float(diffs.mean())
    std_diff = float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0
    n = len(diffs)
    se = std_diff / np.sqrt(n) if n > 1 and std_diff > 0 else 1e-9
    t_stat = mean_diff / se if se else 0.0

    # crude significance heuristic: |t| > 2 roughly ~p<0.05 for n>=~10
    significant = abs(t_stat) > 2.0 and n >= 8

    if significant:
        winner = "v2" if mean_diff > 0 else "v1"
    else:
        winner = "tie / not statistically significant"

    return {
        "n_paired_cases": n,
        "mean_diff_v2_minus_v1": mean_diff,
        "std_diff": std_diff,
        "t_stat_approx": float(t_stat),
        "significant_at_p05_approx": bool(significant),
        "winner": winner,
    }
