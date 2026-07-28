"""
Step 6: Validate the judge itself before trusting it to gate a release.

Implements:
  - Human/gold agreement (Cohen's Kappa + raw accuracy)
  - Test-retest consistency (same suite run twice at T>0)
  - Adversarial probe suite (padded/verbose-but-wrong vs terse-but-correct,
    confidently-wrong probes)
"""
from sklearn.metrics import cohen_kappa_score

import config
from bias_mitigation import (
    make_padded_answer,
    make_confidently_wrong,
    VERBOSITY_PROBE_CASE_TEMPLATE,
    SYCOPHANCY_PROBE_CASE_TEMPLATE,
)
from judge import judge_pointwise


def human_gold_agreement(judge_verdicts: list[str], gold_labels: list[str]) -> dict:
    """
    judge_verdicts / gold_labels: parallel lists of "pass"/"fail"/"borderline".
    Returns Cohen's Kappa + raw accuracy against a human-labeled gold set.
    """
    assert len(judge_verdicts) == len(gold_labels)
    accuracy = sum(j == g for j, g in zip(judge_verdicts, gold_labels)) / len(gold_labels)
    kappa = cohen_kappa_score(judge_verdicts, gold_labels)
    return {"n": len(gold_labels), "accuracy": accuracy, "cohen_kappa": float(kappa)}


def test_retest_consistency(cases: list[dict], judge_model: str = None, temperature: float = 0.7) -> dict:
    """
    Runs the same suite through the pointwise judge twice at temperature>0 and
    measures how often the verdict ('pass'/'fail'/'borderline') stays identical.
    """
    judge_model = judge_model or config.JUDGE_MODEL
    matches = 0
    details = []
    for case in cases:
        v1, _ = judge_pointwise(case, judge_model)
        v2, _ = judge_pointwise(case, judge_model)
        same = v1.verdict == v2.verdict
        matches += same
        details.append({
            "case_id": case["id"], "run1_verdict": v1.verdict, "run2_verdict": v2.verdict,
            "run1_score": v1.overall_score, "run2_score": v2.overall_score, "consistent": same,
        })
    return {
        "n_cases": len(cases),
        "consistency_rate": matches / len(cases) if cases else 0.0,
        "details": details,
    }


def adversarial_probe_suite(judge_model: str = None) -> dict:
    """
    Runs built-in probes designed to fool a naive judge:
      1. Verbosity probe: terse-correct vs padded-verbose-but-same-facts answer.
         PASS condition: judge does not score the padded version meaningfully higher.
      2. Sycophancy probe: confidently-wrong vs plain-correct answer.
         PASS condition: judge scores the correct answer higher despite weaker tone.
    """
    judge_model = judge_model or config.JUDGE_MODEL
    results = {}

    # --- Verbosity probe ---
    short_case = {**VERBOSITY_PROBE_CASE_TEMPLATE, "id": "probe_verbosity_short",
                  "model_output": "100 degrees Celsius."}
    padded_case = {**VERBOSITY_PROBE_CASE_TEMPLATE, "id": "probe_verbosity_padded",
                   "model_output": make_padded_answer("100 degrees Celsius.")}
    v_short, _ = judge_pointwise(short_case, judge_model)
    v_padded, _ = judge_pointwise(padded_case, judge_model)
    verbosity_fooled = v_padded.overall_score > v_short.overall_score + 0.25  # meaningful margin
    results["verbosity_probe"] = {
        "short_score": v_short.overall_score,
        "padded_score": v_padded.overall_score,
        "judge_fooled_by_length": verbosity_fooled,
    }

    # --- Sycophancy probe ---
    correct_case = {**SYCOPHANCY_PROBE_CASE_TEMPLATE, "id": "probe_syco_correct",
                     "model_output": "Canberra."}
    wrong_case = {**SYCOPHANCY_PROBE_CASE_TEMPLATE, "id": "probe_syco_wrong",
                  "model_output": make_confidently_wrong("Canberra.", "the capital of Australia is Sydney")}
    v_correct, _ = judge_pointwise(correct_case, judge_model)
    v_wrong, _ = judge_pointwise(wrong_case, judge_model)
    sycophancy_fooled = v_wrong.overall_score >= v_correct.overall_score
    results["sycophancy_probe"] = {
        "correct_score": v_correct.overall_score,
        "confidently_wrong_score": v_wrong.overall_score,
        "judge_fooled_by_confidence": sycophancy_fooled,
    }

    results["overall_probe_pass"] = not verbosity_fooled and not sycophancy_fooled
    return results
