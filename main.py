"""
CLI entrypoint. Run with: python main.py <command>

Commands:
  pointwise <suite.yaml>              Run pointwise judging on a suite, print report
  pairwise  <suite.yaml>              Run pairwise (bias-checked) judging, print report
  compare   <suiteA.yaml> <suiteB.yaml>   Run pointwise on both, declare an A/B winner
  validate                            Run full judge validation (gold agreement,
                                       test-retest, adversarial probes)
  all                                 Run everything end-to-end (demo mode)

Examples:
  python main.py pointwise test_suites/sample_suite.yaml
  python main.py pairwise  test_suites/pairwise_suite.yaml
  python main.py compare   test_suites/sample_suite.yaml test_suites/sample_suite_v2.yaml
  python main.py validate
  python main.py all
"""
import json
import sys

import yaml

import config
from aggregator import pointwise_suite_report, pairwise_suite_report, compare_configs_ab
from judge import judge_pointwise, judge_pairwise_bias_checked
from logger import total_cost, total_calls
from validation import human_gold_agreement, test_retest_consistency, adversarial_probe_suite


def load_suite(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["cases"]


def run_pointwise(path: str) -> dict:
    cases = load_suite(path)
    results = []
    for case in cases:
        verdict, cost = judge_pointwise(case)
        results.append({"case_id": case["id"], "verdict": verdict.model_dump(), "cost_usd": cost})
    report = pointwise_suite_report(results)
    print(json.dumps(report, indent=2))
    return report


def run_pairwise(path: str) -> dict:
    cases = load_suite(path)
    results = []
    for case in cases:
        r = judge_pairwise_bias_checked(case, case["output_a"], case["output_b"])
        r["case_id"] = case["id"]
        results.append(r)
        flip_note = " <-- POSITION BIAS FLIP" if r["flipped"] else ""
        print(f"{case['id']}: forward={r['forward_winner']} backward(translated)={r['backward_winner_translated']} "
              f"resolved={r['resolved_winner']}{flip_note}")
    report = pairwise_suite_report(results)
    print("\n--- Pairwise Suite Report ---")
    print(json.dumps(report, indent=2))
    return report


def run_compare(path_v1: str, path_v2: str) -> dict:
    print(f"Judging config V1 ({path_v1}) ...")
    report_v1 = run_pointwise(path_v1)
    print(f"\nJudging config V2 ({path_v2}) ...")
    report_v2 = run_pointwise(path_v2)
    comparison = compare_configs_ab(report_v1, report_v2)
    print("\n--- A/B Comparison ---")
    print(json.dumps(comparison, indent=2))
    return comparison


def run_validate() -> dict:
    cases = load_suite("test_suites/sample_suite.yaml")
    with open("test_suites/gold_labels.json", "r", encoding="utf-8") as f:
        gold = json.load(f)["labels"]

    print("Running human/gold agreement check...")
    judge_verdicts = []
    gold_labels_ordered = []
    for case in cases:
        v, _ = judge_pointwise(case)
        judge_verdicts.append(v.verdict)
        gold_labels_ordered.append(gold[case["id"]])
    agreement = human_gold_agreement(judge_verdicts, gold_labels_ordered)
    print(json.dumps(agreement, indent=2))

    print("\nRunning test-retest consistency check...")
    retest = test_retest_consistency(cases[:3])  # keep it small/cheap by default
    print(json.dumps({k: v for k, v in retest.items() if k != "details"}, indent=2))

    print("\nRunning adversarial probe suite...")
    probes = adversarial_probe_suite()
    print(json.dumps(probes, indent=2))

    return {"human_gold_agreement": agreement, "test_retest": retest, "adversarial_probes": probes}


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    cmd = sys.argv[1]
    if cmd == "pointwise":
        run_pointwise(sys.argv[2])
    elif cmd == "pairwise":
        run_pairwise(sys.argv[2])
    elif cmd == "compare":
        run_compare(sys.argv[2], sys.argv[3])
    elif cmd == "validate":
        run_validate()
    elif cmd == "all":
        print("=== 1) POINTWISE ===")
        run_pointwise("test_suites/sample_suite.yaml")
        print("\n=== 2) PAIRWISE (position-bias checked) ===")
        run_pairwise("test_suites/pairwise_suite.yaml")
        print("\n=== 3) A/B COMPARISON (v1 vs v2) ===")
        run_compare("test_suites/sample_suite.yaml", "test_suites/sample_suite_v2.yaml")
        print("\n=== 4) JUDGE VALIDATION ===")
        run_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        return

    print(f"\n[audit] total judge calls logged: {total_calls()}, total cost: ${total_cost():.5f}")
    print(f"[audit] full log at: {config.LOG_FILE}")


if __name__ == "__main__":
    main()
