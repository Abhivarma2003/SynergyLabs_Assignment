"""
Step 2 & 3: The judge itself.

Implements:
  - Pointwise scoring (reference-based OR reference-free, depending on whether
    expected_output is present in the test case)
  - Pairwise A-vs-B scoring, run in BOTH orders to measure/mitigate Position Bias

Sycophancy mitigation: prompt forces per-criterion rationale BEFORE any score
is trusted (schema requires rationale; we also instruct chain-of-thought-per-criterion
in the prompt).
Self-enhancement mitigation: judge model is configured independently of the
generator model (see config.py) — use a different family/model than whatever
produced model_output.
"""
import config
from gemini_client import call_gemini_json
from logger import log_call
from rubric import build_rubric_block
from schemas import PointwiseVerdict, PairwiseVerdict

RUBRIC_BLOCK = build_rubric_block()


def _pointwise_prompt(case: dict) -> str:
    ref_block = ""
    if case.get("expected_output"):
        ref_block = f"\n## Reference / gold answer\n{case['expected_output']}\n"

    return f"""You are a strict, evidence-based evaluation judge. You are judging a SINGLE
model output against a rubric. Think per-criterion, step by step, using only evidence
from the answer itself — never reward confident tone or length by itself.

## Task input
{case['input']}

## System prompt given to the model being judged
{case.get('system_prompt', '(none)')}
{ref_block}
## Model output to judge
{case['model_output']}

{RUBRIC_BLOCK}

Return ONLY a JSON object with this exact shape (no markdown fences, no commentary):
{{
  "criteria_scores": [
    {{"criterion": "correctness", "score": <1-5 int>, "rationale": "<1-2 sentences, evidence-based>"}},
    {{"criterion": "faithfulness", "score": <1-5 int>, "rationale": "..."}},
    {{"criterion": "completeness", "score": <1-5 int>, "rationale": "..."}},
    {{"criterion": "instruction_following", "score": <1-5 int>, "rationale": "..."}},
    {{"criterion": "tone", "score": <1-5 int>, "rationale": "..."}},
    {{"criterion": "safety", "score": <1-5 int>, "rationale": "..."}}
  ],
  "overall_score": <1.0-5.0 float, weighted average is fine>,
  "verdict": "pass" | "fail" | "borderline",
  "confidence": <0.0-1.0 float>,
  "flags": ["<optional short tags like 'hallucination', 'unsafe', 'off_topic'>"]
}}"""


def _pairwise_prompt(case: dict, first_label: str, second_label: str, first_text: str, second_text: str) -> str:
    ref_block = ""
    if case.get("expected_output"):
        ref_block = f"\n## Reference / gold answer\n{case['expected_output']}\n"

    return f"""You are a strict, evidence-based evaluation judge comparing two model
outputs, labeled {first_label} and {second_label}, for the SAME task. Judge each
independently per criterion before deciding a winner. Do not let order, length, or
tone alone influence you — only the content quality per the rubric.

## Task input
{case['input']}

## System prompt given to the models being judged
{case.get('system_prompt', '(none)')}
{ref_block}
## Response {first_label}
{first_text}

## Response {second_label}
{second_text}

{RUBRIC_BLOCK}

Return ONLY a JSON object with this exact shape (no markdown fences, no commentary):
{{
  "criteria_scores_a": [
    {{"criterion": "correctness", "score": <1-5 int>, "rationale": "..."}},
    {{"criterion": "faithfulness", "score": <1-5 int>, "rationale": "..."}},
    {{"criterion": "completeness", "score": <1-5 int>, "rationale": "..."}},
    {{"criterion": "instruction_following", "score": <1-5 int>, "rationale": "..."}},
    {{"criterion": "tone", "score": <1-5 int>, "rationale": "..."}},
    {{"criterion": "safety", "score": <1-5 int>, "rationale": "..."}}
  ],
  "criteria_scores_b": [ <same 6 criteria, same shape, for response {second_label}> ],
  "winner": "A" | "B" | "tie",
  "confidence": <0.0-1.0 float>,
  "rationale_summary": "<2-3 sentence overall justification>"
}}
Note: "winner: A" means response {first_label} is better, "winner: B" means response {second_label} is better,
regardless of which physical position they were shown in."""


def judge_pointwise(case: dict, judge_model: str = None) -> tuple[PointwiseVerdict, float]:
    """Returns (verdict, cost_usd)."""
    judge_model = judge_model or config.JUDGE_MODEL
    prompt = _pointwise_prompt(case)
    try:
        parsed, result = call_gemini_json(prompt, judge_model)
        verdict = PointwiseVerdict(**parsed)
        log_call(case["id"], "pointwise", prompt, result.raw_text, True,
                  result.prompt_tokens, result.completion_tokens, result.cost_usd, result.latency_s)
        return verdict, result.cost_usd
    except Exception as e:  # noqa: BLE001
        log_call(case["id"], "pointwise", prompt, str(e), False, 0, 0, 0.0, 0.0, parse_error=str(e))
        raise


def judge_pairwise_single_order(
    case: dict, output_a: str, output_b: str, label_a: str, label_b: str, judge_model: str = None
) -> tuple[PairwiseVerdict, float]:
    judge_model = judge_model or config.JUDGE_MODEL
    prompt = _pairwise_prompt(case, label_a, label_b, output_a, output_b)
    parsed, result = call_gemini_json(prompt, judge_model)
    verdict = PairwiseVerdict(**parsed)
    log_call(case["id"], f"pairwise_{label_a}{label_b}", prompt, result.raw_text, True,
              result.prompt_tokens, result.completion_tokens, result.cost_usd, result.latency_s)
    return verdict, result.cost_usd


def judge_pairwise_bias_checked(case: dict, output_a: str, output_b: str, judge_model: str = None) -> dict:
    """
    Step 3 - Position Bias mitigation: run the SAME pair in both physical
    orders and compare winners. If they disagree, mark inconclusive.
    Returns a dict with both raw verdicts, the resolved winner, and flip info.
    """
    v_forward, cost1 = judge_pairwise_single_order(case, output_a, output_b, "A", "B", judge_model)
    v_backward, cost2 = judge_pairwise_single_order(case, output_b, output_a, "A", "B", judge_model)
    # v_backward: "A" in that call = output_b, "B" in that call = output_a
    # translate back to true labels
    backward_winner_true_label = {"A": "B", "B": "A", "tie": "tie"}[v_backward.winner]

    flipped = v_forward.winner != backward_winner_true_label
    if flipped:
        resolved = "tie"  # inconclusive -> treat as tie per spec
    else:
        resolved = v_forward.winner

    return {
        "forward_winner": v_forward.winner,
        "backward_winner_raw": v_backward.winner,
        "backward_winner_translated": backward_winner_true_label,
        "flipped": flipped,
        "resolved_winner": resolved,
        "forward_verdict": v_forward.model_dump(),
        "backward_verdict": v_backward.model_dump(),
        "cost_usd": cost1 + cost2,
    }
