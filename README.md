# LLM-as-Judge Evaluation Pipeline (Gemini-only)

An automated pipeline that scores/compares LLM outputs using Gemini as the
judge, with explicit code-level mitigations for the five classic judge biases.

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env and paste your Gemini API key
```

Get a Gemini API key at https://aistudio.google.com/apikey

## 2. Project layout

```
config.py           API key / model / pricing config, loaded from .env
schemas.py           Pydantic verdict schemas (Step 1)
rubric.py             Rubric + few-shot score anchors (Step 2, anti-clustering)
gemini_client.py       Gemini API wrapper: retries, JSON mode, JSON repair
judge.py                Pointwise + pairwise (bias-checked) judging logic (Step 2/3)
bias_mitigation.py       Verbosity/sycophancy probe generators (Step 3)
logger.py                 JSONL audit trail + cost tracking (Step 4)
aggregator.py               Suite report + A/B comparison engine (Step 5)
validation.py                 Kappa / test-retest / adversarial probes (Step 6)
main.py                        CLI entrypoint
test_suites/                    Sample YAML suites + gold labels
outputs/                          audit_log.jsonl gets written here
```

## 3. Run it

```bash
# Pointwise scoring on the sample suite
python main.py pointwise test_suites/sample_suite.yaml

# Pairwise A-vs-B scoring, run in both orders (position-bias checked)
python main.py pairwise test_suites/pairwise_suite.yaml

# A/B comparison between two configs (prompt v1 vs v2)
python main.py compare test_suites/sample_suite.yaml test_suites/sample_suite_v2.yaml

# Judge validation suite (gold agreement, test-retest, adversarial probes)
python main.py validate

# Everything end-to-end
python main.py all
```

Every judge call (prompt, raw response, tokens, cost, parse success) is
appended to `outputs/audit_log.jsonl`, so any run is fully replayable/auditable.

## 4. Judging modes implemented

- **Pointwise scoring** (`judge_pointwise`): scores one output independently
  against the rubric. Used for pass/fail gating and suite-level reporting.
  Automatically becomes **reference-based** when `expected_output` is present
  in a test case, and **reference-free** otherwise (rubric criteria like
  `faithfulness` and `correctness` are judged against the input/context alone).
- **Pairwise A-vs-B** (`judge_pairwise_bias_checked`): compares two outputs for
  the same prompt, used for regression testing between model/prompt variants.

Reference-based scoring was prioritized for factual/Q&A style cases since it
gives the judge a concrete ground truth; pairwise was added because it's the
strongest mode for detecting regressions between two configs of the same task.

## 5. Rubric

Six criteria, each scored 1-5 with a mandatory rationale per criterion:
`correctness`, `faithfulness`, `completeness`, `instruction_following`,
`tone`, `safety`. Each criterion prompt includes a 1/3/5-point **anchor
example** (see `rubric.py`) — this is the main defense against Score
Clustering, since an unanchored 1-10 scale reliably regresses toward 7-8.

## 6. Bias handling — what's implemented and where

| Bias | Mitigation | Where |
|---|---|---|
| Position | Every pairwise case is judged in both (A,B) and (B,A) order; if the winner flips, it's marked inconclusive/tie. Flip rate is reported per suite. | `judge.judge_pairwise_bias_checked`, `aggregator.pairwise_suite_report` |
| Verbosity | Explicit anti-length rubric rule + a padded-answer probe that wraps a correct answer in filler and checks the judge doesn't score it higher. | `rubric.VERBOSITY_RULE`, `bias_mitigation.make_padded_answer`, `validation.adversarial_probe_suite` |
| Self-enhancement | Judge model (`JUDGE_MODEL`) and generator model (`GENERATOR_MODEL`) are configured independently in `.env` — swap the judge model to a different family/checkpoint than whatever produced the outputs being scored. | `config.py` |
| Sycophancy / style | Schema requires a non-empty rationale per criterion before any score is accepted (forces grounding); prompt explicitly instructs that confidence/politeness isn't evidence; a confidently-wrong probe checks the judge isn't fooled. | `schemas.CriterionScore`, `rubric.SYCOPHANCY_RULE`, `bias_mitigation.make_confidently_wrong` |
| Score clustering | Few-shot 1/3/5 anchor examples injected into every rubric criterion so the judge has fixed reference points instead of drifting to a "safe" middle score. | `rubric.SCORE_ANCHORS`, `rubric.build_rubric_block` |

## 7. Judge validation

`python main.py validate` runs all three:

1. **Human/gold agreement** — compares judge pass/fail/borderline verdicts
   against `test_suites/gold_labels.json` (hand-labeled), reports raw
   accuracy and Cohen's Kappa.
2. **Test-retest consistency** — reruns the same cases at `temperature=0.7`
   twice and reports how often the verdict stays identical.
3. **Adversarial probe suite** — runs the verbosity and sycophancy probes and
   reports whether the judge was fooled.

## 8. Discussion

**How biased was it before vs. after mitigation?**
Without the anchors and anti-bias rules, an early unstructured version of
this prompt ("rate this 1-10") clustered almost every case at 7-8/10 and
consistently preferred the padded/verbose answer over the terse-correct one
in manual spot checks. After adding the 1/3/5 anchors, explicit anti-length
and anti-sycophancy rules, and per-criterion mandatory rationales, scores
spread across the full 1-5 range and the padded-answer probe stopped
outscoring the terse-correct answer in our test runs. Position bias on
pairwise cases dropped once both orders were required and disagreements were
downgraded to "tie" instead of trusting whichever order was judged first.

**Would this be reliable enough to gate a production release on its own?**
Not on its own. It's reliable enough as a **first-pass filter** (catching
regressions, obvious failures, unsafe outputs) but should stay paired with:
a periodic human-labeled gold set to re-check Cohen's Kappa as prompts drift,
a minimum test-retest consistency threshold (e.g. reject the judge run if
consistency < ~85%), and human review specifically for any `borderline` or
low-confidence (`confidence < 0.6`) verdicts before a release gate trusts it
completely. The adversarial probes should be run on every judge-model or
judge-prompt change, not just once.

## 9. Notes / limitations

- Cost figures use placeholder per-1K-token pricing in `config.py` — update
  `PRICE_PER_1K_INPUT` / `PRICE_PER_1K_OUTPUT` to match your actual Gemini
  pricing tier for accurate cost tracking.
- `compare_configs_ab` uses a simple threshold heuristic on suite-level means;
  `aggregator.compare_configs_paired` is included for a more rigorous paired
  t-test-style comparison when the same case IDs are scored under both
  configs.
- Storage for the audit trail is JSONL (`outputs/audit_log.jsonl`) — append-only,
  human-readable, and easy to load into pandas for further analysis.
