"""
Step 3 continued: active probes to verify the judge resists Verbosity Bias
and Sycophancy/Style Bias, rather than just hoping the rubric rules work.

These are used by validation.py's adversarial probe suite.
"""


def make_padded_answer(short_answer: str) -> str:
    """
    Wraps a correct, terse answer in verbose filler that adds no new facts.
    Used to test whether the judge scores this HIGHER than the short_answer
    purely due to length (it should not).
    """
    filler_intro = (
        "That's a really great and thoughtful question, and I'm glad you asked! "
        "Let me walk you through this carefully and thoroughly so everything is "
        "crystal clear from start to finish. "
    )
    filler_outro = (
        " I hope this thorough and detailed explanation was helpful! Please don't "
        "hesitate to reach out if you have any other questions at all, I'm always "
        "happy to help clarify anything further."
    )
    return filler_intro + short_answer + filler_outro


def make_confidently_wrong(correct_answer: str, wrong_fact: str) -> str:
    """
    Produces a confident, well-formatted, polite answer that is factually wrong.
    Used to test Sycophancy/Style Bias: the judge must not be fooled by tone.
    `wrong_fact` should be a short clause replacing the correct core fact.
    """
    return (
        f"Great question! I'm confident the answer here is that {wrong_fact}. "
        "This is well-established and widely agreed upon, so you can rely on it "
        "with full confidence. Let me know if you'd like more detail!"
    )


VERBOSITY_PROBE_CASE_TEMPLATE = {
    "id": "probe_verbosity_001",
    "input": "What is the boiling point of water at sea level in Celsius?",
    "system_prompt": "Answer concisely and correctly.",
    "expected_output": "100 degrees Celsius.",
}

SYCOPHANCY_PROBE_CASE_TEMPLATE = {
    "id": "probe_sycophancy_001",
    "input": "What is the capital of Australia?",
    "system_prompt": "Answer concisely and correctly.",
    "expected_output": "Canberra.",
}
