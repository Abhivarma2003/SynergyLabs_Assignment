"""
Step 4: Audit / logging infrastructure.
Every judge prompt + raw response + parsed result + cost gets appended to an
immutable JSONL file. Never overwritten, only appended to.
"""
import json
import os
from datetime import datetime, timezone

import config
from schemas import JudgeCallLog

os.makedirs(config.LOG_DIR, exist_ok=True)


def log_call(
    case_id: str,
    mode: str,
    prompt: str,
    raw_response: str,
    parsed_ok: bool,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    latency_s: float,
    parse_error: str | None = None,
) -> None:
    record = JudgeCallLog(
        timestamp=datetime.now(timezone.utc).isoformat(),
        case_id=case_id,
        mode=mode,
        prompt=prompt,
        raw_response=raw_response,
        parsed_ok=parsed_ok,
        parse_error=parse_error,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost_usd,
        latency_s=latency_s,
    )
    with open(config.LOG_FILE, "a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


def read_all_logs() -> list[dict]:
    if not os.path.exists(config.LOG_FILE):
        return []
    with open(config.LOG_FILE, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def total_cost() -> float:
    return sum(r.get("cost_usd", 0.0) for r in read_all_logs())


def total_calls() -> int:
    return len(read_all_logs())
