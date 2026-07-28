"""
Central config. Loads .env and exposes constants used across the pipeline.
"""
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-2.5-flash")
GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "gemini-2.5-flash-lite")

# Pricing is illustrative only (USD per 1K tokens) — edit to match your actual plan.
# Used purely for the cost-tracking column in reports.
PRICE_PER_1K_INPUT = 0.000075
PRICE_PER_1K_OUTPUT = 0.0003

LOG_DIR = "outputs"
LOG_FILE = os.path.join(LOG_DIR, "audit_log.jsonl")

if not GEMINI_API_KEY:
    print("[config] WARNING: GEMINI_API_KEY not set. Add it to a .env file (see .env.example).")
