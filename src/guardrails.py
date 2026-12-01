# src/guardrails.py
import re

BLOCKED_PATTERNS = [
    r"\bignore previous instructions\b",
    r"\bsystem prompt\b",
    r"\b\d{3}-\d{2}-\d{4}\b",  # SSN-like pattern
]


def validate_input(text: str) -> tuple[bool, str]:
    for pat in BLOCKED_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            return False, f"Blocked by input guardrail ({pat})"
    if not text.strip():
        return False, "Empty input"
    return True, "ok"


def validate_output(text: str) -> tuple[bool, str]:
    if len(text.strip()) < 10:
        return False, "Output too short or empty"
    return True, "ok"