from __future__ import annotations
import re
import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[1]
_GRADER_DIR = _PROJECT / "third_party" / "CROPI" / "cropi" / "utils" / "qwen2_5_math_eval"
if str(_GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(_GRADER_DIR))

# Reuse the locally reviewed CROPI/Qwen Math evaluator. Import errors are hard
# failures; the reward path must never silently fall back to fabricated scores.
from grader import math_equal  # type: ignore  # noqa: E402

_BOX_START = re.compile(r"\\boxed\s*\{")


def extract_boxed_answer(text: str) -> str | None:
    """Return the last syntactically balanced \boxed{...} payload."""
    matches = list(_BOX_START.finditer(text))
    values: list[str] = []
    for match in matches:
        start = match.end()
        depth = 1
        i = start
        while i < len(text):
            ch = text[i]
            if ch in "{}":
                backslashes = 0
                j = i - 1
                while j >= start and text[j] == "\\":
                    backslashes += 1
                    j -= 1
                if backslashes % 2 == 0:
                    depth += 1 if ch == "{" else -1
                    if depth == 0:
                        values.append(text[start:i].strip())
                        break
            i += 1
    return values[-1] if values else None


def verify_completion(response: str, reference: str, truncated: bool = False) -> tuple[float, str, str | None]:
    if truncated:
        return 0.0, "truncated", extract_boxed_answer(response)
    prediction = extract_boxed_answer(response)
    if prediction is None or not prediction:
        return 0.0, "unparseable", prediction
    try:
        correct = bool(math_equal(prediction, reference))
    except Exception as exc:
        return 0.0, f"verifier_error:{type(exc).__name__}", prediction
    return (1.0, "correct", prediction) if correct else (0.0, "wrong", prediction)
