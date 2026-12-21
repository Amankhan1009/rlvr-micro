"""Deterministic, reward-hacking-resistant verifier for Countdown reasoning.

Uses Python's `ast` module and exact `fractions.Fraction` arithmetic
(never `eval()`) so untrusted model outputs cannot execute code or exploit
floating-point rounding.
"""

from __future__ import annotations

import ast
import hashlib
import re
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any


THINK_OPEN_RE = re.compile(r"<think>")
THINK_CLOSE_RE = re.compile(r"</think>")
ANSWER_OPEN_RE = re.compile(r"<answer>")
ANSWER_CLOSE_RE = re.compile(r"</answer>")
FULL_FORMAT_RE = re.compile(
    r"<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>",
    re.DOTALL,
)


@dataclass(frozen=True)
class VerifyResult:
    """Structured result returned for every graded model completion."""

    format_ok: bool
    is_correct: bool
    format_reward: float
    correctness_reward: float
    total_reward: float
    error_type: str
    extracted_answer: str | None
    evaluated_value: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_tags(completion: str) -> tuple[bool, str | None, str | None, str]:
    """Validate exact `<think>...</think><answer>...</answer>` structure.

    Returns:
        (format_ok, think_text, answer_text, error_type)
    """
    if not isinstance(completion, str) or not completion.strip():
        return False, None, None, "empty_output"

    n_think_open = len(THINK_OPEN_RE.findall(completion))
    n_think_close = len(THINK_CLOSE_RE.findall(completion))
    n_ans_open = len(ANSWER_OPEN_RE.findall(completion))
    n_ans_close = len(ANSWER_CLOSE_RE.findall(completion))

    if n_think_open == 0 or n_think_close == 0 or n_ans_open == 0 or n_ans_close == 0:
        return False, None, None, "missing_tags"

    if (
        n_think_open > 1
        or n_think_close > 1
        or n_ans_open > 1
        or n_ans_close > 1
    ):
        return False, None, None, "multiple_tags"

    match = FULL_FORMAT_RE.search(completion)
    if match is None:
        return False, None, None, "malformed_tag_order"

    think_text = match.group("think").strip()
    answer_text = match.group("answer").strip()

    if not think_text:
        return False, None, answer_text, "empty_think"
    if not answer_text:
        return False, think_text, None, "empty_answer"

    return True, think_text, answer_text, "ok"


def _eval_ast_node(node: ast.AST, used_numbers: list[int]) -> Fraction:
    """Safely evaluate a restricted arithmetic AST node using exact Fractions."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, used_numbers)

    if isinstance(node, ast.Constant):
        # Reject bool (subclass of int in Python!), float, str, etc.
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError("disallowed_node")
        used_numbers.append(node.value)
        return Fraction(node.value)

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, used_numbers)
        right = _eval_ast_node(node.right, used_numbers)

        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division_by_zero")
            return left / right

        raise ValueError("disallowed_node")

    # Reject UnaryOp (-5, +5), Call, Name, Pow, Mod, FloorDiv, etc.
    raise ValueError("disallowed_node")


def verify_countdown(
    completion: str,
    allowed_numbers: list[int],
    target: int,
    format_reward_val: float = 0.1,
    correct_reward_val: float = 1.0,
    wrong_reward_val: float = 0.0,
) -> VerifyResult:
    """Grade a single model completion against Countdown rules."""
    format_ok, _think_text, answer_text, tag_err = parse_tags(completion)
    if not format_ok or answer_text is None:
        return VerifyResult(
            format_ok=False,
            is_correct=False,
            format_reward=0.0,
            correctness_reward=wrong_reward_val,
            total_reward=wrong_reward_val,
            error_type=tag_err,
            extracted_answer=answer_text,
            evaluated_value=None,
        )

    if "=" in answer_text:
        return VerifyResult(
            format_ok=True,
            is_correct=False,
            format_reward=format_reward_val,
            correctness_reward=wrong_reward_val,
            total_reward=round(format_reward_val + wrong_reward_val, 6),
            error_type="contains_equals",
            extracted_answer=answer_text,
            evaluated_value=None,
        )

    try:
        tree = ast.parse(answer_text, mode="eval")
    except SyntaxError:
        return VerifyResult(
            format_ok=True,
            is_correct=False,
            format_reward=format_reward_val,
            correctness_reward=wrong_reward_val,
            total_reward=round(format_reward_val + wrong_reward_val, 6),
            error_type="syntax_error",
            extracted_answer=answer_text,
            evaluated_value=None,
        )

    used_numbers: list[int] = []
    try:
        value = _eval_ast_node(tree, used_numbers)
    except ZeroDivisionError:
        return VerifyResult(
            format_ok=True,
            is_correct=False,
            format_reward=format_reward_val,
            correctness_reward=wrong_reward_val,
            total_reward=round(format_reward_val + wrong_reward_val, 6),
            error_type="division_by_zero",
            extracted_answer=answer_text,
            evaluated_value=None,
        )
    except ValueError:
        return VerifyResult(
            format_ok=True,
            is_correct=False,
            format_reward=format_reward_val,
            correctness_reward=wrong_reward_val,
            total_reward=round(format_reward_val + wrong_reward_val, 6),
            error_type="disallowed_node",
            extracted_answer=answer_text,
            evaluated_value=None,
        )

    if not used_numbers:
        return VerifyResult(
            format_ok=True,
            is_correct=False,
            format_reward=format_reward_val,
            correctness_reward=wrong_reward_val,
            total_reward=round(format_reward_val + wrong_reward_val, 6),
            error_type="no_numbers_used",
            extracted_answer=answer_text,
            evaluated_value=str(value),
        )

    allowed_counts = Counter(allowed_numbers)
    used_counts = Counter(used_numbers)
    # Every used number must exist in allowed_numbers with count <= allowed count
    for num, cnt in used_counts.items():
        if cnt > allowed_counts[num]:
            return VerifyResult(
                format_ok=True,
                is_correct=False,
                format_reward=format_reward_val,
                correctness_reward=wrong_reward_val,
                total_reward=round(format_reward_val + wrong_reward_val, 6),
                error_type="invalid_numbers_used",
                extracted_answer=answer_text,
                evaluated_value=str(value),
            )

    is_correct = value == Fraction(target)
    corr_reward = correct_reward_val if is_correct else wrong_reward_val
    return VerifyResult(
        format_ok=True,
        is_correct=is_correct,
        format_reward=format_reward_val,
        correctness_reward=corr_reward,
        total_reward=round(format_reward_val + corr_reward, 6),
        error_type="ok" if is_correct else "wrong_value",
        extracted_answer=answer_text,
        evaluated_value=str(value),
    )


def compute_spurious_reward(
    completion: str,
    problem_id: str,
    spurious_seed: int = 1234,
    format_reward_val: float = 0.1,
    correct_reward_val: float = 1.0,
    wrong_reward_val: float = 0.0,
) -> VerifyResult:
    """Deterministic random 0/1 correctness reward for M5 (Spurious Rewards control).

    Preserves the real format reward so M5 isolates whether true *correctness*
    verification drives RLVR gains beyond format alignment + clipping bias.
    """
    format_ok, _think_text, answer_text, tag_err = parse_tags(completion)
    if not format_ok or answer_text is None:
        return VerifyResult(
            format_ok=False,
            is_correct=False,
            format_reward=0.0,
            correctness_reward=wrong_reward_val,
            total_reward=wrong_reward_val,
            error_type=tag_err,
            extracted_answer=answer_text,
            evaluated_value=None,
        )

    payload = f"{spurious_seed}:{problem_id}:{completion}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    fake_correct = (digest[0] % 2) == 1
    corr_reward = correct_reward_val if fake_correct else wrong_reward_val
    return VerifyResult(
        format_ok=True,
        is_correct=fake_correct,
        format_reward=format_reward_val,
        correctness_reward=corr_reward,
        total_reward=round(format_reward_val + corr_reward, 6),
        error_type="spurious_ok" if fake_correct else "spurious_wrong",
        extracted_answer=answer_text,
        evaluated_value=None,
    )