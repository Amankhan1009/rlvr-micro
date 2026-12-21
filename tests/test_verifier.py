"""Unit tests for the deterministic Countdown AST verifier and spurious reward."""

from src.verifier.countdown import compute_spurious_reward, verify_countdown


def test_valid_simple_expression():
    res = verify_countdown(
        "<think>9 + 1 = 10, then 24 - 10 = 14.</think><answer>24 - (9 + 1)</answer>",
        [24, 9, 1],
        14,
    )
    assert res.format_ok is True
    assert res.is_correct is True
    assert res.total_reward == 1.1
    assert res.error_type == "ok"
    assert res.evaluated_value == "14"


def test_valid_exact_fraction_arithmetic():
    # Floating point fails on (1/3)*3 in some cases; Fraction is exact.
    res = verify_countdown(
        "<think>Divide then multiply back.</think><answer>(1 / 3) * 3</answer>",
        [1, 3, 3],
        1,
    )
    assert res.is_correct is True
    assert res.error_type == "ok"


def test_duplicate_input_numbers_allowed_up_to_count():
    ok_res = verify_countdown(
        "<think>Use both 4s.</think><answer>4 + 4</answer>",
        [4, 4, 2],
        8,
    )
    assert ok_res.is_correct is True

    bad_res = verify_countdown(
        "<think>Try using three 4s.</think><answer>4 + 4 + 4</answer>",
        [4, 4, 2],
        12,
    )
    assert bad_res.is_correct is False
    assert bad_res.error_type == "invalid_numbers_used"


def test_wrong_value_still_gets_format_reward():
    res = verify_countdown(
        "<think>Adding them up.</think><answer>24 + 9 + 1</answer>",
        [24, 9, 1],
        14,
    )
    assert res.format_ok is True
    assert res.is_correct is False
    assert res.format_reward == 0.1
    assert res.total_reward == 0.1
    assert res.error_type == "wrong_value"


def test_reject_target_cheat_not_in_inputs():
    res = verify_countdown(
        "<think>Output the target directly.</think><answer>14</answer>",
        [24, 9, 1],
        14,
    )
    assert res.is_correct is False
    assert res.error_type == "invalid_numbers_used"


def test_reject_missing_tags():
    res = verify_countdown("24 - (9 + 1)", [24, 9, 1], 14)
    assert res.format_ok is False
    assert res.total_reward == 0.0
    assert res.error_type == "missing_tags"


def test_reject_multiple_answer_tags_spam():
    completion = (
        "<think>Try two guesses.</think>"
        "<answer>24 - 9</answer><answer>24 - (9 + 1)</answer>"
    )
    res = verify_countdown(completion, [24, 9, 1], 14)
    assert res.format_ok is False
    assert res.is_correct is False
    assert res.error_type == "multiple_tags"


def test_reject_empty_think_or_answer():
    res_empty_think = verify_countdown(
        "<think>   </think><answer>24 - (9 + 1)</answer>",
        [24, 9, 1],
        14,
    )
    assert res_empty_think.format_ok is False
    assert res_empty_think.error_type == "empty_think"

    res_empty_ans = verify_countdown(
        "<think>Some thought.</think><answer>  </answer>",
        [24, 9, 1],
        14,
    )
    assert res_empty_ans.format_ok is False
    assert res_empty_ans.error_type == "empty_answer"


def test_reject_equals_sign():
    res = verify_countdown(
        "<think>Done.</think><answer>24 - (9 + 1) = 14</answer>",
        [24, 9, 1],
        14,
    )
    assert res.is_correct is False
    assert res.error_type == "contains_equals"


def test_reject_code_injection_and_disallowed_ops():
    attacks = [
        "__import__('os').system('echo hi')",
        "2 ** 3",
        "True + 13",
        "14.0",
        "-(-14)",
        "24 // 2",
    ]
    for expr in attacks:
        res = verify_countdown(f"<think>hack</think><answer>{expr}</answer>", [2, 3, 24], 14)
        assert res.is_correct is False
        assert res.error_type == "disallowed_node", f"Attack failed to block: {expr}"


def test_reject_division_by_zero():
    res = verify_countdown(
        "<think>Oops.</think><answer>24 / (9 - 9)</answer>",
        [24, 9, 9],
        0,
    )
    assert res.is_correct is False
    assert res.error_type == "division_by_zero"


def test_spurious_reward_is_deterministic_and_format_gated():
    text = "<think>Thinking.</think><answer>1 + 1</answer>"
    r1 = compute_spurious_reward(text, problem_id="train_rl_00001", spurious_seed=1234)
    r2 = compute_spurious_reward(text, problem_id="train_rl_00001", spurious_seed=1234)
    assert r1 == r2
    assert r1.format_ok is True
    assert r1.total_reward in (0.1, 1.1)

    bad_fmt = compute_spurious_reward("no tags", problem_id="train_rl_00001", spurious_seed=1234)
    assert bad_fmt.format_ok is False
    assert bad_fmt.total_reward == 0.0