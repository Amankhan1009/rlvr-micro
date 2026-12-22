# Metrics & Verifier Specification

## Deterministic AST Verifier (`src/verifier/countdown.py`)
Never uses `eval()`. Every completion is graded via:
1. **Tag validation (`parse_tags`):** Exactly 1 non-empty `<think>...</think>` followed by exactly 1 non-empty `<answer>...</answer>`. Blocks `missing_tags`, `multiple_tags`, `malformed_tag_order`, `empty_think`, `empty_answer`.
2. **Syntax & AST safety:** Rejects `=` (`contains_equals`), syntax errors, booleans, floats, unary ops (`-5`, `+5`), calls, names, `**`, `//`, `%` (`disallowed_node`). Allows only `int` literals and `+ - * /`.
3. **Multiset usage check:** Using `collections.Counter`, every used integer must appear in `allowed_numbers` with count ≤ given count (`invalid_numbers_used`).
4. **Exact rational math:** Evaluated using `fractions.Fraction` (zero floating-point rounding bugs), rejecting zero divisors (`division_by_zero`).
5. **Reward formula:**
   - Format OK: `+0.1` (else `0.0`)
   - Exact target match: `+1.0` (else `0.0`)
   - Max total reward: `1.1`

## Spurious Reward Control (`M5`)
`compute_spurious_reward()` keeps the real format reward (`+0.1`), then assigns a **deterministic SHA-256 coin-flip (`0` or `1`)** from `(spurious_seed, problem_id, completion)`.

## Unit Tests (`tests/test_verifier.py`)
- **12 / 12 passed** (`0.01s`), covering exact fractions, duplicate numbers, missing/multiple tags, empty tags, `=`, code injection, `**`, `True + 13`, floats, unary ops, `//`, division by zero, and spurious-reward determinism.

## Evaluation Metrics (`src/eval/metrics.py`)
- **Greedy `pass@1`:** Deterministic (`temperature=0.0`) on all 300 problems per split.
- **Unbiased `pass@k`:** `1 - C(n - c, k) / C(n, k)` (Chen et al., 2021) from `n=8` sampled completions (`T=0.8, top_p=0.95`) for `k ∈ {1, 2, 4, 8}`.
- **Length split:** Mean tokens across `all`, `correct`, and `wrong` completions + `truncated_rate` (`tokens >= 384`).
- **Error breakdown:** Counts across every verifier `error_type`.