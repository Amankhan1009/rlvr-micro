# Error Analysis

## `M0` — Base Model (`Qwen/Qwen2.5-1.5B`)

### 1. Greedy Placeholder-Echo Failure (`300 / 300` on both ID & OOD)
- **Observed metric:** `greedy_format_ok_rate = 1.0`, `greedy_mean_tokens_all = 12.0`, `greedy_pass_at_1 = 0.0`, `greedy_error_breakdown = {"disallowed_node": 300}`.
- **Verified raw outputs (`m0_smoke_test_id_preds.jsonl`):**
  ```text
  #0 nums=[7, 8, 9] target=10   -> '<think>...</think>\n<answer>...</answer>'  (disallowed_node)
  #1 nums=[19, 13, 16] target=39 -> '<think>...</think>\n<answer>...</answer>' (disallowed_node)
  #2 nums=[22, 12, 4] target=100 -> '<think>...</think>\n<answer>...</answer>' (disallowed_node)
  ```
- **Takeaway:** Superficial format-only checks can be completely fooled by template echoing (`...` is valid Python `Ellipsis`). Our strict AST verifier blocked correctness reward completely. Note: `parse_tags` still awarded `+0.1` format reward because `...` is non-empty — important to monitor in `M2` (Base → GRPO) and `M5` (Spurious control).

### 2. Sampled Error Breakdown (`n = 300 × 8 = 2,400` attempts per split)

| Verifier `error_type` | `test_id` Count (%) | `test_ood` Count (%) |
|---|---:|---:|
| `missing_tags` | 1,282 (53.4%) | 1,327 (55.3%) |
| `multiple_tags` | 442 (18.4%) | 418 (17.4%) |
| `malformed_tag_order` | 166 (6.9%) | 146 (6.1%) |
| `invalid_numbers_used` | 163 (6.8%) | 144 (6.0%) |
| `disallowed_node` | 141 (5.9%) | 171 (7.1%) |
| `contains_equals` | 117 (4.9%) | 131 (5.5%) |
| `wrong_value` | 53 (2.2%) | 56 (2.3%) |
| `ok` | **24 (1.0%)** | **2 (0.1%)** |
| `syntax_error` | 10 (0.4%) | 4 (0.2%) |
| `empty_answer` | 2 (0.1%) | 1 (0.04%) |

- **Length failure signal:** On `test_id`, wrong sampled outputs averaged **`251.15` tokens** vs. **`127.46` tokens** for correct outputs (`~2×` longer). Truncation at `384` tokens occurred on **`41.5%` (ID)** and **`49.8%` (OOD)** of all sampled attempts.