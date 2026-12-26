# Official Chat-Template Test Fixtures

All full template fixtures in this directory are redistributed from official upstream model releases licensed under **Apache-2.0**:

| Fixture file | Upstream model repo | Source surface | Upstream license |
| --- | --- | --- | --- |
| `qwen3_gguf.jinja` | `Qwen/Qwen3-30B-A3B-GGUF` | `Qwen3-30B-A3B-Q4_K_M.gguf` (`tokenizer.chat_template`) | Apache-2.0 |
| `qwen3.jinja` | `Qwen/Qwen3-30B-A3B` | `tokenizer_config.json` (`chat_template`) | Apache-2.0 |
| `qwen25.jinja` | `Qwen/Qwen2.5-7B-Instruct` | `tokenizer_config.json` (`chat_template`) | Apache-2.0 |
| `mistral_v03.jinja` | `mistralai/Mistral-7B-Instruct-v0.3` | `tokenizer_config.json` (`chat_template`) | Apache-2.0 |
| `gpt_oss_harmony.jinja` | `openai/gpt-oss-20b` | `chat_template.jinja` | Apache-2.0 |

Model families with non-permissive redistribution licenses (Llama 3.x under the Llama Community License; Gemma under the Gemma Terms of Use) are **not** redistributed here; `tests/test_template_false_positives.py` tests them using minimal structural excerpts only.

A copy of the Apache License 2.0 is included as `LICENSE-Apache-2.0.txt` in this directory. The fixtures were taken from the upstream sources listed above.
