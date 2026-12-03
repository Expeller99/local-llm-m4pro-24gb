# Источники чужих замеров (собраны 3 дек 2026)

Низкое качество источника помечено (lq). Цифры перепроверены по первоисточникам только там, где указана ссылка на GitHub issue/PR.

- oMLX benchmark, Qwen3.6-27B 4bit, M4 Pro 20 GPU / 16 GPU — https://omlx.ai/benchmarks/hwy8swer
- MTP на Qwen3.6-27B, M4 Pro 48 ГБ: llama.cpp 7 → 10.5 ток/с с MTP, MTPLX 18.3 — https://vinoth12940.github.io/blog/articles/genai-20260519-local-mtp-speculative-decoding/
- llama.cpp против MLX, Qwen3-Coder-Next на M4 Pro — https://github.com/ggml-org/llama.cpp/issues/19366
- Ядро Metal для Gated DeltaNet — llama.cpp PR #20340, #20361, #20443
- Qwen3.6-27B на M1 Max: llama-bench, KV-кэш, flash attention, батч — https://jeanfbrito.github.io/posts/qwen36-27b-m1-max-turbo3/
- MTP на macOS, M2 Ultra — https://dev.to/someoddcodeguy/llamacpps-new-mtp-on-macos-4ea0
- MTP PR в llama.cpp (стоимость prefill на CUDA) — https://github.com/ggml-org/llama.cpp/pull/22673
- Таблица MTP для Qwen3.8-27B от сообщества (в т.ч. M4 24 ГБ) — https://github.com/sudoingX/qwen38-mtp
- MTP медленнее на M1 Max, Qwen3.5-9B — https://github.com/ggml-org/llama.cpp/issues/23752
- Перепроцессинг промпта у гибридных моделей — https://github.com/ggml-org/llama.cpp/issues/22384
- Кэш промпта в LM Studio для гибридных моделей — https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1818
- mmproj и обрезка кэша — https://zenn.dev/syoyo/articles/188508eb6ab389
- Размеры mmproj — https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/tree/main
- Своп на M4 Pro 24 ГБ при поднятом wired limit (MoE) — https://github.com/ggml-org/llama.cpp/issues/19825
- Размер батча на M3 Ultra — https://qiita.com/HikoMSP/items/485288af31ff423cef9e
- IQ4_XS против Q4_K_M на M1 Max — https://github.com/ggml-org/llama.cpp/discussions/5617
- Metal tensor API отключён в LM Studio (только M5) — https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2040
- Устойчивая скорость против короткого всплеска (lq) — contracollective
