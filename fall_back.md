[1] Gemini Flash / Flash-Lite  (10–15 RPM)
        │ (429 / Timeout > 3s -> Cooldown 60s)
        ▼
[2] Groq - Llama 3.3 70B       (30 RPM — Tốc độ < 1.5s)
        │ (429 / Timeout > 3s -> Cooldown 60s)
        ▼
[3] Mistral - Mistral Small    (1 RPS / ~30 RPM — Tool Calling rất chuẩn)
        │ (429 / Timeout > 3s -> Cooldown 60s)
        ▼
[4] Cloudflare Workers AI / Cohere Trial (10k Neurons/ngày hoặc 20 RPM)
        │ (Mất internet / Toàn bộ Cloud sập)
        ▼
[5] Local Deterministic Parser (Code thuần: currency_parser + contacts -> Guardrails + ONNX)