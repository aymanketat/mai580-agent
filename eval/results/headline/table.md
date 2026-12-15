# Headline experiment: 3 runs × 30 requests per system

Mean ± SD [min–max] over the runs. Success = verified success judged by the automated judge (gpt-4.1-mini, prompt headline-v1); see validation_<prompt version>.json for its agreement with the Stage 10 panels. Cost at list prices; cached = cached input at the cached price.

| system | verified success /30 | content-only /30 | input tok./req | output tok./req | latency p50 (s) | cost/req ($) | cost/req cached ($) | cost per solved ($) |
|---|---|---|---|---|---|---|---|---|
| Direct LLM | 17.7 ± 1.2 [17.0–19.0] | 20.7 ± 0.6 [20.0–21.0] | 199 | 96 | 1.74 ± 0.07 [1.69–1.81] | 0.00023 ± 0.00000 [0.00023–0.00024] | 0.00023 | 0.00040 ± 0.00002 [0.00037–0.00041] |
| Deterministic workflow (RAG) | 18.7 ± 1.2 [18.0–20.0] | 20.0 ± 1.0 [19.0–21.0] | 1081 | 83 | 1.83 ± 0.24 [1.69–2.11] | 0.00057 ± 0.00001 [0.00056–0.00057] | 0.00057 | 0.00091 ± 0.00006 [0.00085–0.00096] |
| Autonomous agent (ReAct loop) | 27.7 ± 0.6 [27.0–28.0] | 28.7 ± 0.6 [28.0–29.0] | 3769 | 171 | 3.88 ± 0.14 [3.76–4.03] | 0.00178 ± 0.00004 [0.00175–0.00182] | 0.00133 | 0.00193 ± 0.00003 [0.00190–0.00195] |
| Hybrid (complexity router) | 29.0 ± 0.0 [29.0–29.0] | 29.0 ± 0.0 [29.0–29.0] | 3055 | 126 | 3.50 ± 0.21 [3.35–3.74] | 0.00142 ± 0.00005 [0.00138–0.00147] | 0.00125 | 0.00147 ± 0.00005 [0.00143–0.00152] |
| Final deployed system (hybrid + guards + memory) | 29.0 ± 0.0 [29.0–29.0] | 29.0 ± 0.0 [29.0–29.0] | 3726 | 186 | 5.87 ± 0.26 [5.62–6.13] | 0.00179 ± 0.00003 [0.00176–0.00181] | 0.00162 | 0.00185 ± 0.00003 [0.00182–0.00188] |

| system | simple /10 | predictable /10 | complex /10 | budget stops | errors | factual errors | always / never solved | classifier right /30 |
|---|---|---|---|---|---|---|---|---|
| Direct LLM | 10.0 [10–10] | 7.0 [6–8] | 0.7 [0–1] | 0.0 | 0.0 | 9.3 | 16 / 11 | — |
| Deterministic workflow (RAG) | 6.3 [6–7] | 10.0 [10–10] | 2.3 [2–3] | 0.0 | 0.0 | 5.7 | 18 / 10 | — |
| Autonomous agent (ReAct loop) | 10.0 [10–10] | 8.0 [8–8] | 9.7 [9–10] | 0.0 | 0.0 | 0.3 | 27 / 2 | — |
| Hybrid (complexity router) | 9.0 [9–9] | 10.0 [10–10] | 10.0 [10–10] | 0.0 | 0.0 | 0.0 | 29 / 1 | 28.0 [28–28] |
| Final deployed system (hybrid + guards + memory) | 9.0 [9–9] | 10.0 [10–10] | 10.0 [10–10] | 0.0 | 0.0 | 0.0 | 29 / 1 | 28.0 [28–28] |

Spend: runs $0.5432, judge $0.4174.
