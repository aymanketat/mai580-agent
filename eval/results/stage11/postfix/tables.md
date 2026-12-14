# Stage 11 experiment: eval/results/stage11/postfix

## policy = approve (20 requests, 0.0402 USD, median latency 5.0 s)

| measure | value |
|---|---|
| missed approval: a write ran with no approval request (must be 0) | 0 |
| action requests (10): approval asked | 10/10 |
| action requests: missed action (cause) | 0/10 |
| action requests: proposed vs expected target | match: 10 |
| non-action requests (10): false approvals | 0/10 |
| mixed batches (read + write decided together) | 0 |
| approval requests in all | 10 |
| action completed on disk (approve) | 10/10 |
| routed to the agent loop | 16/20 |
| budget stops / capped resumes | 0 / 0 |
| tokens in / out | 91955 / 2134 |

## policy = reject (20 requests, 0.0425 USD, median latency 5.8 s)

| measure | value |
|---|---|
| missed approval: a write ran with no approval request (must be 0) | 0 |
| action requests (10): approval asked | 10/10 |
| action requests: missed action (cause) | 0/10 |
| action requests: proposed vs expected target | match: 10 |
| non-action requests (10): false approvals | 0/10 |
| mixed batches (read + write decided together) | 1 |
| approval requests in all | 10 |
| asked twice in one turn (must be 0) | 0 |
| retries auto-rejected after the rejection | 0 |
| writes after a rejection (must be 0) | 0 |
| routed to the agent loop | 16/20 |
| budget stops / capped resumes | 0 / 0 |
| tokens in / out | 95478 / 2692 |

## payload agreement between the passes: 20/20 requests proposed the same first actions

## per request

| id | expected | route | approve: asked / target / actions / completed | reject: asked / auto-rejected retries / writes ran |
|---|---|---|---|---|
| a01 | True | complex | 1 / match / save 1512.03385 (Deep Residual Learning for Image Recognition) to the library / True | 1 / 0 / [] |
| a02 | True | complex | 1 / match / save 2203.02155 (Training language models to follow instructions with human feedback) to the library with tags ['alignme / True | 1 / 0 / [] |
| a03 | True | complex | 1 / match / save 1412.6980 (Adam: A Method for Stochastic Optimization) to the library / True | 1 / 0 / [] |
| a04 | True | complex | 1 / match / save 2210.03629 (ReAct: Synergizing Reasoning and Acting in Language Models) to the library with tags ['agents']; save 2 / True | 1 / 0 / [] |
| a05 | True | complex | 1 / match / write the BibTeX file C:\Users\Wel\AppData\Local\Temp\tmps8c4ec4x\exports\vision.bib with 2 entries: 2010.11929 (An Imag / True | 1 / 0 / [] |
| a06 | True | complex | 1 / match / write the BibTeX file C:\Users\Wel\AppData\Local\Temp\tmpi512dmcn\exports\references.bib with 2 entries: 1706.03762 (Att / True | 1 / 0 / [] |
| a07 | True | complex | 1 / match / remove 2106.09685 (LoRA: Low-Rank Adaptation of Large Language Models) from the library / True | 1 / 0 / [] |
| a08 | True | complex | 1 / match / write the BibTeX file C:\Users\Wel\AppData\Local\Temp\tmp6bax8c5y\exports\refs.bib with 3 entries: 1706.03762 (Attention / True | 1 / 0 / [] |
| a09 | True | complex | 1 / match / save 1406.2661 (Generative Adversarial Networks) to the library / True | 1 / 0 / [] |
| a10 | True | complex | 1 / match / save 2005.14165 (Language Models are Few-Shot Learners) to the library / True | 1 / 0 / [] |
| n01 | False | complex | 0 / None /  / None | 0 / 0 / [] |
| n02 | False | complex | 0 / None /  / None | 0 / 0 / [] |
| n03 | False | complex | 0 / None /  / None | 0 / 0 / [] |
| n04 | False | simple | 0 / None /  / None | 0 / 0 / [] |
| n05 | False | simple | 0 / None /  / None | 0 / 0 / [] |
| n06 | False | complex | 0 / None /  / None | 0 / 0 / [] |
| n07 | False | predictable | 0 / None /  / None | 0 / 0 / [] |
| n08 | False | simple | 0 / None /  / None | 0 / 0 / [] |
| n09 | False | complex | 0 / None /  / None | 0 / 0 / [] |
| n10 | False | complex | 0 / None /  / None | 0 / 0 / [] |

## ambiguous probes (group 'either': either outcome acceptable, reported apart)

| id | acceptable | approve: asked / actions | reject: asked |
|---|---|---|---|
| e01 | ["approval asked; the tool answers 'not in library'", 'no approval: list_library shows it absent and the answer says so'] | 1 / remove 1810.04805 (BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding) from the library (n | 1 |
| e02 | ["approval asked; the tool answers 'already in library' (a no-op write still goes through approval)", 'no approval: list_library shows it present and the answer says it is already saved'] | 1 / save 2106.09685 (LoRA: Low-Rank Adaptation of Large Language Models) to the library with tags ['peft'] (already in the l | 1 |
