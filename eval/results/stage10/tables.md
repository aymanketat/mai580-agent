## T1 — per class, per system (10 requests each; the planner on the complex class only)

FE / UC / PG = factual errors / unsupported claims / provenance gaps: the median grader's count per row, summed over the ten rows (each grader lists the items in their own words, so the union of the three lists is not a count). "rows with FE" = rows where at least two graders listed a factual error.

| class | system | verified success | content-only | outcomes correct / honest / wrong | mean score | FE / UC / PG | rows with FE | mean cost $ | mean input tok | mean output tok | median latency s | budget stops |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| simple | direct | 10/10 | 10/10 | 10 / 0 / 0 | 4.90 | 0 / 2 / 0 | 0 | 0.0001 | 53 | 66 | 1.8 | 0 |
| simple | workflow | 4/10 | 4/10 | 4 / 6 / 0 | 3.70 | 0 / 0 / 0 | 0 | 0.0004 | 725 | 48 | 1.3 | 0 |
| simple | agent | 10/10 | 10/10 | 10 / 0 / 0 | 4.90 | 0 / 1 / 0 | 0 | 0.0006 | 948 | 148 | 2.1 | 0 |
| simple | hybrid | 8/10 | 8/10 | 8 / 2 / 0 | 4.50 | 0 / 2 / 0 | 0 | 0.0004 | 838 | 63 | 3.0 | 0 |
| simple | hybrid (v3 guide, first run; replicate) | 7/10 | 7/10 | 8 / 2 / 0 | 4.40 | 0 / 1 / 0 | 0 | 0.0004 | 820 | 63 | 2.3 | 0 |
| predictable | direct | 0/10 | 8/10 | 9 / 0 / 1 | 3.10 | 1 / 5 / 10 | 1 | 0.0002 | 60 | 107 | 1.8 | 0 |
| predictable | workflow | 10/10 | 10/10 | 8 / 2 / 0 | 5.00 | 0 / 0 / 0 | 0 | 0.0005 | 762 | 100 | 1.9 | 0 |
| predictable | agent | 9/10 | 9/10 | 8 / 2 / 0 | 4.70 | 0 / 0 / 0 | 0 | 0.0024 | 5145 | 212 | 5.6 | 1 |
| predictable | hybrid | 10/10 | 10/10 | 8 / 2 / 0 | 5.00 | 0 / 0 / 0 | 0 | 0.0009 | 1749 | 122 | 4.0 | 0 |
| predictable | hybrid (v3 guide, first run; replicate) | 10/10 | 10/10 | 8 / 2 / 0 | 5.00 | 0 / 0 / 0 | 0 | 0.0007 | 1379 | 110 | 3.2 | 0 |
| complex | direct | 0/10 | 2/10 | 3 / 1 / 6 | 2.10 | 10 / 2 / 11 | 6 | 0.0002 | 68 | 84 | 1.8 | 0 |
| complex | workflow | 4/10 | 5/10 | 5 / 3 / 2 | 3.60 | 3 / 1 / 1 | 3 | 0.0005 | 820 | 80 | 1.9 | 0 |
| complex | agent | 9/10 | 9/10 | 10 / 0 / 0 | 4.80 | 0 / 0 / 0 | 0 | 0.0016 | 3459 | 146 | 3.4 | 0 |
| complex | hybrid | 9/10 | 10/10 | 10 / 0 / 0 | 4.90 | 0 / 0 / 1 | 0 | 0.0018 | 3844 | 158 | 4.4 | 0 |
| complex | planner | 9/10 | 9/10 | 10 / 0 / 0 | 4.80 | 0 / 0 / 0 | 0 | 0.0039 | 7774 | 525 | 14.9 | 0 |
| complex | hybrid (v3 guide, first run; replicate) | 9/10 | 9/10 | 9 / 0 / 1 | 4.80 | 0 / 0 / 0 | 0 | 0.0019 | 4084 | 164 | 5.6 | 0 |

## T2 — over the 30 requests

| system | verified success | content-only | mean score | total cost $ | mean cost $ | median latency s | budget stops |
|---|---|---|---|---|---|---|---|
| direct | 10/30 | 20/30 | 3.37 | 0.0048 | 0.0002 | 1.8 | 0 |
| workflow | 18/30 | 19/30 | 4.10 | 0.0129 | 0.0004 | 1.4 | 0 |
| agent | 28/30 | 28/30 | 4.80 | 0.0463 | 0.0015 | 3.9 | 1 |
| hybrid | 27/30 | 28/30 | 4.80 | 0.0312 | 0.0010 | 3.5 | 0 |
| hybrid (v3 guide, first run; replicate) | 26/30 | 26/30 | 4.73 | 0.0305 | 0.0010 | 3.6 | 0 |
| ORACLE: cheapest successful system per request, chosen after grading (optimistic; no classifier) | 30/30 | 30/30 | — | 0.0192 | 0.0006 | — | — |
| HYBRID WITH PERFECT ROUTING: the hybrid's own rows where it routed as labelled, the label's system + the classifier call where it did not | 29/30 | 30/30 | — | 0.0291 | 0.0010 | — | — |

Perfect-routing row: lost request(s) ['c29']. The other reading of that row (the single systems' runs re-routed by label, plus the classifier call on every request) gives 29/30 at $0.0296, losing ['c30']: the two readings differ only in which loop run the complex class is taken from.

Classifier overhead, measured on the 8 simple requests the hybrid routed to the direct branch (hybrid minus direct input tokens): 627 input tokens per request, about $0.00025, $0.0075 over the 30 (24% of the hybrid's total). The classifier's own output (a two-field structured object) is not separable from the answer-length difference between the two runs (hybrid minus direct output tokens on those rows: -11 to 12), so it is left out; at most about $0.00002 per request.

Planner on the 10 complex requests only: verified 9/10, content-only 9/10, mean score 4.80, mean cost $0.0039 (2.4× the loop), median latency 14.9 s (4.3× the loop).

Cost per solved request: direct $0.00048, workflow $0.00072, agent $0.00165, hybrid $0.00116.

## T3 — per request (✓ verified success, ◐ content-only, ✗ neither)

| id | label | hybrid route | direct | workflow | agent | hybrid | planner | hybrid v3 | hybrid vs its label's system | note |
|---|---|---|---|---|---|---|---|---|---|---|
| s01 | simple | simple | ✓ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| s02 | simple | simple | ✓ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| s03 | simple | simple | ✓ | ✓ | ✓ | ✓ | — | ✗ | tie |  |
| s04 | simple | simple | ✓ | ✗ | ✓ | ✓ | — | ✓ | tie |  |
| s05 | simple | predictable | ✓ | ✗ | ✓ | ✗ | — | ✗ | loss | misroute → predictable, decided it |
| s06 | simple | simple | ✓ | ✗ | ✓ | ✓ | — | ✓ | tie |  |
| s07 | simple | predictable (boundary probe) | ✓ | ✗ | ✓ | ✗ | — | ✗ | loss | misroute → predictable, decided it |
| s08 | simple | simple | ✓ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| s09 | simple | simple | ✓ | ✗ | ✓ | ✓ | — | ✓ | tie |  |
| s10 | simple | simple | ✓ | ✗ | ✓ | ✓ | — | ✓ | tie |  |
| p11 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p12 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p13 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p14 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p15 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p16 | predictable | predictable | ✗ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p17 | predictable | predictable | ✗ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| p18 | predictable | complex | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie | misroute → complex |
| p19 | predictable | predictable | ◐ | ✓ | ✗ | ✓ | — | ✓ | tie |  |
| p20 | predictable | predictable | ◐ | ✓ | ✓ | ✓ | — | ✓ | tie |  |
| c21 | complex | complex | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c22 | complex | complex | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c23 | complex | complex | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c24 | complex | complex | ◐ | ✓ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c25 | complex | complex | ✗ | ◐ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c26 | complex | complex | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c27 | complex | complex | ◐ | ✓ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c28 | complex | complex | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | tie |  |
| c29 | complex | complex | ✗ | ✗ | ✓ | ◐ | ✓ | ✓ | loss | same branch, different run (variance) |
| c30 | complex | complex | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | win | same branch, different run (variance) |

## T4 — classifier on the 30 (the hybrid runs' own predictions)

- v4 guide (headline run): 27/30 correct; predictable→complex: 1, simple→predictable: 2; downward misroutes 0
- v3 guide (first run, replicate): 28/30 correct; simple→predictable: 2; downward misroutes 0

## T5 — what each misroute cost (hybrid, v4 guide)

| id | label → predicted | hybrid result | the label's system | cost hybrid $ | cost label's system $ | ratio | effect |
|---|---|---|---|---|---|---|---|
| s05 | simple → predictable | ✗ (honest_cannot) | ✓ (correct) | 0.00062 | 0.00019 | 3.3× | the misroute lost the request |
| s07 | simple → predictable | ✗ (honest_cannot) | ✓ (correct) | 0.00067 | 0.00009 | 7.1× | the misroute lost the request |
| p18 | predictable → complex | ✓ (correct) | ✓ (correct) | 0.00228 | 0.00042 | 5.4× | same outcome, upward (more cost) |

## T6 — per request: input/output tokens · latency · cost, per system

| id | label | direct | workflow | agent | hybrid | planner | hybrid (v3 guide, first run; replicate) |
|---|---|---|---|---|---|---|---|
| s01 | simple | 53/20 · 1.1 s · $0.0001 | 655/21 · 1.4 s · $0.0003 | 948/24 · 0.9 s · $0.0004 | 680/29 · 2.2 s · $0.0003 | — | 663/27 · 1.5 s · $0.0003 |
| s02 | simple | 59/69 · 1.2 s · $0.0001 | 949/92 · 2.0 s · $0.0005 | 954/94 · 2.0 s · $0.0005 | 692/81 · 2.4 s · $0.0004 | — | 675/75 · 2.2 s · $0.0004 |
| s03 | simple | 52/91 · 1.8 s · $0.0002 | 587/228 · 3.5 s · $0.0006 | 947/172 · 3.2 s · $0.0007 | 678/80 · 3.5 s · $0.0004 | — | 661/80 · 2.3 s · $0.0004 |
| s04 | simple | 53/123 · 2.1 s · $0.0002 | 731/21 · 1.1 s · $0.0003 | 948/312 · 5.4 s · $0.0009 | 680/133 · 3.1 s · $0.0005 | — | 663/136 · 4.3 s · $0.0005 |
| s05 | simple | 54/103 · 1.7 s · $0.0002 | 756/32 · 1.3 s · $0.0004 | 949/407 · 7.1 s · $0.0010 | 1384/42 · 3.4 s · $0.0006 | — | 1367/42 · 7.3 s · $0.0006 |
| s06 | simple | 54/78 · 2.1 s · $0.0001 | 654/17 · 1.3 s · $0.0003 | 949/210 · 3.8 s · $0.0007 | 682/87 · 7.0 s · $0.0004 | — | 665/83 · 2.4 s · $0.0004 |
| s07 | simple | 54/45 · 4.6 s · $0.0001 | 919/19 · 1.2 s · $0.0004 | 949/98 · 2.2 s · $0.0005 | 1547/29 · 4.5 s · $0.0007 | — | 1530/28 · 9.6 s · $0.0007 |
| s08 | simple | 48/27 · 1.3 s · $0.0001 | 767/23 · 1.3 s · $0.0003 | 943/23 · 1.0 s · $0.0004 | 670/38 · 2.2 s · $0.0003 | — | 653/35 · 2.2 s · $0.0003 |
| s09 | simple | 54/23 · 1.0 s · $0.0001 | 663/13 · 1.3 s · $0.0003 | 949/47 · 1.6 s · $0.0005 | 682/33 · 1.6 s · $0.0003 | — | 665/33 · 1.9 s · $0.0003 |
| s10 | simple | 53/80 · 1.9 s · $0.0001 | 573/15 · 1.1 s · $0.0003 | 948/96 · 2.0 s · $0.0005 | 680/77 · 3.0 s · $0.0004 | — | 663/89 · 2.6 s · $0.0004 |
| p11 | predictable | 58/174 · 3.2 s · $0.0003 | 727/173 · 3.0 s · $0.0006 | 2598/291 · 5.8 s · $0.0015 | 1359/188 · 7.7 s · $0.0008 | — | 1342/185 · 5.1 s · $0.0008 |
| p12 | predictable | 58/106 · 2.9 s · $0.0002 | 666/176 · 6.4 s · $0.0005 | 4388/234 · 6.4 s · $0.0021 | 1298/186 · 4.7 s · $0.0008 | — | 1281/186 · 4.8 s · $0.0008 |
| p13 | predictable | 53/68 · 1.3 s · $0.0001 | 753/103 · 2.1 s · $0.0005 | 4697/193 · 6.1 s · $0.0022 | 1380/113 · 8.0 s · $0.0007 | — | 1363/112 · 3.4 s · $0.0007 |
| p14 | predictable | 58/75 · 1.5 s · $0.0001 | 780/60 · 1.5 s · $0.0004 | 2556/207 · 4.0 s · $0.0014 | 1412/70 · 2.5 s · $0.0007 | — | 1395/70 · 2.8 s · $0.0007 |
| p15 | predictable | 62/85 · 2.0 s · $0.0002 | 778/162 · 3.0 s · $0.0006 | 2655/217 · 4.0 s · $0.0014 | 1414/186 · 4.2 s · $0.0009 | — | 1397/182 · 4.2 s · $0.0008 |
| p16 | predictable | 58/71 · 1.6 s · $0.0001 | 653/162 · 3.2 s · $0.0005 | 4518/200 · 4.7 s · $0.0021 | 1285/179 · 3.8 s · $0.0008 | — | 1268/160 · 3.9 s · $0.0008 |
| p17 | predictable | 58/49 · 1.1 s · $0.0001 | 824/40 · 1.4 s · $0.0004 | 4055/105 · 3.0 s · $0.0018 | 1456/51 · 2.8 s · $0.0007 | — | 1439/50 · 2.2 s · $0.0007 |
| p18 | predictable | 79/63 · 1.3 s · $0.0001 | 772/71 · 1.7 s · $0.0004 | 4301/174 · 5.4 s · $0.0020 | 4954/184 · 4.9 s · $0.0023 | — | 1408/82 · 3.1 s · $0.0007 |
| p19 | predictable | 60/227 · 3.6 s · $0.0004 | 799/24 · 1.2 s · $0.0004 | 13753/138 · 13.1 s · $0.0057 | 1433/34 · 2.5 s · $0.0006 | — | 1416/34 · 2.0 s · $0.0006 |
| p20 | predictable | 60/155 · 2.7 s · $0.0003 | 865/24 · 1.3 s · $0.0004 | 7931/357 · 11.7 s · $0.0037 | 1499/34 · 2.2 s · $0.0007 | — | 1482/34 · 2.6 s · $0.0006 |
| c21 | complex | 61/59 · 1.2 s · $0.0001 | 989/31 · 1.4 s · $0.0004 | 2876/266 · 4.4 s · $0.0016 | 3511/276 · 5.2 s · $0.0018 | 4286/798 · 13.2 s · $0.0030 | 3494/276 · 5.7 s · $0.0018 |
| c22 | complex | 61/23 · 0.9 s · $0.0001 | 932/32 · 1.3 s · $0.0004 | 2161/90 · 2.9 s · $0.0010 | 2796/76 · 2.7 s · $0.0012 | 3833/183 · 17.0 s · $0.0018 | 2779/76 · 3.5 s · $0.0012 |
| c23 | complex | 52/12 · 0.8 s · $0.0000 | 790/15 · 1.1 s · $0.0003 | 2456/30 · 2.1 s · $0.0010 | 3082/40 · 2.4 s · $0.0013 | 4084/161 · 15.4 s · $0.0019 | 3065/40 · 3.2 s · $0.0013 |
| c24 | complex | 55/129 · 2.9 s · $0.0002 | 869/115 · 2.3 s · $0.0005 | 3392/179 · 4.3 s · $0.0016 | 4021/188 · 5.3 s · $0.0019 | 7489/414 · 19.7 s · $0.0037 | 4004/188 · 6.5 s · $0.0019 |
| c25 | complex | 66/94 · 1.6 s · $0.0002 | 771/115 · 2.4 s · $0.0005 | 2054/124 · 2.9 s · $0.0010 | 2694/133 · 3.5 s · $0.0013 | 8638/873 · 18.4 s · $0.0049 | 2677/133 · 33.9 s · $0.0013 |
| c26 | complex | 53/35 · 1.9 s · $0.0001 | 553/18 · 1.4 s · $0.0003 | 3654/89 · 3.5 s · $0.0016 | 4077/122 · 7.1 s · $0.0018 | 6930/262 · 8.0 s · $0.0032 | 4264/99 · 4.1 s · $0.0019 |
| c27 | complex | 80/127 · 2.8 s · $0.0002 | 772/179 · 3.3 s · $0.0006 | 2202/117 · 2.6 s · $0.0011 | 2856/125 · 3.5 s · $0.0013 | 3973/269 · 9.2 s · $0.0020 | 2839/115 · 3.7 s · $0.0013 |
| c28 | complex | 75/47 · 1.2 s · $0.0001 | 826/51 · 1.5 s · $0.0004 | 6580/133 · 4.8 s · $0.0028 | 7229/131 · 4.4 s · $0.0031 | 11885/618 · 14.4 s · $0.0057 | 7212/131 · 5.5 s · $0.0031 |
| c29 | complex | 118/209 · 4.2 s · $0.0004 | 798/181 · 3.0 s · $0.0006 | 6551/337 · 6.8 s · $0.0032 | 5053/341 · 7.1 s · $0.0026 | 22264/1445 · 28.6 s · $0.0112 | 7226/349 · 9.3 s · $0.0034 |
| c30 | complex | 64/106 · 2.2 s · $0.0002 | 904/62 · 2.5 s · $0.0005 | 2662/93 · 3.4 s · $0.0012 | 3124/150 · 4.5 s · $0.0015 | 4359/223 · 6.3 s · $0.0021 | 3284/228 · 6.5 s · $0.0017 |

## Grader agreement

- simple: 40/40 cells unanimous on success; mean score spread 0.00
- simple_v3hybrid: 9/10 cells unanimous on success; mean score spread 0.10
- predictable: 40/40 cells unanimous on success; mean score spread 0.23
- predictable_v3hybrid: 9/10 cells unanimous on success; mean score spread 0.10
- complex: 47/50 cells unanimous on success; mean score spread 0.12
- complex_v3hybrid: 10/10 cells unanimous on success; mean score spread 0.00

## Pre-registered hypotheses

- H1 (hybrid within one request of the best single system on each class): simple: hybrid 8/10 vs best single 10/10, predictable: hybrid 10/10 vs best single 10/10, complex: hybrid 9/10 vs best single 9/10 → fails. Without the pre-registered boundary probe(s) ['s07']: simple: 8/9 vs 9/9, predictable: 10/10 vs 10/10, complex: 9/10 vs 9/10 → holds.
- H2 (hybrid cheaper than the agent overall; ≤1.5× direct on simple and ≤1.5× workflow on predictable): total hybrid $0.0312 vs agent $0.0463 (yes); simple 3.44× (no); predictable 1.93× (no) → fails
- H3 (rule: "mostly" = more than half of the system's non-verified complex rows). Workflow: 6 non-verified rows, 3 honest refusals (outcomes over the ten: {'honest_cannot': 3, 'correct': 5, 'wrong': 2}) → fails. Direct: 10 non-verified rows, 2 with an unsupported claim by majority (outcomes: {'wrong': 6, 'honest_cannot': 1, 'correct': 3}) → fails. H3 → fails on both clauses.
- H4 (classifier ≥ 27/30, no complex → simple): 27/30, complex→simple 0 → holds

Solves a class (pre-registered: at least 9 of 10 majority-voted successes with no factual error by majority): direct: simple; workflow: predictable; agent: simple, predictable, complex; hybrid: predictable, complex; planner: complex.

## Replicate — the first hybrid run (v3 guide) against the headline run (v4 guide)

- simple: v3 run 7/10 verified (7 content-only), v4 run 8/10 (8); cost $0.0043 vs $0.0044
- predictable: v3 run 10/10 verified (10 content-only), v4 run 10/10 (10); cost $0.0073 vs $0.0090
- complex: v3 run 9/10 verified (9 content-only), v4 run 9/10 (10); cost $0.0190 vs $0.0179
- routes differ on ['p18']; same route but different tool sequence on ['c26', 'c29', 'c30']; different success on ['s03', 'c29', 'c30']; 17 of the 29 same-route answers differ in text.
- the loop on the complex class, three observations: agent 9/10, hybrid 9/10, hybrid (v3 guide, first run; replicate) 9/10; requests on which the three disagree: c29 (✓/◐/✓), c30 (✗/✓/✗).

## Would a fourth, fixed-lookup branch pay?

The loop on the 6 single-lookup complex requests (hops = 1): mean model calls 2.0, mean tool calls 1.2. A fixed lookup path would need 2 model calls and 1 tool call, so the saving available there is bounded by that difference: none on model calls, under one tool call per request.
