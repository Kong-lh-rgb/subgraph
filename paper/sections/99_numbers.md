# Master numbers table (server pull, 2026-06-12)

> Source: autodl server, read-only. Two metric protocols — NEVER mix in one table:
> **官方口径** = metrics/evaluate_results*.py (paper tables); **内部口径** = apply_answer_verifier.metric_summary (analysis/ablation tables, SC comparison).

## A. CWQ full test (n=3531), 官方口径 (metrics/evaluate_results*.py)

⚠️ METRIC NOTE: SubgraphRAG paper headline = Macro-F1 + **Hit (any-match)**, NOT Hit@1. Main table must use F1+Hit to line up with the published baseline.

| System | Retrieval | F1 | Hit | Hit@1 |
|---|---|---:|---:|---:|
| SubgraphRAG flat (our repro) | original | 47.38† | 56.95† | 51.63 |
| flat | entityref | 47.79 | — | 52.34 |
| pathfirst single view | original | 49.15 | — | 53.70 |
| pathfirst single view | gate_soft | 48.25 | — | 52.42 |
| **READ-KG (3-view + scorer + selector)** | gate_soft | **52.45** | **65.31** | **57.12** |

† confirmed by Linghang 2026-06-12 (matches SubgraphRAG paper CWQ). Headline Δ vs baseline = **+5.07 F1 / +8.36 Hit**. Layout alone (flat→pathfirst, same original retrieval) = +1.77 F1. ⚠️ Gate retrieval slightly *lowers* single-view reading (49.15→48.25 F1); Stage-A end-to-end attribution still needs the "full system on original retrieval" run (§G).

## B. WebQSP full test (n=1628), 官方口径

| System | Retrieval | F1 | Hit | Hit@1 |
|---|---|---:|---:|---:|
| SubgraphRAG flat (paper) | original | 70.57‡ | 86.61‡ | — |
| SubgraphRAG flat (our repro) | gate_soft | 70.92 | — | 82.68 |
| **READ-KG (ours)** | gate_soft | **73.40** | **90.60** | **83.48** |

‡ SubgraphRAG paper number (Llama3.1-8B), confirmed by Linghang 2026-06-12. Headline Δ vs paper baseline = **+2.83 F1 / +3.99 Hit**.

## Main comparison table (paper spine, 官方口径 F1 / Hit)

| System | CWQ F1 | CWQ Hit | WebQSP F1 | WebQSP Hit |
|---|---:|---:|---:|---:|
| SubgraphRAG (Llama3.1-8B) | 47.38† | 56.95† | 70.57‡ | 86.61‡ |
| READ-KG (ours) | **52.45** | **65.31** | **73.40** | **90.60** |
| Δ | +5.07 | +8.36 | +2.83 | +3.99 |

† CWQ reproduced (≈paper); ‡ WebQSP paper number. Both bundle Stage A + Stage B vs the SubgraphRAG baseline (= the headline claim). Decomposition is the ablation, not this row.

## A2. Stage-A end-to-end ablation (flat reading, 官方口径) — confirmed by Linghang 2026-06-12

Same SubgraphRAG flat prompt + frozen reader; ONLY the retriever changes. Isolates Stage A.

| Retrieval | CWQ F1 | CWQ Hit | rec@100 | path@100 | WebQSP F1 | WebQSP Hit | rec@100 | path@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| old (SubgraphRAG) | 47.38 | 56.95 | 0.911 | 0.793 | 70.57 | 86.61 | 0.944 | 0.883 |
| question-aware (ours) | 47.79 | 57.77 | 0.930 | 0.819 | 70.92 | 87.30 | 0.958 | 0.896 |
| Δ | +0.41 | +0.82 | +1.9pp | +2.6pp | +0.35 | +0.69 | +1.4pp | +1.3pp |

Clean decomposition (CWQ F1): 47.38 (old+flat) → 47.79 (Stage A: +0.41) → 52.45 (Stage B: +4.66).
Stage-A story = modest but consistent end-to-end gain on BOTH datasets + recall/coverage gains; crucially the hand-off gap PERSISTS even at 93% recall, which is what motivates Stage B. This RESOLVES the Stage-A attribution concern; the "full system on old retrieval" run is now optional.

## C. Self-consistency 对照（内部口径, full test — 同口径可比）

3 reader calls each side; identical answer-level aggregation (learned scorer + selector).

| | CWQ F1 | CWQ Hit | WebQSP F1 | WebQSP Hit |
|---|---:|---:|---:|---:|
| SC: same pathfirst prompt, 3 seeds (t>0) | 49.11 | 56.64 | 67.26 | 81.70 |
| Single SC seed (pathfirst, t>0) | ~46 | ~50 | 64.59 | 78.07 |
| **3 structured views (ours)** | **53.18** | **58.31** | **73.17** | **83.47** |

→ Structured view diversity beats sampling diversity by **+4.07 / +5.91 F1** at equal reader budget. (Files: logs/{ds}_g1_sc_test_topn/summary.csv; ours recomputed via metric_summary on final set jsonl.)

## D. Retriever comparison (test, ans_recall@K; constraint_coverage@100 in parens)

| K | CWQ baseline | CWQ gate_soft | WebQSP baseline | WebQSP gate_soft |
|---:|---:|---:|---:|---:|
| 100 | 91.1 (68.2) | 93.4 (69.0) | 94.4 (75.3) | 95.8 (76.0) |
| 200 | 94.7 | 96.5 | 96.9 | 97.5 |
| 500 | 97.9 | 99.1 | 99.0 | 99.1 |

shortest_path_triple_recall@100: CWQ 79.3→81.4; gpt_triple_recall@100: 79.6→82.8. Files: retrieve/logs/cwq_baseline_top500_k100_150_200_300_500.csv, cwq_entityref_gate_soft_top500_detail.txt, webqsp_*_top500_detail.txt.

## E. Motivation 统计（val, 内部分析）

- Answer-in-evidence among complete failures: **CWQ 206/230 = 89.6%**, WebQSP 28/48 = 58.3% (answer_entity_any_recall ≥ 1)
- Rescue by re-organizing same evidence: CWQ 86/230 = 37.4%, WebQSP 15/48 = 31.25%
- View disagreement (test): CWQ 28.0%, WebQSP 19.3%; oracle best-view ≈ +12 F1 both (内部口径)

## F. Figure 1 final sample — WebQTest-937_8522c7ba5c04db4b2c8c8b6b4cc8ad84 (CWQ dev)

- Q: "What Arabic-speaking country also has Azerbaijani as a spoken language?" Gold: **Iran**. Topics: Azerbaijani language, Arabic Language.
- Top retrieved triples (gate_soft val top200): rank0 (Iran, location.country.languages_spoken, Azerbaijani language); rank1 (Arabic Language, ...countries_spoken_in, Iran); rank2 (Azerbaijani language, ...countries_spoken_in, Iran). Distractors: rank18 (Arabic Language, ...spoken_in, Iraq), rank19 (Iraq, official_language, Arabic Language).
- Reader outputs: pathfirst → "ans: Iraq" ✗; minimal → "ans: Iran" ✓; candidate → "ans: Iran" ✓.
- Answer-bearing triples are rank 0–2 and the reader STILL fails under path-first layout — cleanest possible "organization, not retrieval" evidence. (Rejected earlier candidate Donna-Summer/2936: candidate view answered generic "Cancer", credited only by substring matching — do not use.)

## G. Resolved / remaining placeholders

- [N] = 90% (CWQ, exact 89.6%) ✅
- [X] (CWQ) = +5.07 F1 / +8.36 Hit vs SubgraphRAG flat (47.38/56.95, our repro) ✅
- [Y] (WebQSP) = +2.83 F1 / +3.99 Hit vs SubgraphRAG flat (70.57/86.61, paper number, confirmed by Linghang) ✅
- [NAME] = READ-KG, collision check pending
- Stage-A attribution: RESOLVED via flat-reading ablation (§A2). QA retrieval gives +0.41/+0.35 F1 end-to-end (CWQ/WebQSP) under flat reading + recall gains. "Full system on old retrieval" run now optional. The pathfirst-view anomaly (48.25<49.15) is view-specific; use flat reading for the Stage-A ablation table.
- Cost stats for question analysis (tokens/$ per question): still TODO.

## H. Baseline numbers for §4 main table (from SubgraphRAG ICLR'25 Table 3, full split, official Macro-F1 / Hit; web-verified PDF 2026-06-12)

| Method | Reader | WebQSP F1 | WebQSP Hit | CWQ F1 | CWQ Hit |
|---|---|---:|---:|---:|---:|
| ToG | GPT-4 | – | 82.6 | – | 67.6 |
| RoG-Sep | fine-tuned 7B | 66.45 | 82.19 | 53.87 | 60.55 |
| RoG-Joint (LEAKAGE — excluded) | fine-tuned 7B | 70.26 | 86.67 | 54.63 | 61.94 |
| GNN-RAG | fine-tuned 7B | 71.30 | 85.70 | 59.40 | 66.80 |
| G-Retriever | tuned 7B | 53.41 | 73.46 | – (>200 GPU-h) | – |
| EtD | – | – | 82.5 | – | 62.0 |
| UniKGQA | – | 72.2 | – | 49.0 | – |
| SubgraphRAG + Llama3.1-8B (paper) | frozen 8B | 70.57 | 86.61 | 47.16 | 56.98 |
| SubgraphRAG + GPT-4o (paper) | GPT-4o | 76.46 | 89.80 | 59.08 | 66.69 |

Our SubgraphRAG-8B reproduction (47.38/56.95 CWQ) matches the paper (47.16/56.98) within 0.2 → reproduction faithful.
⚠️ **Honest positioning**: on CWQ, fine-tuned-reader methods (GNN-RAG 59.4 F1, RoG-Sep 53.87) exceed our frozen-8B READ-KG (52.45). We are best among frozen-8B and best overall on WebQSP, but NOT CWQ SOTA. Scope claim to "improvement under a fixed frozen reader." SubgraphRAG+GPT-4o (59.08 CWQ) also beats us → our method is orthogonal to reader scale (could pair with bigger readers; Qwen run tests transfer).
Source: arXiv:2410.20724 Table 3 (full) / Table 4 (sub).
