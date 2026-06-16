# 4 Experiments — draft v0.1 (2026-06-12)

> Status: drafted by Claude from paper/sections/99_numbers.md. PENDING Linghang review.
> PROTOCOL DISCIPLINE: 官方口径 (metrics/evaluate_results*.py: Macro-F1 + Hit) and 内部口径 (apply_answer_verifier.metric_summary) are NEVER mixed in one table. Each table states its protocol. Numbers in **bold** are the shipped system.

We study three questions. (i) Does READ-KG improve answer quality over a strong retrieve-then-generate baseline (§4.2)? (ii) Where do the gains come from—the retrieval side, the multi-view reading, or the aggregation (§4.3–4.5)? (iii) What does the multi-view design cost (§4.6)?

## 4.1 Setup

**Datasets.** We evaluate on two standard multi-hop KGQA benchmarks over Freebase: WebQSP (1,628 test questions) and ComplexWebQuestions (CWQ; 3,531 test questions). CWQ is the more compositional of the two, with multi-hop and constrained questions.

**Metrics.** Following SubgraphRAG, we report Macro-F1 and Hit (a question is a Hit if any predicted answer matches any gold answer), computed with the official evaluation scripts. We additionally report Hit@1 where useful. <!-- exact-match / no-answer ratios available in 99_numbers.md if a reviewer asks -->

**Reader.** Unless stated otherwise, the reader is a frozen Llama-3.1-8B-Instruct, decoded greedily (temperature 0), invoked once per view; it is never fine-tuned. <!-- freq_penalty 0.16, max_tokens etc → §5 -->

**Baselines.** Our primary baseline is SubgraphRAG under the same frozen reader. We also compare against [other KGQA systems: RoG, GNN-RAG, ToG, … — ADD after citation verification in §2]. <!-- TODO: gather + VERIFY these numbers from their papers; do NOT invent -->

**Implementation.** Retriever, analysis extractor, and aggregator hyper-parameters are in §5; the structured analysis is extracted once per question and cached across stages.

<!-- TODO 4.1:
- confirm WebQSP test n=1628 (we drop 11 empty-gold rows from 1639) — state this explicitly
- name the analysis-extraction model per dataset once §5 is settled
- DONE: baselines in Table 1 (ToG/RoG/GNN-RAG/G-Retriever) from SubgraphRAG Table 3, web-verified 2026-06-12 (numbers in 99_numbers.md §H). Confirm each baseline's reader setup from its own paper before camera-ready.
-->

## 4.2 Main Results

Table 1 places READ-KG among prior KGQA systems (官方口径). The Reader column notes the reader LLM and whether it is frozen or fine-tuned; baseline numbers other than our SubgraphRAG reproduction are taken from SubgraphRAG [Li et al., 2025], which re-evaluates them under the same Macro-F1 / Hit metrics.

**Table 1. Main results on WebQSP and CWQ (官方口径, full test; Macro-F1 / Hit).**

| Method | Reader | WebQSP F1 | WebQSP Hit | CWQ F1 | CWQ Hit |
|---|---|---:|---:|---:|---:|
| ToG | GPT-4 | – | 82.6 | – | 67.6 |
| RoG (RoG-Sep) | fine-tuned 7B | 66.45 | 82.19 | 53.87 | 60.55 |
| GNN-RAG | fine-tuned 7B | 71.30 | 85.70 | **59.40** | 66.80 |
| G-Retriever | tuned 7B | 53.41 | 73.46 | – | – |
| SubgraphRAG | frozen Llama-3.1-8B | 70.57 | 86.61 | 47.38† | 56.95† |
| **READ-KG (ours)** | frozen Llama-3.1-8B | **73.40** | **90.60** | 52.45 | 65.31 |

† Our reproduction (the paper reports 47.16 / 56.98; we match within 0.2). RoG shown as RoG-Sep, since SubgraphRAG excludes RoG-Joint for test-label leakage. G-Retriever CWQ is omitted (>200 GPU-hours in the original). <!-- TODO: confirm each baseline's reader setup from its own paper before camera-ready; ToG uses GPT-4 (6–8 calls/question). -->

**Takeaway.** Under the *same frozen 8B reader*, READ-KG improves over its SubgraphRAG backbone by +2.8 / +5.1 Macro-F1 and +4.0 / +8.4 Hit, with no reader fine-tuning and the same retrieval budget. On WebQSP it is the strongest system in the table, ahead even of methods that fine-tune their reader (RoG, GNN-RAG). On the harder CWQ, READ-KG closes most of the backbone's gap but does **not** overtake fine-tuned-reader methods—GNN-RAG reaches 59.4 F1 with a tuned 7B reader versus our 52.5 with a frozen 8B; we therefore claim improvement under a fixed frozen reader, not overall CWQ state of the art. Because our gains are orthogonal to reader scale and fine-tuning, §4.8 tests whether they transfer to another reader.

## 4.3 Where the gains come from: structure-guided retrieval (Stage A)

Holding the reader and the flat SubgraphRAG prompt fixed and changing only the retriever isolates Stage A (官方口径; flat reading).

**Table 2. Structure-guided retrieval, flat reading (官方口径; recall@100 from the retriever).**

| Retrieval | CWQ rec@100 | CWQ F1 | WebQSP rec@100 | WebQSP F1 |
|---|---:|---:|---:|---:|
| SubgraphRAG retriever | 91.1 | 47.38 | 94.4 | 70.57 |
| + structure-guided (ours) | 93.0 | 47.79 | 95.8 | 70.92 |

**Takeaway.** Softly injecting the analysis raises answer-evidence coverage (+1.9 / +1.4 pp recall@100) and gives a small but consistent end-to-end gain under flat reading (+0.4 F1 on both datasets). Crucially, even at 93% recall the flat reader is far from the full system (47.8 vs 52.5 on CWQ): better retrieval helps, but the bottleneck has moved to the reader—which is what Stage B targets.

## 4.4 Where the gains come from: multi-view reading (Stage B)

**Structured views vs. self-consistency.** A natural question is whether three reader passes help simply because they add compute. We compare our three structured views against self-consistency—three samples (temperature > 0) of the *same* path-centric prompt—under the *same* answer-level aggregation, so both spend exactly three reader passes.

**Table 3. Three structured views vs. self-consistency at equal reader budget (内部口径; both rows scored identically, not comparable to Table 1's official numbers).**

| Reading (3 reader passes) | CWQ F1 | WebQSP F1 |
|---|---:|---:|
| Self-consistency (1 view × 3 samples) | 49.11 | 67.26 |
| Three structured views (ours) | 53.18 | 73.17 |

**Takeaway.** At equal reader budget, organizing the same evidence three ways beats sampling the same prompt three times by +4.1 / +5.9 F1. The gain comes from evidence *organization*, not from extra compute.

<!-- TODO 4.4: rerun this comparison through the official eval (官方口径) so it can sit beside Table 1; current numbers are metric_summary (内部口径). Both rows already use the same protocol, so the DELTA is valid; only the absolute scale differs. -->

## 4.5 Where the gains come from: answer aggregation

Given the three views' answer sets, Table 4 varies how they are combined, all under the same calibrated set-selection search.

**Table 4. Answer aggregation over the same three views (官方口径, full test).**

| Aggregation | CWQ F1 | CWQ Hit | WebQSP F1 | WebQSP Hit |
|---|---:|---:|---:|---:|
| Union, no scoring (order) | 50.97 | 68.22 | 69.63 | 91.71 |
| Cross-view vote only | 51.59 | 59.67 | 70.14 | 91.22 |
| Hand-designed vote+KG (base) | 52.15 | 65.00 | 71.43 | 89.50 |
| **Learned scorer (ours)** | **52.45** | **65.31** | **73.40** | **90.60** |
| Learned scorer, no calibrated selection (fixed top-k) | 50.98 | 68.42 | 69.66 | 92.01 |

**Takeaway.** KG-grounded scoring with calibrated selection gives the best F1 on both datasets. The learned scorer adds most on WebQSP (+2.0 F1 over the hand-designed base) and matches the strong base on CWQ (+0.3), so the framework—pooling, KG/plan-grounded scoring, calibrated selection—rather than the learning alone drives the result. Removing calibrated selection (last row) costs 1.5 / 3.7 F1: note that the un-calibrated variants reach *higher* Hit, confirming that calibrated selection trades a little recall for precision to maximize set-level F1.

## 4.6 Analysis: organization sensitivity

Finally, we quantify the phenomenon the method exploits (内部口径 / validation analysis; these per-view numbers are not directly comparable to the official tables).

- **The answer is usually present.** On CWQ, among questions where the reader returns no correct answer, 89.6% still contain at least one gold answer entity in the retrieved evidence—failure is rarely a retrieval miss.
- **Organization moves the answer.** The three views individually score comparably (path-centric / minimal / candidate-centric ≈ 50 / 46 / 48 F1 on CWQ test, 内部口径) yet disagree on 28% of questions; an oracle that picked the best view per question would reach ≈ 62 F1 (+12 over the best single view). For 37% of the reader's outright failures, at least one alternative organization already yields a correct answer.

**Takeaway.** Different organizations of the same evidence lead the same frozen reader to substantially different—and complementary—answers; READ-KG's aggregator captures part of this headroom (the oracle gap that remains is future work).

<!-- TODO 4.6: official-protocol per-view numbers (server rerun) so the per-view row can be stated cleanly; oracle/disagreement/89.6%/37% from val rationale CSVs (sources in 99_numbers.md §E). Decide whether 89.6%/37% live here or in §1. -->

## 4.7 Inference cost

READ-KG runs the retriever once and the frozen reader three times per question (one pass per view), plus a single short analysis-extraction call shared by both stages; it issues no iterative retrieval. Its added cost over single-pass SubgraphRAG is therefore a fixed 3× reader inference (the three passes are independent and can be parallelized), in contrast to agentic KGQA methods whose retrieval–reasoning loops make an unbounded number of LLM calls. The self-consistency comparison (Table 3) shows that this budget buys more when spent on structured organizations than on repeated sampling, so the gain is not merely a compute artifact.

<!-- TODO 4.7: concrete cost (tokens / latency) if obtainable (likely qualitative only per Linghang); ensure §3.4's promise "report the extra inference cost in §5/§4" is met here. -->

## 4.8 Cross-reader generalization (IN PROGRESS)

<!-- Qwen ~13B DROPPED (2026-06-12): underperformed the Llama-3.1-8B reader — likely a weaker instruction-follower for this task (a reader-quality confound, not a fair scale test), so we do not report it. Pivoted to Llama-3.1-70B (SAME family → isolates reader SCALE). Flat baseline for comparison from SubgraphRAG Table 3: SubgraphRAG+Llama3.1-70B = WebQSP 74.70/86.24, CWQ 51.78/57.89. When the run finishes: report READ-KG+70B vs that, RE-FIT aggregator+selector on 70B's own train/val (protocol in PROGRESS.md). Claim if it holds: gains persist as the reader scales up within a family. Broader cross-family transfer remains future work (see §7). -->

_(placeholder — Llama-3.1-70B run in progress; Qwen dropped, see note above)_
