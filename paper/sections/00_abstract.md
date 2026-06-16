# Abstract — v0.4 (working draft, 2026-06-12)

> Status: v0.4 — honesty pass (Linghang review): KG evidence (not just triples); softened "most work"→"existing methods focus on acquisition/selection/filtering"; precise failure stat (questions with no correct answer → ≥1 gold answer entity in evidence); 37% reframed as "alternative organizations CAN recover" (oracle-over-views, not auto-recovery); reader-call transparency (graph retrieved once, reader invoked once per view); DROPPED "same 8B reader" (WebQSP baseline is the published number, not our reproduction — §4 must footnote reproduced-vs-cited); constraints→constraint cues. Final polish still LAST. Only [NAME] outstanding.

Knowledge graph question answering (KGQA) with large language models (LLMs) typically follows a retrieve-then-generate paradigm: a retriever collects evidence from the graph—triples, paths, or subgraphs—and a frozen reader LLM generates answers from the verbalized evidence. Existing methods largely focus on evidence acquisition, selection, or filtering, yet better retrieval does not guarantee better answers. On ComplexWebQuestions, we find that on nearly 90% of the questions where the reader produces no correct answer, the retrieved evidence already contains at least one gold answer entity, and alternative organizations of the same evidence can recover 37% of these failures—revealing an evidence hand-off gap between the retriever and the reader. We propose [NAME], a reader-oriented framework that helps the LLM exploit imperfect retrieval rather than relying on noise filtering alone. An LLM first extracts a structured analysis of the question—relation intents, ordered reasoning steps, and constraint cues—that conditions both stages. During retrieval, it is softly injected into triple scoring to improve evidence coverage under the same budget. During reading, the retrieved evidence is organized into three complementary views (path-centric, minimal, and candidate-centric), read independently by the frozen reader, and aggregated by a KG-grounded scorer with calibrated answer selection; the graph is retrieved once and the same frozen reader is invoked once per view, with no reader fine-tuning. On ComplexWebQuestions and WebQSP, [NAME] reaches 52.5 and 73.4 macro-F1, improving over the SubgraphRAG baseline by 5.1 and 2.8 points.

## Placeholders

- `[N]%` — RESOLVED: nearly 90% (CWQ exact 89.6%, 206/230 failures; WebQSP 58.3%). Scoped to ComplexWebQuestions in the text.
- `[X]/[Y]` — RESOLVED: +5.1 (CWQ) / +2.8 (WebQSP) F1 vs SubgraphRAG baseline. CWQ 47.38 = OUR reproduction (Llama-3.1-8B); WebQSP 70.57 = PUBLISHED number (also Llama-3.1-8B). Abstract no longer claims "same 8B reader" (WebQSP is cited, not reproduced); §4 MUST footnote which is reproduced vs cited. Hit deltas larger: +8.4 / +4.0.
- `[NAME]` — READ-KG pending collision check on arXiv/Scholar.

## Banned claims (do not reintroduce)

- "尤其在复杂问题上提升更明显" — Stage-B ablation delta is LARGER on WebQSP (+3.77 vs +1.48). Only the phenomenon-level claim is supported (view disagreement 28% vs 19%, rescue 37.4% vs 31.25%).
- "learned scorer is crucial" — on CWQ learned vs hand-designed base is +0.30 F1 only.
