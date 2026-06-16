# 5 Implementation Details — draft v0.1 (2026-06-12)

> Status: drafted by Claude from configs / run scripts / code. PENDING Linghang review. [verify] tags mark values to confirm before camera-ready. Hyper-parameter sources in 03_method.md TODOs and the repo configs.

## 5.1 Datasets and evaluation

We evaluate on WebQSP (2,776 train / 246 val / 1,628 test) and ComplexWebQuestions (CWQ; ≈27.6k train / 3,519 val / 3,531 test) over Freebase. For WebQSP we follow prior work and drop the 11 test questions with empty gold-answer sets (1,639 → 1,628). We use the official SubgraphRAG evaluation scripts and report Macro-F1, Hit (a question counts as a Hit if any predicted answer matches any gold answer), and Hit@1.

## 5.2 Structured question analysis

The analysis is produced by prompting an instruction-following LLM once per question against a fixed JSON schema (topic entities, answer type, relation intents, ordered reasoning steps, constraint cues) with two in-context examples; outputs are schema-validated, malformed fields are repaired or dropped, and unusable extractions fall back to question-only behavior. **At inference the extractor is the same frozen Llama-3.1-8B-Instruct used as the reader, on both datasets**—so no model larger than the 8B reader is used at test time. The only exception is the CWQ *training* split, whose analyses were produced by a Llama/Qwen hybrid during development; this affects only the data the retriever and aggregator are trained on, not inference. We serialize the full analysis and each reasoning step to text and encode them with gte-large-en-v1.5, the same encoder used for entity and relation text; the extraction is cached and shared by both stages. <!-- WebQSP test: 1595/1628 questions had a usable analysis; the rest use the question-only fallback. -->

## 5.3 Retriever

We build on SubgraphRAG's directional-distance-encoding (DDE) retriever: 2 forward and 2 reverse propagation rounds with topic-entity positional encoding. Our relation gate is a two-layer MLP (hidden size 128, dropout 0.1) over $[\,c_\ell; r; c_\ell\odot r; |c_\ell-r|\,]$ with a softmax over incoming edges; the relation-weighted and mean messages are mixed with $\beta=0.08$, and the per-round condition blends the question and step embeddings with $\alpha=0.3$. The structural gate is a sigmoid mapped to $[\gamma_{\min},\gamma_{\max}]=[0.6,1.0]$ with slope $\lambda=4.0$ and threshold $\theta=1.5$ steps, scaling the relation mixing and the analysis blend. The triple scorer is a two-layer MLP over the question embedding, DDE-encoded endpoints, the relation embedding, and 7 plan-grounded features (relation / triple / endpoint similarities to the step and analysis embeddings, and a top-2 grounded-relation indicator). It is trained with a binary relevance objective (Adam, learning rate $10^{-3}$, early stopping with patience 10) against gold-reasoning-path distant supervision—the same labels as the backbone. We retrieve the top $K=100$ triples. <!-- WebQSP caps training subgraphs at 12,000 edges. contrastive loss weight = 0 → BCE only; do not mention contrastive. -->

## 5.4 Reader

The reader is Llama-3.1-8B-Instruct, frozen, decoded greedily (temperature 0, frequency penalty 0.16, up to 4,000 new tokens, max captured sequence length 8,192), prompted with a system instruction and in-context demonstrations (SubgraphRAG's `sys_icl_dc` prompt). It is invoked once per view; the three calls are independent.

## 5.5 Evidence views

All three views are built from the same top-100 triples. The path-centric and candidate-centric views surface up to 8 candidate entities, each with up to 5 supporting triples; the minimal view caps the evidence at 48 triples. (Code-to-paper name map: `pathfirst` → path-centric, `minimal` → minimal, `candidate` → candidate-centric.)

## 5.6 Answer aggregator and set selection

The aggregator is a linear model over 35 features spanning three families—cross-view agreement, knowledge-graph support, and plan support (full list in Appendix [X]). It is trained on the training split's pooled candidates with a binary objective (learning rate $5\times10^{-3}$, 50 epochs, 20% internal validation, class-balanced); concretely we use 3,000 CWQ and ~2,848 WebQSP training questions' three-view reader outputs. The set selector grid-searches, on the validation split (800 CWQ / 250 WebQSP questions), the number of answers to emit, a per-answer score floor, a maximum score gap from the top, and a target-count mode, maximizing answer-set F1; the chosen configuration is then frozen for test. The search selects a fixed budget of 16 answers with a score gap of 1.5 on CWQ, and 32 answers with a gap of 3.0 on WebQSP.

## 5.7 Compute

Per question, READ-KG issues one analysis-extraction call, runs the retriever once, and invokes the reader three times (one per view); the reader passes are independent and parallelizable. The only trained components are the lightweight retriever and the linear aggregator, both fit on the standard training split. <!-- [verify] hardware/GPU; per-question wall-clock if obtainable. -->

## 5.8 Reproducibility

We release code, configurations, the cached structured-analysis extractions, and the trained retriever and aggregator checkpoints [anonymized link] so that all reported numbers can be reproduced exactly. <!-- anonymous.4open.science for double-blind -->
