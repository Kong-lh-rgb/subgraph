# 7 Limitations — draft v0.1 (2026-06-12)

> Status: drafted by Claude. PENDING Linghang review. Written to pre-empt reviewer objections honestly; can be folded into the Conclusion or kept as a standalone section per venue.

**Reader scale and fine-tuning.** READ-KG improves a *frozen* 8B reader without any fine-tuning, and on WebQSP it surpasses methods that fine-tune their reader. On the harder CWQ, however, it does not overtake fine-tuned-reader systems (e.g., GNN-RAG), and stronger readers such as GPT-4o score higher still. Our contribution is a gain that is orthogonal to reader scale and fine-tuning, not a claim of overall state of the art. Its transfer across readers is not yet fully established: we evaluate a scale-up within the same model family (§4.8), and broader transfer across reader families remains future work.

**Inference cost.** The method reads each question under three views, roughly tripling reader inference relative to a single-pass baseline. The overhead is bounded (no iterative retrieval) and the three passes are parallelizable, but it is a real cost, and the learned aggregator and calibrated selector must be re-fit when the reader changes.

**Dependence on an extracted analysis.** The structured analysis is produced by an LLM and can be inaccurate. We use it only as a soft signal and fall back to question-only behavior when it is invalid, but a wrong analysis can still bias retrieval and scoring. We also note a development-time inconsistency: the CWQ training-split analyses came from a different (hybrid) extractor than the inference-time Llama-3.1-8B.

**Constraints are cues, not constraints.** Numeric, temporal, ordinal, and comparison constraints enter the pipeline as soft features; we do not execute them. The system therefore gives no guarantee that a returned answer satisfies a stated constraint—indeed, some benchmark gold answers do not satisfy their own stated constraints.

**Calibrated set selection.** The set selector is tuned on a validation split and is dataset-specific, introducing a small number of hyper-parameters and assuming the validation distribution is representative of test.

**Scope of evaluation.** We evaluate on two English, Freebase-based KGQA benchmarks; generalization to other knowledge graphs, languages, and answer formats is untested. We also inherit known label leakage in CWQ (a large fraction of test answers appear in the training set), which advantages tuning-based methods and affects all systems evaluated on this benchmark.
