# READ-KG Three-View Reproduction

This is the stable reproduction path for the best three-view READ-KG result.
The official evidence views are:

- `pathfirst`
- `minimal`
- `candidate`

Exploratory query-graph, proof-front, qg-submodular, qg-annotated, qg-policy,
reader-internal-signal, and usability-policy branches have been removed from
the reproduction path to keep the code focused on the stable method.

## Code Surface

The stable reproduction path keeps only these READ-KG Stage-B components:

- Entry points: `run_readkg_stage_b.sh`, `run_readkg_webqsp_stage_b.sh`
- Three-view Reader: `probe_evidence_views.py`, `run_reader_from_prompts.py`
- Answer scoring: `train_multiview_aggregator.py`,
  `apply_multiview_aggregator.py`, `multiview_learning_utils.py`,
  `apply_answer_verifier.py`, `rule_score_utils.py`, `multiview_aggregate.py`
- Set selection: `search_set_selector.py`, `apply_set_selector.py`
- Official metrics: `evaluate_readkg_official.py`,
  `metrics/evaluate_results.py`, `metrics/evaluate_results_corrected.py`
- Evidence/data helpers: `preprocess/evidence_organizer.py`,
  `preprocess/prepare_data.py`, `preprocess/prepare_prompts.py`

## CWQ

Run from the `reason` directory after `conda activate reasoner`:

Fast cached verification, no Reader call:

```bash
bash run_readkg_stage_b.sh preflight
bash run_readkg_stage_b.sh verify_cached
bash run_readkg_stage_b.sh eval_official
```

This reuses the cached three-view Reader outputs, answer-level scorer, and
validation-calibrated set selector. It writes a temporary verification output
and compares it against the cached best full-test output with `cmp`.
`eval_official` additionally computes full/sub paper metrics using the same
test retrieval file as the Reader by default.

Full reproduction path:

```bash
bash run_readkg_stage_b.sh preflight
bash run_readkg_stage_b.sh train3000_reader
bash run_readkg_stage_b.sh train3000_scorer
bash run_readkg_stage_b.sh val_selector
bash run_readkg_stage_b.sh test_reader
bash run_readkg_stage_b.sh test_apply
bash run_readkg_stage_b.sh eval_official
```

The fixed CWQ output names are:

- Train reader predictions: `logs/cwq_view_probe_train3000_3view/predictions.jsonl`
- Val reader predictions: `logs/cwq_view_probe_val800_3view_real/predictions.jsonl`
- Test reader predictions: `logs/cwq_view_probe_testfull_3view/predictions.jsonl`
- Answer-level scorer checkpoint: `mscav_ckpt/cwq_train3000_learned_aggregator.pth`
- Val selector config: `logs/cwq_val800_selector_family_best.json`
- Test output: `logs/cwq_testfull_readkg_selector_family_set.jsonl`
- Verification output: `logs/cwq_testfull_readkg_selector_family_set.verify.jsonl`
- Official eval retrieval/sample file: `retrieve/cwq_entityref_gate_soft_May18-21:48:31/retrieval_result_top500.pth`
- Official eval summary: `logs/cwq_testfull_readkg_selector_family_official_eval.json`

## WebQSP

Fast cached verification, no Reader call:

```bash
bash run_readkg_webqsp_stage_b.sh preflight
bash run_readkg_webqsp_stage_b.sh verify_cached
bash run_readkg_webqsp_stage_b.sh eval_official
```

Full reproduction path:

```bash
bash run_readkg_webqsp_stage_b.sh preflight
bash run_readkg_webqsp_stage_b.sh train_reader
bash run_readkg_webqsp_stage_b.sh val_reader
bash run_readkg_webqsp_stage_b.sh train_scorer
bash run_readkg_webqsp_stage_b.sh val_selector
bash run_readkg_webqsp_stage_b.sh test_reader
bash run_readkg_webqsp_stage_b.sh test_apply
bash run_readkg_webqsp_stage_b.sh eval_official
```

Use `make_trainval_retrieval` only if the WebQSP train/val retrieval files are
missing.

The fixed WebQSP output names are:

- Train reader predictions: `logs/webqsp_view_probe_train_3view/predictions.jsonl`
- Val reader predictions: `logs/webqsp_view_probe_val_3view/predictions.jsonl`
- Test reader predictions: `logs/webqsp_view_probe_testfull_3view/predictions.jsonl`
- Answer-level scorer checkpoint: `mscav_ckpt/webqsp_learned_aggregator.pth`
- Val selector config: `logs/webqsp_val_selector_family_best.json`
- Test output: `logs/webqsp_testfull_readkg_selector_family_set.jsonl`
- Verification output: `logs/webqsp_testfull_readkg_selector_family_set.verify.jsonl`
- Official eval retrieval/sample file: `retrieve/webqsp_entityref_gate_soft_May18-15:43:26/retrieval_result_top500.pth`
- Official eval summary: `logs/webqsp_testfull_readkg_selector_family_official_eval.json`

## Method Summary

The Stage-B method first runs the Reader on three evidence organizations
(`pathfirst`, `minimal`, `candidate`). It then pools answer candidates from all
views, scores candidates with a lightweight answer-level scorer using
cross-view and KG-grounded features, and applies a validation-calibrated set
selector to decide the final answer set.

The `mscav_ckpt` directory name is historical. In reports and papers, refer to
the checkpoint as the answer-level multi-view scorer, not as an MSCAV evidence
organizer.

## Reproduction Status

Use `verify_cached` to prove prediction-level reproduction. It should print
`EXACT_MATCH` when the regenerated final predictions match the cached best
output byte-for-byte.

Use `eval_official` after `verify_cached` when you want table metrics. By
default, it uses the current Stage-B test retrieval file as the full/sub metric
sample file. If you need to reproduce an older table that used historical
`scored_triples/*.pth` files, override `SCORED_TRIPLES=/path/to/file.pth`.
