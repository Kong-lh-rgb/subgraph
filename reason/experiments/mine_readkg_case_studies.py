#!/usr/bin/env python3
"""Mine paper-ready READ-KG case studies.

The intended use is to find CWQ examples where the original flat-triples
baseline misses the answer, while READ-KG recovers it from noisy retrieved
evidence. The output is a JSONL file for auditing and a Markdown file that can
be edited into the paper.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REASON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REASON_DIR not in sys.path:
    sys.path.insert(0, REASON_DIR)

from apply_answer_verifier import (  # noqa: E402
    eval_record,
    extract_pred_values,
    likely_multi_answer,
    match_text,
    normalize_answers,
)

try:
    from analyze_topk_retrieval import (  # noqa: E402
        load_analysis_by_id,
        resolve_analysis_path,
        sample_scored_triples,
        torch_load,
    )
except ModuleNotFoundError:
    from experiments.analyze_topk_retrieval import (  # noqa: E402
        load_analysis_by_id,
        resolve_analysis_path,
        sample_scored_triples,
        torch_load,
    )


def load_predictions(path: str, filter_view: str | None = None) -> dict[str, dict]:
    records = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if filter_view and record.get("view") != filter_view:
                continue
            sample_id = record.get("id")
            if sample_id is None:
                continue
            sample_id = str(sample_id)
            if sample_id not in records:
                records[sample_id] = record
    return records


def as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def strip_triple(triple) -> tuple[str, str, str] | None:
    if not isinstance(triple, (list, tuple)) or len(triple) < 3:
        return None
    return (str(triple[0]), str(triple[1]), str(triple[2]))


def triple_key(triple) -> tuple[str, str, str] | None:
    stripped = strip_triple(triple)
    if stripped is None:
        return None
    return tuple(item.strip().lower() for item in stripped)


def triple_to_text(triple) -> str:
    stripped = strip_triple(triple)
    if stripped is None:
        return str(triple)
    return f"({stripped[0]}, {stripped[1]}, {stripped[2]})"


def unique_top_triples(sample: dict, k: int) -> list[tuple[str, str, str]]:
    output = []
    seen = set()
    for triple in sample_scored_triples(sample):
        stripped = strip_triple(triple)
        key = triple_key(triple)
        if stripped is None or key is None or key in seen:
            continue
        seen.add(key)
        output.append(stripped)
        if len(output) >= k:
            break
    return output


def target_triples(sample: dict) -> list[tuple[str, str, str]]:
    candidates = (
        sample.get("target_relevant_triples")
        or sample.get("gold_triples")
        or sample.get("target_triples")
        or []
    )
    output = []
    seen = set()
    for triple in candidates:
        stripped = strip_triple(triple)
        key = triple_key(triple)
        if stripped is None or key is None or key in seen:
            continue
        seen.add(key)
        output.append(stripped)
    return output


def triple_contains_any_answer(triple, answers: list[str]) -> bool:
    stripped = strip_triple(triple)
    if stripped is None:
        return False
    head, _, tail = stripped
    return any(match_text(head, answer) or match_text(tail, answer) for answer in answers)


def evidence_summary(sample: dict, answers: list[str], k: int, max_noise: int) -> dict:
    top_triples = unique_top_triples(sample, k)
    top_keys = {triple_key(triple) for triple in top_triples}
    targets = target_triples(sample)
    target_keys = {triple_key(triple) for triple in targets}
    retrieved_targets = [
        triple for triple in targets if triple_key(triple) in top_keys
    ]
    answer_triples = [
        triple for triple in top_triples if triple_contains_any_answer(triple, answers)
    ]
    noisy = []
    for triple in top_triples:
        key = triple_key(triple)
        if key in target_keys:
            continue
        if triple_contains_any_answer(triple, answers):
            continue
        noisy.append(triple)
    return {
        "top_k": k,
        "top_triple_count": len(top_triples),
        "target_triple_count": len(targets),
        "retrieved_target_triple_count": len(retrieved_targets),
        "gold_answer_triple_count": len(answer_triples),
        "noise_triple_count": len(noisy),
        "retrieved_target_triples": [triple_to_text(item) for item in retrieved_targets[:8]],
        "gold_answer_triples": [triple_to_text(item) for item in answer_triples[:8]],
        "noisy_triples": [triple_to_text(item) for item in noisy[:max_noise]],
    }


def has_constraints(analysis: dict | None, question: str) -> bool:
    analysis = analysis or {}
    if analysis.get("constraints"):
        return True
    q = str(question or "").lower()
    markers = (
        "after",
        "before",
        "during",
        "while",
        "when",
        "where",
        "whose",
        "that ",
        "which ",
        "who ",
        " in ",
        " from ",
    )
    return any(marker in q for marker in markers)


def difficulty_flags(ref_record: dict, analysis: dict | None, retrieval_sample: dict | None) -> dict[str, bool]:
    question = ref_record.get("question", "")
    answers = normalize_answers(ref_record)
    analysis = analysis or {}
    targets = target_triples(retrieval_sample or {})
    step_count = len(analysis.get("reasoning_steps", []) or [])
    return {
        "multi_hop": step_count >= 2 or len(targets) >= 2,
        "has_constraint": has_constraints(analysis, question),
        "multi_answer": len(answers) > 1 or likely_multi_answer(question),
    }


def combine_record(ref_record: dict, pred_record: dict | None) -> dict:
    record = dict(ref_record)
    if pred_record:
        record["prediction"] = pred_record.get("prediction", "")
    else:
        record["prediction"] = ""
    return record


def score_case(case: dict) -> tuple:
    return (
        case["method_metrics"]["f1"] - case["baseline_metrics"]["f1"],
        case["method_metrics"]["recall"] - case["baseline_metrics"]["recall"],
        sum(1 for value in case["difficulty"].values() if value),
        case["evidence"]["retrieved_target_triple_count"],
        case["evidence"]["gold_answer_triple_count"],
        case["evidence"]["noise_triple_count"],
    )


def mine_cases(args: argparse.Namespace) -> list[dict]:
    baseline = load_predictions(args.baseline_predictions, args.baseline_filter_view)
    method = load_predictions(args.method_predictions, args.method_filter_view)
    retrieval = torch_load(args.retrieval)
    analysis_path = resolve_analysis_path(args.dataset, args.split, args.analysis_path)
    analysis_by_id = load_analysis_by_id(analysis_path)

    common_ids = sorted(set(baseline) & set(method))
    cases = []
    for sample_id in common_ids:
        base_record = baseline[sample_id]
        method_record = method[sample_id]
        ref_record = method_record if method_record.get("ground_truth") else base_record
        if not ref_record.get("ground_truth"):
            continue
        retrieval_sample = retrieval.get(sample_id) or retrieval.get(base_record.get("id"))
        if not isinstance(retrieval_sample, dict):
            continue
        analysis = analysis_by_id.get(sample_id) or {}
        base_eval_record = combine_record(ref_record, base_record)
        method_eval_record = combine_record(ref_record, method_record)
        base_metrics = eval_record(base_eval_record)
        method_metrics = eval_record(method_eval_record)

        if method_metrics["f1"] <= base_metrics["f1"] + args.min_f1_gain:
            continue
        if method_metrics["recall"] < args.min_method_recall:
            continue
        if args.require_baseline_miss and base_metrics["recall"] >= 1.0:
            continue

        flags = difficulty_flags(ref_record, analysis, retrieval_sample)
        if args.require_difficulty and not any(flags.values()):
            continue

        answers = normalize_answers(ref_record)
        evidence = evidence_summary(retrieval_sample, answers, args.k, args.max_noise_triples)
        has_gold_evidence = (
            evidence["retrieved_target_triple_count"] >= args.min_retrieved_target_triples
            or evidence["gold_answer_triple_count"] >= args.min_gold_answer_triples
        )
        if not has_gold_evidence:
            continue
        if evidence["noise_triple_count"] < args.min_noise_triples:
            continue

        case = {
            "id": sample_id,
            "question": ref_record.get("question", ""),
            "ground_truth": answers,
            "difficulty": flags,
            "analysis": {
                "reasoning_steps": analysis.get("reasoning_steps", []),
                "constraints": analysis.get("constraints", []),
                "answer_type": analysis.get("answer_type", {}),
            },
            "baseline_prediction": base_record.get("prediction", ""),
            "baseline_answers": extract_pred_values(base_record.get("prediction", "")),
            "baseline_metrics": base_metrics,
            "method_prediction": method_record.get("prediction", ""),
            "method_answers": extract_pred_values(method_record.get("prediction", "")),
            "method_metrics": method_metrics,
            "evidence": evidence,
        }
        cases.append(case)

    cases.sort(key=score_case, reverse=True)
    return cases[: args.max_cases]


def write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_markdown(path: str, cases: list[dict], args: argparse.Namespace) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# READ-KG Case Study Candidates\n\n")
        handle.write(f"- Dataset: `{args.dataset}` `{args.split}`\n")
        handle.write(f"- Baseline: `{args.baseline_predictions}`\n")
        handle.write(f"- Method: `{args.method_predictions}`\n")
        handle.write(f"- Retrieval: `{args.retrieval}`\n")
        handle.write(f"- Top-k evidence inspected: `{args.k}`\n\n")
        for idx, case in enumerate(cases, start=1):
            difficulty = ", ".join(
                key for key, value in case["difficulty"].items() if value
            ) or "none"
            handle.write(f"## Case {idx}: `{case['id']}`\n\n")
            handle.write(f"**Question.** {case['question']}\n\n")
            handle.write(f"**Gold answers.** {', '.join(case['ground_truth'])}\n\n")
            handle.write(f"**Difficulty flags.** {difficulty}\n\n")
            handle.write(
                "**Baseline flat triples.** "
                f"answers={case['baseline_answers']} "
                f"F1={case['baseline_metrics']['f1']:.3f} "
                f"R={case['baseline_metrics']['recall']:.3f}\n\n"
            )
            handle.write(
                "**READ-KG.** "
                f"answers={case['method_answers']} "
                f"F1={case['method_metrics']['f1']:.3f} "
                f"R={case['method_metrics']['recall']:.3f}\n\n"
            )
            evidence = case["evidence"]
            handle.write(
                "**Evidence coverage.** "
                f"retrieved_target_triples={evidence['retrieved_target_triple_count']}/"
                f"{evidence['target_triple_count']}, "
                f"gold_answer_triples={evidence['gold_answer_triple_count']}, "
                f"noisy_triples={evidence['noise_triple_count']}\n\n"
            )
            if evidence["retrieved_target_triples"]:
                handle.write("**Retrieved target/gold-path triples.**\n\n")
                for triple in evidence["retrieved_target_triples"]:
                    handle.write(f"- {triple}\n")
                handle.write("\n")
            if evidence["gold_answer_triples"]:
                handle.write("**Retrieved triples containing gold answers.**\n\n")
                for triple in evidence["gold_answer_triples"]:
                    handle.write(f"- {triple}\n")
                handle.write("\n")
            if evidence["noisy_triples"]:
                handle.write("**Representative noisy triples.**\n\n")
                for triple in evidence["noisy_triples"]:
                    handle.write(f"- {triple}\n")
                handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Mine READ-KG paper case studies.")
    parser.add_argument("--dataset", default="cwq")
    parser.add_argument("--split", default="test")
    parser.add_argument("--baseline_predictions", required=True)
    parser.add_argument("--method_predictions", required=True)
    parser.add_argument("--retrieval", required=True)
    parser.add_argument("--analysis_path", default=None)
    parser.add_argument("--baseline_filter_view", default=None)
    parser.add_argument("--method_filter_view", default=None)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--max_cases", type=int, default=20)
    parser.add_argument("--max_noise_triples", type=int, default=8)
    parser.add_argument("--min_noise_triples", type=int, default=8)
    parser.add_argument("--min_f1_gain", type=float, default=0.0)
    parser.add_argument("--min_method_recall", type=float, default=0.999)
    parser.add_argument("--min_retrieved_target_triples", type=int, default=1)
    parser.add_argument("--min_gold_answer_triples", type=int, default=1)
    parser.add_argument("--require_baseline_miss", action="store_true", default=True)
    parser.add_argument("--allow_baseline_full_recall", dest="require_baseline_miss", action="store_false")
    parser.add_argument("--require_difficulty", action="store_true", default=True)
    parser.add_argument("--allow_easy", dest="require_difficulty", action="store_false")
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--output_md", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = mine_cases(args)
    write_jsonl(args.output_jsonl, cases)
    write_markdown(args.output_md, cases, args)
    print(f"selected_cases={len(cases)}")
    print(f"saved_jsonl={args.output_jsonl}")
    print(f"saved_markdown={args.output_md}")
    for case in cases[:5]:
        print(json.dumps({
            "id": case["id"],
            "question": case["question"],
            "ground_truth": case["ground_truth"],
            "baseline_answers": case["baseline_answers"],
            "method_answers": case["method_answers"],
            "difficulty": case["difficulty"],
            "evidence": {
                "retrieved_target_triple_count": case["evidence"]["retrieved_target_triple_count"],
                "gold_answer_triple_count": case["evidence"]["gold_answer_triple_count"],
                "noise_triple_count": case["evidence"]["noise_triple_count"],
            },
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
