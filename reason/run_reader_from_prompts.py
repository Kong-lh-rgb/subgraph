"""Run Reader inference from prebuilt prompts without keeping the packer on GPU."""

import argparse
import csv
import json
import os
from collections import defaultdict

from tqdm import tqdm

from apply_answer_verifier import eval_record
from llm_utils import llm_inf_all_batch, llm_init
from main import get_defined_prompts


def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(records, views):
    grouped = defaultdict(list)
    for record in records:
        grouped[record["view"]].append(eval_record(record))
    rows = []
    for view in views:
        metrics = grouped.get(view, [])
        if not metrics:
            continue
        rows.append({
            "view": view,
            "count": len(metrics),
            "hit": sum(item["hit"] for item in metrics) / len(metrics),
            "f1": sum(item["f1"] for item in metrics) / len(metrics),
            "precision": sum(item["precision"] for item in metrics) / len(metrics),
            "recall": sum(item["recall"] for item in metrics) / len(metrics),
            "no_answer": sum(item["no_answer"] for item in metrics) / len(metrics),
        })
    return rows


def main(args):
    prompts = load_jsonl(args.prompts)
    if not prompts:
        raise ValueError(f"No prompts found: {args.prompts}")
    completed_rows = load_jsonl(args.output_path)
    completed = {(row["id"], row["view"]) for row in completed_rows}
    views = list(dict.fromkeys(row["view"] for row in prompts))
    pending = [row for row in prompts if (row["id"], row["view"]) not in completed]
    print(
        f"prompts={len(prompts)} completed={len(completed_rows)} "
        f"pending={len(pending)} views={views}"
    )
    if pending:
        sys_prompt, cot_prompt = get_defined_prompts(
            "scored_100",
            args.model_name,
            args.llm_mode,
        )
        llm = llm_init(
            args.model_name,
            args.tensor_parallel_size,
            args.max_seq_len_to_capture,
            args.max_tokens,
            args.seed,
            args.temperature,
            args.frequency_penalty,
        )
        batch_size = max(1, args.batch_size)
        progress = tqdm(total=len(pending), desc="reader prompts")
        for batch_start in range(0, len(pending), batch_size):
            batch = pending[batch_start: batch_start + batch_size]
            llm_records = [
                {
                    "sys_query": sys_prompt,
                    "user_query": prompt["user_query"],
                    "cot_query": cot_prompt,
                }
                for prompt in batch
            ]
            predictions = llm_inf_all_batch(
                llm,
                llm_records,
                args.llm_mode,
                args.model_name,
            )
            for prompt, prediction in zip(batch, predictions):
                output = {
                    "id": prompt["id"],
                    "view": prompt["view"],
                    "question": prompt["question"],
                    "ground_truth": prompt["ground_truth"],
                    "prediction": prediction[0],
                }
                append_jsonl(args.output_path, output)
                completed_rows.append(output)
            progress.update(len(batch))
        progress.close()
    summary = summarize(completed_rows, views)
    write_csv(args.summary_csv, summary)
    print(f"Saved predictions to: {args.output_path}")
    print(f"Saved summary to: {args.summary_csv}")
    for row in summary:
        print(json.dumps(row, ensure_ascii=False))


def parse_args():
    parser = argparse.ArgumentParser("Run Reader inference from cached prompts.")
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument(
        "-m",
        "--model_name",
        default="/root/autodl-tmp/hf_cache/Meta-Llama-3.1-8B-Instruct",
    )
    parser.add_argument("--llm_mode", default="sys_icl_dc")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--max_seq_len_to_capture", type=int, default=8192)
    parser.add_argument("--max_tokens", type=int, default=4000)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--frequency_penalty", type=float, default=0.16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
