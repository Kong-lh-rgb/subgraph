import json
import math
import os
import re
import string
from argparse import ArgumentParser
from collections import Counter, deque

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def normalize_triple(triple):
    return tuple(triple[:3])


def build_adjacency(triples):
    adjacency = {}
    for head, _, tail in triples:
        adjacency.setdefault(head, set()).add(tail)
        adjacency.setdefault(tail, set()).add(head)
    return adjacency


def has_reachability(adjacency, source_nodes, target_nodes):
    valid_sources = [node for node in source_nodes if node in adjacency]
    valid_targets = set(node for node in target_nodes if node in adjacency)
    if len(valid_sources) == 0 or len(valid_targets) == 0:
        return 0.0
    queue = deque(valid_sources)
    visited = set(valid_sources)
    while queue:
        cur = queue.popleft()
        if cur in valid_targets:
            return 1.0
        for nxt in adjacency[cur]:
            if nxt in visited:
                continue
            visited.add(nxt)
            queue.append(nxt)
    return 0.0


def lower_and_strip_punctuation(text):
    exclude = set(string.punctuation)
    text = text.lower()
    text = ''.join(ch for ch in text if ch not in exclude)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"\b(<pad>)\b", " ", text)
    return " ".join(text.split())


def match(prediction, answer):
    return lower_and_strip_punctuation(answer) in lower_and_strip_punctuation(prediction)


def extract_pred_list(prediction_text):
    lines = [
        line for line in prediction_text.split("\n")
        if 'ans:' in line and 'none' not in line.lower()
    ]
    dedup = []
    seen = set()
    for line in lines:
        if line not in seen:
            dedup.append(line)
            seen.add(line)
    return dedup


def eval_hit_from_record(record):
    answers = record.get('ground_truth', [])
    if not isinstance(answers, list):
        answers = [answers]
    pred_list = extract_pred_list(record.get('prediction', ''))
    if len(pred_list) == 0:
        return 0
    top_pred = pred_list[0]
    for answer in answers:
        if match(top_pred, answer) or match(top_pred.split('ans:')[-1].strip(), answer):
            return 1
    return 0


def load_reason_hits(path):
    if path is None:
        return None
    result = {}
    with open(path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            result[record['id']] = {
                'hit': eval_hit_from_record(record),
                'prediction': record.get('prediction', ''),
                'ground_truth': record.get('ground_truth', []),
            }
    return result


def compute_sample_gap(sample_dict, k, noise_edge_threshold=0.9, noise_node_threshold=0.85):
    ranked_triples = [normalize_triple(triple) for triple in sample_dict.get('scored_triples', [])[:k]]
    gold_triples = [normalize_triple(triple) for triple in sample_dict.get('target_relevant_triples', [])]
    gold_set = set(gold_triples)
    pred_set = set(ranked_triples)

    pred_nodes = set()
    for head, _, tail in ranked_triples:
        pred_nodes.add(head)
        pred_nodes.add(tail)

    gold_nodes = set()
    for head, _, tail in gold_triples:
        gold_nodes.add(head)
        gold_nodes.add(tail)

    answer_entities = set(sample_dict.get('a_entity_in_graph', []))
    topic_entities = set(sample_dict.get('q_entity_in_graph', []))
    answer_present = 1.0 if len(pred_nodes & answer_entities) > 0 else 0.0
    gold_hit_count = len(gold_set & pred_set)
    gold_triple_recall = gold_hit_count / max(len(gold_set), 1)
    full_gold_covered = 1.0 if len(gold_set) > 0 and gold_hit_count == len(gold_set) else 0.0
    gold_node_recall = len(pred_nodes & gold_nodes) / max(len(gold_nodes), 1) if len(gold_nodes) > 0 else math.nan

    adjacency = build_adjacency(ranked_triples)
    topic_to_answer_reachability = has_reachability(adjacency, topic_entities, answer_entities)

    first_gold_rank = math.nan
    first_answer_rank = math.nan
    for rank, triple in enumerate(ranked_triples, start=1):
        if math.isnan(first_gold_rank) and triple in gold_set:
            first_gold_rank = rank
        if math.isnan(first_answer_rank) and (triple[0] in answer_entities or triple[2] in answer_entities):
            first_answer_rank = rank

    offpath_edge_ratio = 1.0 - (gold_hit_count / max(len(ranked_triples), 1))
    offpath_node_ratio = (
        len(pred_nodes - gold_nodes) / max(len(pred_nodes), 1)
        if len(pred_nodes) > 0 and len(gold_nodes) > 0 else math.nan
    )

    if answer_present == 0.0:
        main_bottleneck = 'answer_entity_missing'
    elif gold_hit_count == 0:
        main_bottleneck = 'gold_edge_missing'
    elif topic_to_answer_reachability == 0.0:
        main_bottleneck = 'disconnected_evidence'
    elif full_gold_covered == 1.0 and (
        offpath_edge_ratio >= noise_edge_threshold
        or (not math.isnan(offpath_node_ratio) and offpath_node_ratio >= noise_node_threshold)
    ):
        main_bottleneck = 'noise_overload'
    elif full_gold_covered == 1.0:
        main_bottleneck = 'gold_covered_compact'
    else:
        main_bottleneck = 'partial_gold_evidence'

    return {
        'answer_entity_recall': answer_present,
        'gold_triple_recall': gold_triple_recall,
        'full_gold_covered': full_gold_covered,
        'gold_node_recall': gold_node_recall,
        'topic_to_answer_reachability': topic_to_answer_reachability,
        'first_gold_rank': first_gold_rank,
        'first_answer_rank': first_answer_rank,
        'offpath_edge_ratio': offpath_edge_ratio,
        'offpath_node_ratio': offpath_node_ratio,
        'main_bottleneck': main_bottleneck,
    }


def aggregate_metrics(per_sample_rows, k):
    keys = [
        'answer_entity_recall',
        'gold_triple_recall',
        'full_gold_covered',
        'gold_node_recall',
        'topic_to_answer_reachability',
        'first_gold_rank',
        'first_answer_rank',
        'offpath_edge_ratio',
        'offpath_node_ratio',
    ]
    summary = {'K': k}
    for key in keys:
        values = [row[key] for row in per_sample_rows if not math.isnan(row[key])]
        summary[key] = float(np.mean(values)) if len(values) > 0 else math.nan
    bottlenecks = Counter(row['main_bottleneck'] for row in per_sample_rows)
    total = len(per_sample_rows)
    for name in [
        'answer_entity_missing',
        'gold_edge_missing',
        'disconnected_evidence',
        'partial_gold_evidence',
        'noise_overload',
        'gold_covered_compact',
    ]:
        summary[f'{name}_rate'] = bottlenecks[name] / max(total, 1)
    return summary


def aggregate_gap_subset(per_sample_rows, subset_ids, k, label):
    chosen = [row for row in per_sample_rows if row['sample_id'] in subset_ids]
    if len(chosen) == 0:
        return None, None
    summary = aggregate_metrics(chosen, k)
    summary['subset'] = label
    return summary, Counter(row['main_bottleneck'] for row in chosen)


def main(args):
    pred_dict = torch.load(args.path, map_location='cpu', weights_only=False)
    items = list(pred_dict.items())
    if args.start_idx is not None and args.start_idx > 0:
        items = items[args.start_idx:]
    if args.limit is not None:
        items = items[:args.limit]

    reason_a = load_reason_hits(args.reason_pred_a)
    reason_c = load_reason_hits(args.reason_pred_c)
    gap_subset_ids = set()
    if reason_a is not None and reason_c is not None:
        for sample_id in reason_a:
            if sample_id not in reason_c:
                continue
            if reason_a[sample_id]['hit'] == 0 and reason_c[sample_id]['hit'] == 1:
                gap_subset_ids.add(sample_id)

    k_list = [int(each) for each in args.k_list.split(',')]
    aggregate_rows = []
    detailed_rows = []

    for k in k_list:
        per_sample_rows = []
        for sample_id, sample_dict in tqdm(items, total=len(items), desc=f'analyze gap@{k}'):
            gap = compute_sample_gap(
                sample_dict,
                k=k,
                noise_edge_threshold=args.noise_edge_threshold,
                noise_node_threshold=args.noise_node_threshold,
            )
            gap['sample_id'] = sample_id
            gap['K'] = k
            if sample_id in gap_subset_ids:
                gap['subset'] = 'C_correct_A_wrong'
            else:
                gap['subset'] = 'all'
            per_sample_rows.append(gap)
            detailed_rows.append(gap)

        aggregate_rows.append(aggregate_metrics(per_sample_rows, k))
        if len(gap_subset_ids) > 0:
            subset_summary, subset_counter = aggregate_gap_subset(
                per_sample_rows,
                gap_subset_ids,
                k,
                label='C_correct_A_wrong',
            )
            if subset_summary is not None:
                aggregate_rows.append(subset_summary)
                print()
                print(f'Bottleneck breakdown for C_correct_A_wrong @ {k}:')
                for name, count in subset_counter.most_common():
                    print(f'  {name}: {count}')

    df = pd.DataFrame(aggregate_rows)
    report_str = df.to_string(index=False, float_format=lambda x: f'{x:.3f}')
    print()
    print(report_str)

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    output_stem = args.output_name or 'oracle_gap_analysis'

    txt_path = os.path.join(output_dir, f'{output_stem}.txt')
    csv_path = os.path.join(output_dir, f'{output_stem}.csv')
    detailed_csv_path = os.path.join(output_dir, f'{output_stem}_detailed.csv')

    with open(txt_path, 'w') as f:
        f.write(report_str + '\n')
    df.to_csv(csv_path, index=False)
    pd.DataFrame(detailed_rows).to_csv(detailed_csv_path, index=False)

    print()
    print(f'Saved summary text to: {txt_path}')
    print(f'Saved summary csv to: {csv_path}')
    print(f'Saved detailed csv to: {detailed_csv_path}')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('-p', '--path', type=str, required=True,
                        help='Path to baseline retrieval_result.pth or a subset result file')
    parser.add_argument('--k_list', type=str, default='50,100',
                        help='Comma-separated K values to analyze')
    parser.add_argument('--start_idx', type=int, default=0,
                        help='Optional starting sample index')
    parser.add_argument('--limit', type=int, default=None,
                        help='Optional cap on number of samples')
    parser.add_argument('--reason_pred_a', type=str, default=None,
                        help='Optional reasoning predictions jsonl for baseline A')
    parser.add_argument('--reason_pred_c', type=str, default=None,
                        help='Optional reasoning predictions jsonl for oracle C')
    parser.add_argument('--noise_edge_threshold', type=float, default=0.90,
                        help='Threshold for classifying a sample as noise-dominated by edge ratio')
    parser.add_argument('--noise_node_threshold', type=float, default=0.85,
                        help='Threshold for classifying a sample as noise-dominated by node ratio')
    parser.add_argument('--output_dir', type=str, default='logs',
                        help='Directory to save analysis outputs')
    parser.add_argument('--output_name', type=str, default=None,
                        help='Optional output stem')
    main(parser.parse_args())
