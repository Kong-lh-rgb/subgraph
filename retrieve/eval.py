import os

import numpy as np
import pandas as pd
import torch


def get_ranked_triples(sample_dict, field_name):
    triple_entries = sample_dict.get(field_name, [])
    ranked_triples = []
    for triple_entry in triple_entries:
        if len(triple_entry) < 3:
            continue
        ranked_triples.append((triple_entry[0], triple_entry[1], triple_entry[2]))
    return ranked_triples


def get_first_hit_rank(ranked_triples, relevant_triples):
    for rank, triple in enumerate(ranked_triples, start=1):
        if triple in relevant_triples:
            return rank
    return None


def compute_sample_metrics(sample_id, sample_dict, gpt_triple_dict, field_name, k_list):
    ranked_triples = get_ranked_triples(sample_dict, field_name)
    if len(ranked_triples) == 0:
        return None

    sample_metrics = {
        'sample_id': sample_id,
        'field': field_name,
        'question': sample_dict.get('question', ''),
        'num_ranked_triples': len(ranked_triples),
        'ans_gold_n': len(sample_dict.get('a_entity_in_graph', [])),
        'sp_gold_n': len(sample_dict.get('target_relevant_triples', [])),
    }

    a_entity_in_graph = set(sample_dict.get('a_entity_in_graph', []))
    shortest_path_triples = set(sample_dict.get('target_relevant_triples', []))
    gpt_triples = set(gpt_triple_dict.get(sample_id, []))
    sample_metrics['gpt_gold_n'] = len(gpt_triples)

    if len(gpt_triples) > 0:
        first_hit_rank = get_first_hit_rank(ranked_triples, gpt_triples)
        sample_metrics['first_hit_rank'] = first_hit_rank if first_hit_rank is not None else np.nan
        sample_metrics['reciprocal_rank'] = 0.0 if first_hit_rank is None else 1.0 / first_hit_rank
        sample_metrics['gpt_in_top100'] = 1 if get_first_hit_rank(ranked_triples[:100], gpt_triples) is not None else 0
    else:
        sample_metrics['first_hit_rank'] = np.nan
        sample_metrics['reciprocal_rank'] = np.nan
        sample_metrics['gpt_in_top100'] = np.nan

    for k in k_list:
        triples_k = ranked_triples[:k]
        triples_k_set = set(triples_k)
        entities_k = {triple[0] for triple in triples_k} | {triple[2] for triple in triples_k}

        if len(a_entity_in_graph) > 0:
            sample_metrics[f'ans_recall@{k}'] = len(a_entity_in_graph & entities_k) / len(a_entity_in_graph)
        else:
            sample_metrics[f'ans_recall@{k}'] = np.nan

        if len(shortest_path_triples) > 0:
            sp_hit_count = len(shortest_path_triples & triples_k_set)
            sample_metrics[f'sp_recall@{k}'] = sp_hit_count / len(shortest_path_triples)
            sample_metrics[f'sp_hit@{k}'] = 1.0 if sp_hit_count > 0 else 0.0
            sample_metrics[f'sp_noise_top{k}'] = sum(1 for triple in triples_k if triple not in shortest_path_triples)
            sample_metrics[f'sp_noise_ratio@{k}'] = sample_metrics[f'sp_noise_top{k}'] / max(len(triples_k), 1)
        else:
            sample_metrics[f'sp_recall@{k}'] = np.nan
            sample_metrics[f'sp_hit@{k}'] = np.nan
            sample_metrics[f'sp_noise_top{k}'] = np.nan
            sample_metrics[f'sp_noise_ratio@{k}'] = np.nan

        if len(gpt_triples) > 0:
            gpt_hit_count = len(gpt_triples & triples_k_set)
            sample_metrics[f'gpt_recall@{k}'] = gpt_hit_count / len(gpt_triples)
            sample_metrics[f'gpt_hit@{k}'] = 1.0 if gpt_hit_count > 0 else 0.0
            sample_metrics[f'gpt_noise_top{k}'] = sum(1 for triple in triples_k if triple not in gpt_triples)
            sample_metrics[f'gpt_noise_ratio@{k}'] = sample_metrics[f'gpt_noise_top{k}'] / max(len(triples_k), 1)
        else:
            sample_metrics[f'gpt_recall@{k}'] = np.nan
            sample_metrics[f'gpt_hit@{k}'] = np.nan
            sample_metrics[f'gpt_noise_top{k}'] = np.nan
            sample_metrics[f'gpt_noise_ratio@{k}'] = np.nan

    return sample_metrics


def summarize_per_sample_df(per_sample_df, k_list, field_name):
    summary = {
        'field': field_name,
        'num_samples': len(per_sample_df),
        'num_samples_with_gpt': int(per_sample_df['gpt_gold_n'].fillna(0).gt(0).sum()),
        'first_hit_rank': per_sample_df['first_hit_rank'].dropna().mean(),
        'mrr': per_sample_df['reciprocal_rank'].dropna().mean(),
    }

    for k in k_list:
        for metric_name in [
            'ans_recall',
            'sp_recall',
            'gpt_recall',
            'sp_hit',
            'gpt_hit',
            'sp_noise_top',
            'gpt_noise_top',
            'sp_noise_ratio',
            'gpt_noise_ratio',
        ]:
            col = f'{metric_name}@{k}' if 'ratio' in metric_name or 'recall' in metric_name or 'hit' in metric_name else f'{metric_name}{k}'
            if col in per_sample_df.columns:
                summary[col] = per_sample_df[col].dropna().mean()

    return summary


def build_problem_type_summary(per_sample_df):
    gpt_df = per_sample_df[per_sample_df['gpt_gold_n'] > 0].copy()
    total = len(gpt_df)
    if total == 0:
        return {}

    summary = {
        'num_samples_total': int(len(per_sample_df)),
        'num_samples_with_gpt': int(total),
        'sorting_issue_count': int(((gpt_df['gpt_in_top100'] == 1) & (gpt_df['first_hit_rank'] > 10)).sum()),
        'recall_failure_count': int((gpt_df['gpt_in_top100'] == 0).sum()),
        'large_gold_count': int((gpt_df['gpt_gold_n'] >= 50).sum()),
        'high_noise_top10_count': int((gpt_df.get('gpt_noise_top10', pd.Series(dtype=float)) >= 8).sum()),
        'high_noise_top20_count': int((gpt_df.get('gpt_noise_top20', pd.Series(dtype=float)) >= 16).sum()),
        'high_noise_top100_count': int((gpt_df.get('gpt_noise_top100', pd.Series(dtype=float)) >= 80).sum()),
    }
    return summary


def print_field_summary(summary, problem_summary, k_list):
    print('=== Overall Retrieval Metrics ===')
    table_rows = []
    for k in k_list:
        table_rows.append({
            'K': k,
            'ans_recall': round(summary.get(f'ans_recall@{k}', np.nan), 3),
            'sp_recall': round(summary.get(f'sp_recall@{k}', np.nan), 3),
            'gpt_recall': round(summary.get(f'gpt_recall@{k}', np.nan), 3),
            'sp_hit_rate': round(summary.get(f'sp_hit@{k}', np.nan), 3),
            'gpt_hit_rate': round(summary.get(f'gpt_hit@{k}', np.nan), 3),
            'sp_noise_count': round(summary.get(f'sp_noise_top{k}', np.nan), 3),
            'gpt_noise_count': round(summary.get(f'gpt_noise_top{k}', np.nan), 3),
            'sp_noise_ratio': round(summary.get(f'sp_noise_ratio@{k}', np.nan), 3),
            'gpt_noise_ratio': round(summary.get(f'gpt_noise_ratio@{k}', np.nan), 3),
        })
    print(pd.DataFrame(table_rows).to_string(index=False))
    print()

    print('=== Problem-Type Analysis (based on GPT gold) ===')
    print(f"总样本数: {problem_summary.get('num_samples_total', 0)}")
    print(f"有 GPT gold 的样本数: {problem_summary.get('num_samples_with_gpt', 0)}")
    print()

    total_gpt = max(problem_summary.get('num_samples_with_gpt', 0), 1)
    problem_items = [
        ('排序问题型（gold in top100, 但 first_hit_rank > 10）', 'sorting_issue_count'),
        ('召回失败型（gold 不在 top100）', 'recall_failure_count'),
        ('大 gold 集型（gold_n >= 50）', 'large_gold_count'),
        ('高噪声前排型（noise_top10 >= 8）', 'high_noise_top10_count'),
        ('高噪声前排型（noise_top20 >= 16）', 'high_noise_top20_count'),
        ('高噪声 top100（noise_top100 >= 80）', 'high_noise_top100_count'),
    ]
    for label, key in problem_items:
        count = problem_summary.get(key, 0)
        print(f'{label}:')
        print(f'  数量: {count} | 占比: {count / total_gpt:.3f}')
        print()

    print('=== Rank Quality ===')
    print(f"GPT first_hit_rank 平均值: {summary.get('first_hit_rank', np.nan):.3f}")
    print(f"GPT MRR: {summary.get('mrr', np.nan):.3f}")


def save_dataframe(df, output_dir, filename):
    if output_dir is None:
        return None
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, filename)
    df.to_csv(output_path, index=False)
    return output_path


def _safe_mean(values):
    return np.nan if len(values) == 0 else float(np.mean(values))


def classify_promotions(sample_dict, coarse_topk, rerank_topk, rerank_details):
    promoted = [triple for triple in rerank_topk if triple not in coarse_topk]
    demoted = [triple for triple in coarse_topk if triple not in rerank_topk]

    promoted_motif_rich_direct_weak = 0
    demoted_direct_strong = 0

    detail_by_triple = {}
    if len(rerank_details) > 0:
        coarse_by_rank = {}
        rerank_by_rank = {}
        for detail in rerank_details.values():
            coarse_rank = detail.get('coarse_rank')
            reranked_rank = detail.get('reranked_rank')
            if coarse_rank is not None:
                coarse_by_rank[int(coarse_rank)] = detail
            if reranked_rank is not None:
                rerank_by_rank[int(reranked_rank)] = detail

        for idx, triple_entry in enumerate(sample_dict.get('coarse_scored_triples', []), start=1):
            if len(triple_entry) >= 3 and idx in coarse_by_rank:
                detail_by_triple[(triple_entry[0], triple_entry[1], triple_entry[2])] = coarse_by_rank[idx]
        for idx, triple_entry in enumerate(sample_dict.get('reranked_scored_triples', []), start=1):
            if len(triple_entry) >= 3 and idx in rerank_by_rank:
                detail_by_triple[(triple_entry[0], triple_entry[1], triple_entry[2])] = rerank_by_rank[idx]

    for triple in promoted:
        detail = detail_by_triple.get(triple)
        if detail is None:
            continue
        motif_count = detail.get('motif_count', 0.0)
        q_triple_sim = detail.get('q_triple_sim', 0.0)
        direct_score = detail.get('direct_score', detail.get('final_score', 0.0))
        struct_score = detail.get('struct_score', detail.get('final_score', 0.0))
        if motif_count >= 2 and q_triple_sim < 0.55 and direct_score <= struct_score:
            promoted_motif_rich_direct_weak += 1

    for triple in demoted:
        detail = detail_by_triple.get(triple)
        if detail is None:
            continue
        q_triple_sim = detail.get('q_triple_sim', 0.0)
        direct_score = detail.get('direct_score', detail.get('final_score', 0.0))
        struct_score = detail.get('struct_score', detail.get('final_score', 0.0))
        if q_triple_sim >= 0.60 or direct_score > struct_score:
            demoted_direct_strong += 1

    return {
        'promoted_into_top10_count': len(promoted),
        'demoted_from_top10_count': len(demoted),
        'promoted_motif_rich_direct_weak_count': promoted_motif_rich_direct_weak,
        'demoted_direct_strong_count': demoted_direct_strong,
    }


def build_compare_df(pred_dict, gpt_triple_dict, coarse_field, rerank_field, k_compare_list):
    rows = []
    for sample_id, sample_dict in pred_dict.items():
        coarse_metrics = compute_sample_metrics(sample_id, sample_dict, gpt_triple_dict, coarse_field, k_compare_list)
        rerank_metrics = compute_sample_metrics(sample_id, sample_dict, gpt_triple_dict, rerank_field, k_compare_list)
        if coarse_metrics is None or rerank_metrics is None:
            continue

        row = {
            'sample_id': sample_id,
            'question': sample_dict.get('question', ''),
            'coarse_first_hit_rank': coarse_metrics.get('first_hit_rank', np.nan),
            'rerank_first_hit_rank': rerank_metrics.get('first_hit_rank', np.nan),
            'coarse_mrr': coarse_metrics.get('reciprocal_rank', np.nan),
            'rerank_mrr': rerank_metrics.get('reciprocal_rank', np.nan),
        }

        for k in k_compare_list:
            row[f'coarse_gpt_recall@{k}'] = coarse_metrics.get(f'gpt_recall@{k}', np.nan)
            row[f'rerank_gpt_recall@{k}'] = rerank_metrics.get(f'gpt_recall@{k}', np.nan)
            row[f'delta_gpt_recall@{k}'] = (
                rerank_metrics.get(f'gpt_recall@{k}', np.nan) - coarse_metrics.get(f'gpt_recall@{k}', np.nan)
            )
            row[f'coarse_gpt_noise_top{k}'] = coarse_metrics.get(f'gpt_noise_top{k}', np.nan)
            row[f'rerank_gpt_noise_top{k}'] = rerank_metrics.get(f'gpt_noise_top{k}', np.nan)
            row[f'delta_gpt_noise_top{k}'] = (
                rerank_metrics.get(f'gpt_noise_top{k}', np.nan) - coarse_metrics.get(f'gpt_noise_top{k}', np.nan)
            )

        coarse_first = coarse_metrics.get('first_hit_rank', np.nan)
        rerank_first = rerank_metrics.get('first_hit_rank', np.nan)
        row['delta_first_hit_rank'] = rerank_first - coarse_first if not np.isnan(coarse_first) and not np.isnan(rerank_first) else np.nan
        row['delta_rr'] = rerank_metrics.get('reciprocal_rank', np.nan) - coarse_metrics.get('reciprocal_rank', np.nan)
        row['gpt_recall@10_improved'] = int(row.get('delta_gpt_recall@10', 0.0) > 0)
        row['first_hit_rank_worsened'] = int(row.get('delta_first_hit_rank', 0.0) > 0)

        coarse_top10 = set(get_ranked_triples(sample_dict, coarse_field)[:10])
        rerank_top10 = set(get_ranked_triples(sample_dict, rerank_field)[:10])
        promo_stats = classify_promotions(
            sample_dict,
            coarse_top10,
            rerank_top10,
            sample_dict.get('rerank_details', {}),
        )
        row.update(promo_stats)
        rows.append(row)

    return pd.DataFrame(rows)


def main(args):
    pred_dict = torch.load(args.path)
    gpt_triple_dict = torch.load(f'data_files/{args.dataset}/gpt_triples.pth')
    k_list = [int(k) for k in args.k_list.split(',') if k.strip()]
    if args.triples_key is not None:
        field_list = [args.triples_key]
    else:
        field_list = [field.strip() for field in args.fields.split(',') if field.strip()]

    output_dir = args.output_dir
    summary_rows = []
    per_field_dfs = {}

    for field_name in field_list:
        if not any(field_name in sample for sample in pred_dict.values()):
            continue

        per_sample_rows = []
        for sample_id, sample_dict in pred_dict.items():
            sample_metrics = compute_sample_metrics(sample_id, sample_dict, gpt_triple_dict, field_name, k_list)
            if sample_metrics is not None:
                per_sample_rows.append(sample_metrics)

        if len(per_sample_rows) == 0:
            continue

        per_sample_df = pd.DataFrame(per_sample_rows)
        per_field_dfs[field_name] = per_sample_df
        summary = summarize_per_sample_df(per_sample_df, k_list, field_name)
        summary_rows.append(summary)

        problem_summary = build_problem_type_summary(per_sample_df)
        print_field_summary(summary, problem_summary, k_list)
        print()

        if args.save_csv:
            saved_path = save_dataframe(
                per_sample_df,
                output_dir,
                f'{args.dataset}_{field_name}_analysis.csv',
            )
            if saved_path is not None:
                print(f'Per-sample analysis saved to: {saved_path}')
                print()

    if len(summary_rows) == 0:
        raise ValueError(f'No valid fields found in {args.path}: {field_list}')

    if args.save_csv:
        summary_df = pd.DataFrame(summary_rows)
        save_dataframe(summary_df, output_dir, f'{args.dataset}_retrieval_summary.csv')

    compare_fields = None
    if args.compare_fields:
        compare_fields = [field.strip() for field in args.compare_fields.split(',') if field.strip()]
    elif len(field_list) >= 2:
        compare_fields = field_list[:2]

    if compare_fields is not None and len(compare_fields) == 2:
        coarse_field, rerank_field = compare_fields
        compare_df = build_compare_df(pred_dict, gpt_triple_dict, coarse_field, rerank_field, [3, 5, 10, 20])
        if len(compare_df) > 0:
            print('=== Coarse vs Rerank Comparison ===')
            print(f"gpt_recall@10 变好的样本数: {int(compare_df['gpt_recall@10_improved'].sum())}")
            print(f"first_hit_rank 变差的样本数: {int(compare_df['first_hit_rank_worsened'].sum())}")
            print(f"平均 delta first_hit_rank: {_safe_mean(compare_df['delta_first_hit_rank'].dropna().tolist()):.3f}")
            print(f"平均 delta RR: {_safe_mean(compare_df['delta_rr'].dropna().tolist()):.4f}")
            print(f"平均 promoted_motif_rich_direct_weak_count: {_safe_mean(compare_df['promoted_motif_rich_direct_weak_count'].tolist()):.3f}")
            print(f"平均 demoted_direct_strong_count: {_safe_mean(compare_df['demoted_direct_strong_count'].tolist()):.3f}")
            print()

            if args.save_csv:
                compare_path = save_dataframe(
                    compare_df,
                    output_dir,
                    f'{args.dataset}_{coarse_field}_vs_{rerank_field}.csv',
                )
                if compare_path is not None:
                    print(f'Comparison analysis saved to: {compare_path}')


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument('-d', '--dataset', type=str, required=True,
                        choices=['webqsp', 'cwq'], help='Dataset name')
    parser.add_argument('-p', '--path', type=str, required=True,
                        help='Path to retrieval result')
    parser.add_argument('--k_list', type=str, default='3,5,10,20,50,100',
                        help='Comma-separated list of K values for retrieval evaluation')
    parser.add_argument('--fields', type=str, default='scored_triples',
                        help='Comma-separated retrieval result fields to evaluate')
    parser.add_argument('--triples_key', type=str,
                        help='Alias for evaluating a single retrieval result field')
    parser.add_argument('--compare_fields', type=str,
                        help='Comma-separated pair of fields for coarse vs rerank comparison')
    parser.add_argument('--save_csv', action='store_true',
                        help='Whether to save summary and per-sample CSV files')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Directory for optional CSV outputs')
    args = parser.parse_args()

    main(args)
