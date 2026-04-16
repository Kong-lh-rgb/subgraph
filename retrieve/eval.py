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


def summarize_field(pred_dict, gpt_triple_dict, field_name, k_list):
    metric_dict = dict()
    for k in k_list:
        metric_dict[f'ans_recall@{k}'] = []
        metric_dict[f'sp_recall@{k}'] = []
        metric_dict[f'gpt_recall@{k}'] = []
        metric_dict[f'noise_top{k}'] = []
        metric_dict[f'noise_ratio@{k}'] = []

    first_hit_ranks = []
    reciprocal_ranks = []
    num_samples = 0
    num_samples_with_gpt = 0

    for sample_id, sample_dict in pred_dict.items():
        ranked_triples = get_ranked_triples(sample_dict, field_name)
        if len(ranked_triples) == 0:
            continue

        num_samples += 1

        a_entity_in_graph = set(sample_dict['a_entity_in_graph'])
        if len(a_entity_in_graph) > 0:
            for k in k_list:
                triples_k = ranked_triples[:k]
                entities_k = {triple[0] for triple in triples_k} | {
                    triple[2] for triple in triples_k}
                metric_dict[f'ans_recall@{k}'].append(
                    len(a_entity_in_graph & entities_k) / len(a_entity_in_graph))

        shortest_path_triples = set(sample_dict['target_relevant_triples'])
        if len(shortest_path_triples) > 0:
            for k in k_list:
                triples_k = set(ranked_triples[:k])
                metric_dict[f'sp_recall@{k}'].append(
                    len(shortest_path_triples & triples_k) / len(shortest_path_triples))

        gpt_triples = set(gpt_triple_dict.get(sample_id, []))
        if len(gpt_triples) > 0:
            num_samples_with_gpt += 1
            first_hit_rank = get_first_hit_rank(ranked_triples, gpt_triples)
            if first_hit_rank is not None:
                first_hit_ranks.append(first_hit_rank)
                reciprocal_ranks.append(1.0 / first_hit_rank)
            else:
                reciprocal_ranks.append(0.0)

            for k in k_list:
                triples_k = ranked_triples[:k]
                triples_k_set = set(triples_k)
                metric_dict[f'gpt_recall@{k}'].append(
                    len(gpt_triples & triples_k_set) / len(gpt_triples))

                noise_count = sum(1 for triple in triples_k if triple not in gpt_triples)
                metric_dict[f'noise_top{k}'].append(noise_count)
                metric_dict[f'noise_ratio@{k}'].append(
                    noise_count / max(len(triples_k), 1))

    summary_dict = {
        'field': field_name,
        'num_samples': num_samples,
        'num_samples_with_gpt': num_samples_with_gpt,
        'first_hit_rank': np.mean(first_hit_ranks) if len(first_hit_ranks) > 0 else np.nan,
        'mrr': np.mean(reciprocal_ranks) if len(reciprocal_ranks) > 0 else np.nan,
    }

    for metric_name, values in metric_dict.items():
        summary_dict[metric_name] = np.mean(values) if len(values) > 0 else np.nan

    return summary_dict


def main(args):
    pred_dict = torch.load(args.path)
    gpt_triple_dict = torch.load(f'data_files/{args.dataset}/gpt_triples.pth')
    k_list = [int(k) for k in args.k_list.split(',')]
    field_list = [field.strip() for field in args.fields.split(',') if field.strip()]

    summary_rows = []
    table_rows = []
    summary_metric_order = [
        'field',
        'num_samples',
        'num_samples_with_gpt',
        'first_hit_rank',
        'mrr',
    ]

    for field_name in field_list:
        if not any(field_name in sample for sample in pred_dict.values()):
            continue

        summary_dict = summarize_field(pred_dict, gpt_triple_dict, field_name, k_list)
        summary_rows.append(summary_dict)

        for k in k_list:
            table_rows.append({
                'field': field_name,
                'K': k,
                'ans_recall': round(summary_dict[f'ans_recall@{k}'], 3),
                'sp_recall': round(summary_dict[f'sp_recall@{k}'], 3),
                'gpt_recall': round(summary_dict[f'gpt_recall@{k}'], 3),
                f'noise_top{k}': round(summary_dict[f'noise_top{k}'], 3),
                f'noise_ratio@{k}': round(summary_dict[f'noise_ratio@{k}'], 3),
            })

    if len(summary_rows) == 0:
        raise ValueError(f'No valid fields found in {args.path}: {field_list}')

    table_df = pd.DataFrame(table_rows)
    print(table_df.to_string(index=False))

    summary_df = pd.DataFrame(summary_rows)
    summary_metric_order.extend([
        f'ans_recall@{k}' for k in k_list
    ])
    summary_metric_order.extend([
        f'sp_recall@{k}' for k in k_list
    ])
    summary_metric_order.extend([
        f'gpt_recall@{k}' for k in k_list
    ])
    summary_metric_order.extend([
        f'noise_top{k}' for k in k_list
    ])
    summary_metric_order.extend([
        f'noise_ratio@{k}' for k in k_list
    ])
    available_columns = [
        col for col in summary_metric_order if col in summary_df.columns]
    print()
    print(summary_df[available_columns].round(3).to_string(index=False))


if __name__ == '__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('-d', '--dataset', type=str, required=True,
                        choices=['webqsp', 'cwq'], help='Dataset name')
    parser.add_argument('-p', '--path', type=str, required=True,
                        help='Path to retrieval result')
    parser.add_argument('--k_list', type=str, default='10,20,50,100',
                        help='Comma-separated list of K values for retrieval evaluation')
    parser.add_argument('--fields', type=str, default='scored_triples',
                        help='Comma-separated retrieval result fields to evaluate')
    args = parser.parse_args()

    main(args)
