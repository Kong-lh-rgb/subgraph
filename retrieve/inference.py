import os
import torch

from tqdm import tqdm

from src.dataset.retriever import RetrieverDataset, collate_retriever
from src.model.retriever import Retriever
from src.rerank.graph_consistency import (
    GraphConsistencyReranker,
    get_default_rerank_path,
)
from src.setup import set_seed, prepare_sample


DEFAULT_RERANK_CONFIG = {
    'enable': False,
    'mode': 'dual_signal_mlp',
    'top_n': 50,
    'enable_struct_branch': True,
    'enable_direct_branch': True,
    'lambda_struct': 0.14,
    'lambda_direct': 0.22,
    'delta_clip': 0.18,
    'protect_top_k': 3,
    'protect_down_clip': 0.03,
    'protect_up_clip': 0.08,
    'hidden_dim': 64,
    'num_epochs': 8,
    'lr': 1e-3,
    'weight_decay': 1e-4,
    'positive_weight': 6.0,
    'rank_loss_weight': 1.0,
    'hard_negative_top_k': 20,
    'hard_negative_weight': 2.0,
    'deep_positive_weight': 1.5,
    'rank_margin': 0.1,
    'direct_rank_margin': 0.05,
    'auto_tune': True,
    'lambda_struct_candidates': [0.08, 0.12, 0.14, 0.18],
    'lambda_direct_candidates': [0.12, 0.18, 0.22, 0.28],
    'protect_top_k_candidates': [2, 3, 5],
    'motif_loss_weight': 0.10,
    'triple_loss_weight': 0.35,
    'w_motif': 0.10,
    'w_triple': 0.35,
    'w_rank': 1.0,
    'w_direct': 0.55,
    'top10_weight': 0.35,
    'top5_weight': 0.45,
    'top3_weight': 0.60,
    'positive_pair_depth_weight': 1.0,
    'negative_pair_topheavy_weight': 1.0,
    'pair_partial_target': 0.15,
    'shared_partial_target': 0.08,
    'bridge_partial_target': 0.10,
    'bridge_fanout': 4,
    'support_top_k': 3,
    'support_count_scale': 6.0,
    'support_max_weight': 0.45,
    'support_topk_weight': 0.30,
    'support_mean_weight': 0.15,
    'support_count_weight': 0.10,
    'chain_type_weight': 1.0,
    'bridge_type_weight': 1.1,
    'shared_type_weight': 0.9,
    'max_train_pairs': 200000,
    'fit_split': 'val',
}


def get_rerank_config(config, args):
    rerank_config = dict(DEFAULT_RERANK_CONFIG)
    rerank_config.update(config.get('rerank', {}))

    if args.enable_rerank:
        rerank_config['enable'] = True
        if args.rerank_mode is None:
            rerank_config['mode'] = rerank_config.get('mode', 'dual_signal_mlp')

    if getattr(args, 'rerank_beta', None) is not None and getattr(args, 'rerank_lambda_struct', None) is None:
        rerank_config['lambda_struct'] = args.rerank_beta
    if getattr(args, 'rerank_protected_top_k_legacy', None) is not None and getattr(args, 'rerank_protect_top_k', None) is None:
        rerank_config['protect_top_k'] = args.rerank_protected_top_k_legacy

    override_map = {
        'rerank_mode': 'mode',
        'rerank_top_n': 'top_n',
        'rerank_enable_struct_branch': 'enable_struct_branch',
        'rerank_enable_direct_branch': 'enable_direct_branch',
        'rerank_lambda_struct': 'lambda_struct',
        'rerank_lambda_direct': 'lambda_direct',
        'rerank_delta_clip': 'delta_clip',
        'rerank_protect_top_k': 'protect_top_k',
        'rerank_protect_down_clip': 'protect_down_clip',
        'rerank_protect_up_clip': 'protect_up_clip',
        'rerank_hidden_dim': 'hidden_dim',
        'rerank_num_epochs': 'num_epochs',
        'rerank_lr': 'lr',
        'rerank_weight_decay': 'weight_decay',
        'rerank_positive_weight': 'positive_weight',
        'rerank_rank_loss_weight': 'rank_loss_weight',
        'rerank_direct_rank_margin': 'direct_rank_margin',
        'rerank_hard_negative_top_k': 'hard_negative_top_k',
        'rerank_hard_negative_weight': 'hard_negative_weight',
        'rerank_deep_positive_weight': 'deep_positive_weight',
        'rerank_rank_margin': 'rank_margin',
        'rerank_auto_tune': 'auto_tune',
        'rerank_max_train_pairs': 'max_train_pairs',
        'rerank_fit_split': 'fit_split',
        'rerank_w_motif': 'w_motif',
        'rerank_w_triple': 'w_triple',
        'rerank_w_rank': 'w_rank',
        'rerank_w_direct': 'w_direct',
        'rerank_top10_weight': 'top10_weight',
        'rerank_top5_weight': 'top5_weight',
        'rerank_top3_weight': 'top3_weight',
        'rerank_positive_pair_depth_weight': 'positive_pair_depth_weight',
        'rerank_negative_pair_topheavy_weight': 'negative_pair_topheavy_weight',
    }
    for arg_name, config_name in override_map.items():
        arg_val = getattr(args, arg_name)
        if arg_val is not None:
            rerank_config[config_name] = arg_val

    mode = rerank_config.get('mode', 'dual_signal_mlp')
    if mode == 'motif_mlp':
        rerank_config['enable_struct_branch'] = True
        rerank_config['enable_direct_branch'] = False
    elif mode == 'directness_mlp':
        rerank_config['enable_struct_branch'] = False
        rerank_config['enable_direct_branch'] = True
    elif mode == 'dual_signal_mlp':
        rerank_config['enable_struct_branch'] = True
        rerank_config['enable_direct_branch'] = True

    if 'protected_top_k' in rerank_config and 'protect_top_k' not in rerank_config:
        rerank_config['protect_top_k'] = rerank_config['protected_top_k']

    return rerank_config


def build_scored_triples(
    raw_sample,
    triple_ids,
    h_id_tensor,
    r_id_tensor,
    t_id_tensor,
    base_scores,
    score_override=None
):
    entity_list = raw_sample['text_entity_list'] + raw_sample['non_text_entity_list']
    relation_list = raw_sample['relation_list']

    scored_triples = []
    for triple_id in triple_ids:
        triple_id = triple_id.item() if torch.is_tensor(triple_id) else int(triple_id)
        score = base_scores[triple_id].item()
        if score_override is not None and triple_id in score_override:
            score = score_override[triple_id]

        scored_triples.append((
            entity_list[h_id_tensor[triple_id].item()],
            relation_list[r_id_tensor[triple_id].item()],
            entity_list[t_id_tensor[triple_id].item()],
            score
        ))

    return scored_triples


def build_target_relevant_triples(raw_sample, h_id_tensor, r_id_tensor, t_id_tensor):
    entity_list = raw_sample['text_entity_list'] + raw_sample['non_text_entity_list']
    relation_list = raw_sample['relation_list']

    target_relevant_triples = []
    target_relevant_triple_ids = raw_sample['target_triple_probs'].nonzero().reshape(-1).tolist()
    for triple_id in target_relevant_triple_ids:
        target_relevant_triples.append((
            entity_list[h_id_tensor[triple_id].item()],
            relation_list[r_id_tensor[triple_id].item()],
            entity_list[t_id_tensor[triple_id].item()],
        ))

    return target_relevant_triples


def maybe_fit_reranker(model, config, checkpoint_path, rerank_config, args, device):
    if not rerank_config['enable']:
        return None, None

    reranker = GraphConsistencyReranker(rerank_config)
    rerank_path = args.rerank_path or get_default_rerank_path(checkpoint_path)

    if os.path.exists(rerank_path) and not args.rerank_force_refit:
        try:
            reranker.load(rerank_path)
            return reranker, rerank_path
        except Exception:
            pass

    fit_set = RetrieverDataset(config=config, split=rerank_config['fit_split'])
    fit_success = reranker.fit(model, fit_set, device)
    if fit_success:
        reranker.save(rerank_path)
        return reranker, rerank_path

    return None, rerank_path


def main(args):
    device = torch.device('cuda:0')

    cpt = torch.load(args.path, map_location='cpu')
    config = cpt['config']
    set_seed(config['env']['seed'])
    torch.set_num_threads(config['env']['num_threads'])

    infer_set = RetrieverDataset(config=config, split='test', skip_no_path=False)

    emb_size = infer_set[0]['q_emb'].shape[-1]
    model = Retriever(emb_size, **config['retriever']).to(device)
    model.load_state_dict(cpt['model_state_dict'])
    model = model.to(device)
    model.eval()

    rerank_config = get_rerank_config(config, args)
    reranker, rerank_path = maybe_fit_reranker(
        model, config, args.path, rerank_config, args, device)

    pred_dict = dict()
    for i in tqdm(range(len(infer_set))):
        raw_sample = infer_set[i]

        top_k_triples = []
        reranked_top_k_triples = []
        rerank_details = {}

        if reranker is not None:
            graph_dict = reranker.collect_graph_features(model, raw_sample, device)
            pred_triple_scores = graph_dict['pred_triple_scores']
            h_id_tensor = graph_dict['h_id_tensor']
            r_id_tensor = graph_dict['r_id_tensor']
            t_id_tensor = graph_dict['t_id_tensor']

            coarse_top_k_ids = torch.argsort(
                pred_triple_scores, descending=True)[:args.max_K]
            top_k_triples = build_scored_triples(
                raw_sample,
                coarse_top_k_ids,
                h_id_tensor,
                r_id_tensor,
                t_id_tensor,
                pred_triple_scores,
            )

            reranked_ids, rerank_details, final_candidate_scores = reranker.rerank_from_graph(
                graph_dict, args.max_K)
            rerank_score_override = {
                triple_id.item(): final_candidate_scores[idx].item()
                for idx, triple_id in enumerate(graph_dict['candidate_ids'])
            }
            reranked_top_k_triples = build_scored_triples(
                raw_sample,
                reranked_ids,
                h_id_tensor,
                r_id_tensor,
                t_id_tensor,
                pred_triple_scores,
                score_override=rerank_score_override,
            )
        else:
            sample = collate_retriever([raw_sample])
            h_id_tensor, r_id_tensor, t_id_tensor, q_emb, entity_embs, \
                num_non_text_entities, relation_embs, topic_entity_one_hot, \
                target_triple_probs, a_entity_id_list = prepare_sample(device, sample)

            h_id_tensor = h_id_tensor.cpu()
            r_id_tensor = r_id_tensor.cpu()
            t_id_tensor = t_id_tensor.cpu()

            if len(h_id_tensor) != 0:
                with torch.no_grad():
                    pred_triple_logits = model(
                        h_id_tensor.to(device),
                        r_id_tensor.to(device),
                        t_id_tensor.to(device),
                        q_emb,
                        entity_embs,
                        num_non_text_entities,
                        relation_embs,
                        topic_entity_one_hot,
                    )
                pred_triple_scores = torch.sigmoid(pred_triple_logits).reshape(-1).cpu()
                coarse_top_k_ids = torch.argsort(
                    pred_triple_scores, descending=True)[:args.max_K]
                top_k_triples = build_scored_triples(
                    raw_sample,
                    coarse_top_k_ids,
                    h_id_tensor,
                    r_id_tensor,
                    t_id_tensor,
                    pred_triple_scores,
                )

            reranked_top_k_triples = list(top_k_triples)

        target_relevant_triples = build_target_relevant_triples(
            raw_sample, h_id_tensor, r_id_tensor, t_id_tensor)

        sample_dict = {
            'question': raw_sample['question'],
            'scored_triples': top_k_triples,
            'coarse_scored_triples': top_k_triples,
            'reranked_scored_triples': reranked_top_k_triples,
            'q_entity': raw_sample['q_entity'],
            'q_entity_in_graph': [
                (raw_sample['text_entity_list'] + raw_sample['non_text_entity_list'])[e_id]
                for e_id in raw_sample['q_entity_id_list']
            ],
            'a_entity': raw_sample['a_entity'],
            'a_entity_in_graph': [
                (raw_sample['text_entity_list'] + raw_sample['non_text_entity_list'])[e_id]
                for e_id in raw_sample['a_entity_id_list']
            ],
            'max_path_length': raw_sample['max_path_length'],
            'target_relevant_triples': target_relevant_triples,
            'rerank_applied': reranker is not None,
            'rerank_details': rerank_details,
            'rerank_metadata': {
                'config': rerank_config,
                'reranker_path': rerank_path,
            }
        }

        pred_dict[raw_sample['id']] = sample_dict

    root_path = os.path.dirname(args.path)
    torch.save(pred_dict, os.path.join(root_path, args.output_name))


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument('-p', '--path', type=str, required=True,
                        help='Path to a saved model checkpoint, e.g., webqsp_Nov08-01:14:47/cpt.pth')
    parser.add_argument('--max_K', type=int, default=500,
                        help='K in top-K triple retrieval')
    parser.add_argument('--output_name', type=str, default='retrieval_result.pth',
                        help='Output retrieval result file name')
    parser.add_argument('--enable_rerank', action='store_true',
                        help='Enable graph consistency reranking')
    parser.add_argument('--rerank_mode', type=str,
                        help='Reranker mode: motif_mlp, directness_mlp, dual_signal_mlp')
    parser.add_argument('--rerank_top_n', type=int,
                        help='Number of top coarse triples used for reranking')
    parser.add_argument('--rerank_alpha', type=float,
                        help='Deprecated compatibility flag; ignored by residual reranker')
    parser.add_argument('--rerank_beta', type=float,
                        help='Deprecated compatibility flag; mapped to lambda_struct if lambda_struct is unset')
    parser.add_argument('--rerank_blend_mode', type=str,
                        help='Deprecated compatibility flag; ignored by residual reranker')
    parser.add_argument('--rerank_enable_struct_branch', type=lambda x: x.lower() == 'true',
                        help='Whether to enable motif / graph structural branch')
    parser.add_argument('--rerank_enable_direct_branch', type=lambda x: x.lower() == 'true',
                        help='Whether to enable query-triple directness branch')
    parser.add_argument('--rerank_lambda_struct', type=float,
                        help='Residual correction weight for structural support branch')
    parser.add_argument('--rerank_lambda_direct', type=float,
                        help='Residual correction weight for directness branch')
    parser.add_argument('--rerank_delta_clip', type=float,
                        help='Clip magnitude for each residual correction term')
    parser.add_argument('--rerank_protect_top_k', type=int,
                        help='Top coarse triples receiving only small residual corrections')
    parser.add_argument('--rerank_protected_top_k', dest='rerank_protected_top_k_legacy', type=int,
                        help='Deprecated compatibility alias for --rerank_protect_top_k')
    parser.add_argument('--rerank_protect_down_clip', type=float,
                        help='Maximum downward correction allowed for protected triples')
    parser.add_argument('--rerank_protect_up_clip', type=float,
                        help='Maximum upward correction allowed for protected triples')
    parser.add_argument('--rerank_hidden_dim', type=int,
                        help='Hidden size for motif/directness rerank MLPs')
    parser.add_argument('--rerank_num_epochs', type=int,
                        help='Number of epochs used to fit the reranker')
    parser.add_argument('--rerank_lr', type=float,
                        help='Learning rate for the reranker')
    parser.add_argument('--rerank_weight_decay', type=float,
                        help='Weight decay for the reranker')
    parser.add_argument('--rerank_positive_weight', type=float,
                        help='Positive class weight for reranker BCE loss')
    parser.add_argument('--rerank_rank_loss_weight', type=float,
                        help='Weight of graph-wise ranking loss for reranker fitting')
    parser.add_argument('--rerank_w_motif', type=float,
                        help='Weight of motif BCE loss')
    parser.add_argument('--rerank_w_triple', type=float,
                        help='Weight of final triple BCE loss')
    parser.add_argument('--rerank_w_rank', type=float,
                        help='Weight of top-heavy pairwise ranking loss')
    parser.add_argument('--rerank_w_direct', type=float,
                        help='Weight of directness BCE/rank losses')
    parser.add_argument('--rerank_hard_negative_top_k', type=int,
                        help='Top-K coarse negatives used in hard-negative ranking loss')
    parser.add_argument('--rerank_hard_negative_weight', type=float,
                        help='Weight multiplier for top-ranked negative nodes in BCE loss')
    parser.add_argument('--rerank_deep_positive_weight', type=float,
                        help='Weight multiplier for deeper positive nodes in BCE loss')
    parser.add_argument('--rerank_rank_margin', type=float,
                        help='Margin term for hard-negative ranking loss')
    parser.add_argument('--rerank_direct_rank_margin', type=float,
                        help='Margin term for directness-focused pairwise ranking loss')
    parser.add_argument('--rerank_top10_weight', type=float,
                        help='Extra top-heavy weight for top-10 coarse items')
    parser.add_argument('--rerank_top5_weight', type=float,
                        help='Extra top-heavy weight for top-5 coarse items')
    parser.add_argument('--rerank_top3_weight', type=float,
                        help='Extra top-heavy weight for top-3 coarse items')
    parser.add_argument('--rerank_positive_pair_depth_weight', type=float,
                        help='Extra weight for deeper positive pairs in rank loss')
    parser.add_argument('--rerank_negative_pair_topheavy_weight', type=float,
                        help='Extra weight for front negative pairs in rank loss')
    parser.add_argument('--rerank_auto_tune', dest='rerank_auto_tune', action='store_true',
                        help='Enable automatic beta/protected_top_k tuning on fit split')
    parser.add_argument('--rerank_no_auto_tune', dest='rerank_auto_tune', action='store_false',
                        help='Disable automatic beta/protected_top_k tuning')
    parser.add_argument('--rerank_max_train_pairs', type=int,
                        help='Legacy cap field kept for config compatibility')
    parser.add_argument('--rerank_fit_split', type=str,
                        help='Dataset split used to fit the reranker')
    parser.add_argument('--rerank_path', type=str,
                        help='Optional path to a fitted reranker checkpoint')
    parser.add_argument('--rerank_force_refit', action='store_true',
                        help='Refit reranker even if a saved reranker exists')
    parser.set_defaults(rerank_auto_tune=None)
    args = parser.parse_args()

    main(args)
