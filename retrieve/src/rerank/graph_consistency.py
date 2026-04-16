import os
import re
from itertools import combinations

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.optim import Adam
from tqdm import tqdm

from src.dataset.retriever import collate_retriever
from src.setup import prepare_sample


CHAIN_MOTIF = 0
BRIDGE_MOTIF = 1
SHARED_MOTIF = 2


def _safe_normalize(x):
    if x.numel() == 0:
        return x
    return F.normalize(x, p=2, dim=-1, eps=1e-8)


def _scale_similarity(sim):
    return ((sim + 1.0) * 0.5).clamp(0.0, 1.0)


def _simple_tokenize(text):
    if not text:
        return set()
    return set(re.findall(r'[a-z0-9]+', text.lower()))


def _lexical_overlap_ratio(query_tokens, text):
    if len(query_tokens) == 0:
        return 0.0
    text_tokens = _simple_tokenize(text)
    if len(text_tokens) == 0:
        return 0.0
    return len(query_tokens & text_tokens) / len(text_tokens)


class MotifRerankMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, motif_features):
        return self.net(motif_features).reshape(-1)


class GraphConsistencyReranker:
    def __init__(self, rerank_config):
        self.config = dict(rerank_config)
        self.scorer = None
        self.input_dim = None

    def _pair_compat_mean(self, values):
        if len(values) <= 1:
            return values.new_tensor(1.0)
        compat_list = []
        for i, j in combinations(range(len(values)), 2):
            compat_list.append((1.0 - torch.abs(values[i] - values[j])).clamp(0.0, 1.0))
        return torch.stack(compat_list).mean()

    def _compute_motif_target(self, member_labels, motif_type):
        pos_count = int(member_labels.sum().item())
        size = len(member_labels)

        if motif_type == CHAIN_MOTIF:
            if pos_count == size:
                return 1.0
            if pos_count > 0:
                return float(self.config.get('pair_partial_target', 0.15))
            return 0.0

        if motif_type == SHARED_MOTIF:
            if pos_count == size:
                return 0.85
            if pos_count > 0:
                return float(self.config.get('shared_partial_target', 0.08))
            return 0.0

        center_is_positive = float(member_labels[1].item()) if size >= 3 else 0.0
        if pos_count >= 2 and center_is_positive > 0.5:
            return 1.0
        if pos_count >= 2:
            return 0.8
        if pos_count > 0:
            return float(self.config.get('bridge_partial_target', 0.10))
        return 0.0

    def _build_motif_feature(
        self,
        motif_type,
        member_ids,
        subtype_flags,
        node_aux
    ):
        member_tensor = torch.tensor(member_ids, dtype=torch.long)

        coarse = node_aux['coarse_scores'][member_tensor]
        q_rel = node_aux['q_rel_sim'][member_tensor]
        q_triple = node_aux['q_triple_sim'][member_tensor]
        lexical = node_aux['triple_lexical_overlap'][member_tensor]
        topic = node_aux['any_topic_hit'][member_tensor]
        dde = node_aux['dde_signal'][member_tensor]
        chain_in = node_aux['chain_in_degree'][member_tensor]
        chain_out = node_aux['chain_out_degree'][member_tensor]
        shared_deg = node_aux['shared_degree'][member_tensor]
        bridge_candidate = node_aux['bridge_candidate_flag'][member_tensor]
        rank_feature = node_aux['rank_feature'][member_tensor]

        center_id = member_ids[1] if motif_type == BRIDGE_MOTIF and len(member_ids) == 3 else None
        if center_id is None:
            center_coarse = coarse.new_tensor(0.0)
            center_q_rel = coarse.new_tensor(0.0)
            center_topic = coarse.new_tensor(0.0)
            center_dde = coarse.new_tensor(0.0)
        else:
            center_coarse = node_aux['coarse_scores'][center_id]
            center_q_rel = node_aux['q_rel_sim'][center_id]
            center_topic = node_aux['any_topic_hit'][center_id]
            center_dde = node_aux['dde_signal'][center_id]

        coarse_compat = self._pair_compat_mean(coarse)
        rel_compat = self._pair_compat_mean(q_rel)
        dde_compat = self._pair_compat_mean(dde)
        lexical_compat = self._pair_compat_mean(lexical)

        endpoint_ids = [member_ids[0], member_ids[-1]]
        endpoint_tensor = torch.tensor(endpoint_ids, dtype=torch.long)
        endpoint_topic = node_aux['any_topic_hit'][endpoint_tensor].max()
        endpoint_q_rel = node_aux['q_rel_sim'][endpoint_tensor].max()

        feature_tensor = torch.tensor([
            1.0 if motif_type == CHAIN_MOTIF else 0.0,
            1.0 if motif_type == BRIDGE_MOTIF else 0.0,
            1.0 if motif_type == SHARED_MOTIF else 0.0,
            1.0 if len(member_ids) == 2 else 0.0,
            1.0 if len(member_ids) == 3 else 0.0,
            coarse.mean().item(),
            coarse.max().item(),
            coarse.min().item(),
            q_rel.mean().item(),
            q_rel.max().item(),
            q_rel.min().item(),
            q_triple.mean().item(),
            q_triple.max().item(),
            lexical.mean().item(),
            lexical.max().item(),
            topic.mean().item(),
            topic.max().item(),
            dde.mean().item(),
            dde.max().item(),
            dde.min().item(),
            coarse_compat.item(),
            rel_compat.item(),
            dde_compat.item(),
            lexical_compat.item(),
            chain_in.mean().item(),
            chain_out.mean().item(),
            shared_deg.mean().item(),
            bridge_candidate.mean().item(),
            center_coarse.item(),
            center_q_rel.item(),
            center_topic.item(),
            center_dde.item(),
            float(subtype_flags.get('shared_hh', 0.0)),
            float(subtype_flags.get('shared_ht', 0.0)),
            float(subtype_flags.get('shared_th', 0.0)),
            float(subtype_flags.get('shared_tt', 0.0)),
            endpoint_topic.item(),
            endpoint_q_rel.item(),
            rank_feature.mean().item(),
            rank_feature.min().item(),
        ], dtype=torch.float32)

        return feature_tensor

    def _build_candidate_graph(
        self,
        raw_sample,
        pred_triple_scores,
        h_id_tensor,
        r_id_tensor,
        t_id_tensor,
        q_emb,
        relation_embs,
        aux_dict,
        top_n
    ):
        num_triples = len(pred_triple_scores)
        num_candidates = min(top_n, num_triples)
        if num_candidates == 0:
            empty_long = pred_triple_scores.new_zeros(0, dtype=torch.long).cpu()
            empty_float = pred_triple_scores.new_zeros(0).cpu()
            empty_bool = pred_triple_scores.new_zeros((0, 0), dtype=torch.bool).cpu()
            return {
                'candidate_ids': empty_long,
                'coarse_scores': empty_float,
                'pred_triple_scores': pred_triple_scores.detach().cpu(),
                'labels': empty_float,
                'motif_features': empty_float.new_zeros((0, 0)),
                'motif_targets': empty_float,
                'motif_incidence': empty_bool,
                'motif_type_ids': empty_long,
                'rerank_aux': {},
            }

        top_results = torch.topk(pred_triple_scores, num_candidates)
        candidate_ids = top_results.indices.detach().cpu()
        coarse_scores = top_results.values.detach().cpu()

        entity_list = raw_sample['text_entity_list'] + raw_sample['non_text_entity_list']
        relation_list = raw_sample['relation_list']

        q_vec = _safe_normalize(q_emb.detach().cpu().reshape(-1))
        relation_embs = _safe_normalize(relation_embs.detach().cpu())
        semantic_entity_embs = _safe_normalize(aux_dict['semantic_entity_embs'].detach().cpu())
        structural_entity_embs = aux_dict['structural_entity_embs'].detach().cpu()

        cand_h_ids = h_id_tensor[candidate_ids].detach().cpu()
        cand_r_ids = r_id_tensor[candidate_ids].detach().cpu()
        cand_t_ids = t_id_tensor[candidate_ids].detach().cpu()
        cand_h_texts = [entity_list[h_id.item()] for h_id in cand_h_ids]
        cand_r_texts = [relation_list[r_id.item()] for r_id in cand_r_ids]
        cand_t_texts = [entity_list[t_id.item()] for t_id in cand_t_ids]
        labels = (raw_sample['target_triple_probs'][candidate_ids].detach().cpu() > 0).float()

        q_head_sim = _scale_similarity((semantic_entity_embs[cand_h_ids] * q_vec).sum(dim=1))
        q_rel_sim = _scale_similarity((relation_embs[cand_r_ids] * q_vec).sum(dim=1))
        q_tail_sim = _scale_similarity((semantic_entity_embs[cand_t_ids] * q_vec).sum(dim=1))
        q_triple_sim = torch.stack([q_head_sim, q_rel_sim, q_tail_sim], dim=1).mean(dim=1)

        q_tokens = _simple_tokenize(raw_sample['question'])
        head_lexical_overlap = torch.tensor(
            [_lexical_overlap_ratio(q_tokens, text) for text in cand_h_texts],
            dtype=torch.float32
        )
        rel_lexical_overlap = torch.tensor(
            [_lexical_overlap_ratio(q_tokens, text) for text in cand_r_texts],
            dtype=torch.float32
        )
        tail_lexical_overlap = torch.tensor(
            [_lexical_overlap_ratio(q_tokens, text) for text in cand_t_texts],
            dtype=torch.float32
        )
        triple_lexical_overlap = torch.stack(
            [head_lexical_overlap, rel_lexical_overlap, tail_lexical_overlap], dim=1
        ).max(dim=1).values

        if structural_entity_embs.shape[1] == 0:
            head_struct_signal = coarse_scores.new_zeros(num_candidates)
            tail_struct_signal = coarse_scores.new_zeros(num_candidates)
        else:
            head_struct_signal = structural_entity_embs[cand_h_ids].max(dim=1).values.clamp(min=0.0)
            tail_struct_signal = structural_entity_embs[cand_t_ids].max(dim=1).values.clamp(min=0.0)

        rank_feature = torch.linspace(
            1.0,
            0.0 if num_candidates > 1 else 1.0,
            steps=num_candidates
        )

        topic_entity_ids = set(raw_sample['q_entity_id_list'])
        head_topic_hit = torch.tensor(
            [1.0 if h_id.item() in topic_entity_ids else 0.0 for h_id in cand_h_ids],
            dtype=torch.float32
        )
        tail_topic_hit = torch.tensor(
            [1.0 if t_id.item() in topic_entity_ids else 0.0 for t_id in cand_t_ids],
            dtype=torch.float32
        )
        any_topic_hit = torch.maximum(head_topic_hit, tail_topic_hit)
        dde_signal = torch.maximum(head_struct_signal, tail_struct_signal)

        degree_norm = max(num_candidates - 1, 1)
        incoming_chain = [[] for _ in range(num_candidates)]
        outgoing_chain = [[] for _ in range(num_candidates)]
        chain_motif_specs = []
        shared_motif_specs = []
        shared_degree = coarse_scores.new_zeros(num_candidates)

        for i in range(num_candidates):
            for j in range(num_candidates):
                if i == j:
                    continue
                if cand_t_ids[i].item() == cand_h_ids[j].item():
                    outgoing_chain[i].append(j)
                    incoming_chain[j].append(i)
                    chain_motif_specs.append((i, j))

        for i in range(num_candidates):
            for j in range(i + 1, num_candidates):
                hh = cand_h_ids[i].item() == cand_h_ids[j].item()
                ht = cand_h_ids[i].item() == cand_t_ids[j].item()
                th = cand_t_ids[i].item() == cand_h_ids[j].item()
                tt = cand_t_ids[i].item() == cand_t_ids[j].item()
                if not (hh or ht or th or tt):
                    continue

                is_chain = (cand_t_ids[i].item() == cand_h_ids[j].item()) or (
                    cand_t_ids[j].item() == cand_h_ids[i].item())
                if is_chain:
                    continue

                shared_motif_specs.append((i, j, {
                    'shared_hh': 1.0 if hh else 0.0,
                    'shared_ht': 1.0 if ht else 0.0,
                    'shared_th': 1.0 if th else 0.0,
                    'shared_tt': 1.0 if tt else 0.0,
                }))
                shared_degree[i] += 1.0
                shared_degree[j] += 1.0

        for i in range(num_candidates):
            incoming_chain[i].sort(key=lambda idx: coarse_scores[idx].item(), reverse=True)
            outgoing_chain[i].sort(key=lambda idx: coarse_scores[idx].item(), reverse=True)

        chain_in_degree = torch.tensor(
            [len(incoming_chain[i]) / degree_norm for i in range(num_candidates)],
            dtype=torch.float32
        )
        chain_out_degree = torch.tensor(
            [len(outgoing_chain[i]) / degree_norm for i in range(num_candidates)],
            dtype=torch.float32
        )
        shared_degree /= degree_norm
        bridge_candidate_flag = ((chain_in_degree > 0) & (chain_out_degree > 0)).float()

        node_aux = {
            'coarse_scores': coarse_scores,
            'q_rel_sim': q_rel_sim,
            'q_triple_sim': q_triple_sim,
            'triple_lexical_overlap': triple_lexical_overlap,
            'any_topic_hit': any_topic_hit,
            'dde_signal': dde_signal,
            'chain_in_degree': chain_in_degree,
            'chain_out_degree': chain_out_degree,
            'shared_degree': shared_degree,
            'bridge_candidate_flag': bridge_candidate_flag,
            'rank_feature': rank_feature,
        }

        motif_feature_list = []
        motif_target_list = []
        motif_incidence_rows = []
        motif_type_id_list = []

        for src_id, dst_id in chain_motif_specs:
            member_ids = [src_id, dst_id]
            motif_feature_list.append(
                self._build_motif_feature(CHAIN_MOTIF, member_ids, {}, node_aux)
            )
            motif_target_list.append(
                self._compute_motif_target(labels[member_ids], CHAIN_MOTIF)
            )
            incidence_row = torch.zeros(num_candidates, dtype=torch.bool)
            incidence_row[src_id] = True
            incidence_row[dst_id] = True
            motif_incidence_rows.append(incidence_row)
            motif_type_id_list.append(CHAIN_MOTIF)

        max_bridge_fanout = int(self.config.get('bridge_fanout', 4))
        for center_id in range(num_candidates):
            incoming_ids = incoming_chain[center_id][:max_bridge_fanout]
            outgoing_ids = outgoing_chain[center_id][:max_bridge_fanout]
            for left_id in incoming_ids:
                for right_id in outgoing_ids:
                    if left_id == right_id:
                        continue
                    member_ids = [left_id, center_id, right_id]
                    motif_feature_list.append(
                        self._build_motif_feature(BRIDGE_MOTIF, member_ids, {}, node_aux)
                    )
                    motif_target_list.append(
                        self._compute_motif_target(labels[member_ids], BRIDGE_MOTIF)
                    )
                    incidence_row = torch.zeros(num_candidates, dtype=torch.bool)
                    incidence_row[left_id] = True
                    incidence_row[center_id] = True
                    incidence_row[right_id] = True
                    motif_incidence_rows.append(incidence_row)
                    motif_type_id_list.append(BRIDGE_MOTIF)

        for left_id, right_id, subtype_flags in shared_motif_specs:
            member_ids = [left_id, right_id]
            motif_feature_list.append(
                self._build_motif_feature(SHARED_MOTIF, member_ids, subtype_flags, node_aux)
            )
            motif_target_list.append(
                self._compute_motif_target(labels[member_ids], SHARED_MOTIF)
            )
            incidence_row = torch.zeros(num_candidates, dtype=torch.bool)
            incidence_row[left_id] = True
            incidence_row[right_id] = True
            motif_incidence_rows.append(incidence_row)
            motif_type_id_list.append(SHARED_MOTIF)

        if len(motif_feature_list) == 0:
            motif_features = coarse_scores.new_zeros((0, 0))
            motif_targets = coarse_scores.new_zeros(0)
            motif_incidence = torch.zeros((0, num_candidates), dtype=torch.bool)
            motif_type_ids = torch.zeros(0, dtype=torch.long)
        else:
            motif_features = torch.stack(motif_feature_list, dim=0).float()
            motif_targets = torch.tensor(motif_target_list, dtype=torch.float32)
            motif_incidence = torch.stack(motif_incidence_rows, dim=0)
            motif_type_ids = torch.tensor(motif_type_id_list, dtype=torch.long)

        rerank_aux = {
            'q_rel_sim': q_rel_sim,
            'q_triple_sim': q_triple_sim,
            'triple_lexical_overlap': triple_lexical_overlap,
            'any_topic_hit': any_topic_hit,
            'dde_signal': dde_signal,
            'chain_in_degree': chain_in_degree,
            'chain_out_degree': chain_out_degree,
            'shared_degree': shared_degree,
            'bridge_candidate_flag': bridge_candidate_flag,
            'rank_feature': rank_feature,
            'motif_count': motif_incidence.sum(dim=0).float() if len(motif_incidence) > 0 else coarse_scores.new_zeros(num_candidates),
            'chain_motif_count': motif_incidence[motif_type_ids == CHAIN_MOTIF].sum(dim=0).float()
            if len(motif_incidence) > 0 and (motif_type_ids == CHAIN_MOTIF).any()
            else coarse_scores.new_zeros(num_candidates),
            'bridge_motif_count': motif_incidence[motif_type_ids == BRIDGE_MOTIF].sum(dim=0).float()
            if len(motif_incidence) > 0 and (motif_type_ids == BRIDGE_MOTIF).any()
            else coarse_scores.new_zeros(num_candidates),
            'shared_motif_count': motif_incidence[motif_type_ids == SHARED_MOTIF].sum(dim=0).float()
            if len(motif_incidence) > 0 and (motif_type_ids == SHARED_MOTIF).any()
            else coarse_scores.new_zeros(num_candidates),
        }

        return {
            'candidate_ids': candidate_ids,
            'coarse_scores': coarse_scores,
            'pred_triple_scores': pred_triple_scores.detach().cpu(),
            'labels': labels,
            'motif_features': motif_features,
            'motif_targets': motif_targets,
            'motif_incidence': motif_incidence,
            'motif_type_ids': motif_type_ids,
            'rerank_aux': rerank_aux,
        }

    @torch.no_grad()
    def _collect_graph_features(self, model, raw_sample, device, top_n):
        sample = collate_retriever([raw_sample])
        h_id_tensor, r_id_tensor, t_id_tensor, q_emb, entity_embs, \
            num_non_text_entities, relation_embs, topic_entity_one_hot, \
            target_triple_probs, a_entity_id_list = prepare_sample(device, sample)

        pred_triple_logits, aux_dict = model(
            h_id_tensor,
            r_id_tensor,
            t_id_tensor,
            q_emb,
            entity_embs,
            num_non_text_entities,
            relation_embs,
            topic_entity_one_hot,
            return_aux=True
        )
        pred_triple_scores = torch.sigmoid(pred_triple_logits).reshape(-1)

        graph_dict = self._build_candidate_graph(
            raw_sample,
            pred_triple_scores,
            h_id_tensor,
            r_id_tensor,
            t_id_tensor,
            q_emb.squeeze(0),
            relation_embs,
            aux_dict,
            top_n
        )
        graph_dict.update({
            'h_id_tensor': h_id_tensor.detach().cpu(),
            'r_id_tensor': r_id_tensor.detach().cpu(),
            't_id_tensor': t_id_tensor.detach().cpu(),
        })
        return graph_dict

    @torch.no_grad()
    def collect_graph_features(self, model, raw_sample, device):
        return self._collect_graph_features(
            model, raw_sample, device, self.config['top_n'])

    def _aggregate_motif_scores(
        self,
        coarse_scores,
        motif_probs,
        motif_incidence,
        motif_type_ids
    ):
        num_candidates = len(coarse_scores)
        if len(motif_probs) == 0:
            empty = coarse_scores.new_zeros(num_candidates)
            return coarse_scores.clone(), {
                'support_max': empty,
                'support_mean': empty,
                'support_topk_mean': empty,
                'support_count': empty,
            }

        type_weights = coarse_scores.new_tensor([
            float(self.config.get('chain_type_weight', 1.0)),
            float(self.config.get('bridge_type_weight', 1.1)),
            float(self.config.get('shared_type_weight', 0.9)),
        ])
        effective_probs = motif_probs * type_weights[motif_type_ids]

        motif_incidence_f = motif_incidence.float()
        support_count = motif_incidence_f.sum(dim=0)
        support_sum = torch.matmul(motif_incidence_f.t(), effective_probs)
        support_mean = support_sum / support_count.clamp(min=1.0)

        masked_scores = torch.where(
            motif_incidence,
            effective_probs.unsqueeze(1).expand(-1, num_candidates),
            effective_probs.new_full((len(effective_probs), num_candidates), -1e4)
        )
        support_max = masked_scores.max(dim=0).values
        support_max[support_count == 0] = 0.0

        top_k = min(int(self.config.get('support_top_k', 3)), len(effective_probs))
        topk_values = torch.topk(masked_scores, k=top_k, dim=0).values.clamp(min=0.0)
        support_topk_mean = topk_values.sum(dim=0) / support_count.clamp(min=1.0).clamp(max=float(top_k))

        count_scale = float(self.config.get('support_count_scale', 6.0))
        count_signal = (support_count / max(count_scale, 1.0)).clamp(0.0, 1.0)

        support_score = (
            float(self.config.get('support_max_weight', 0.45)) * support_max
            + float(self.config.get('support_topk_weight', 0.30)) * support_topk_mean
            + float(self.config.get('support_mean_weight', 0.15)) * support_mean
            + float(self.config.get('support_count_weight', 0.10)) * count_signal
        ).clamp(0.0, 1.0)

        support_score = torch.where(support_count > 0, support_score, coarse_scores)
        return support_score, {
            'support_max': support_max,
            'support_mean': support_mean,
            'support_topk_mean': support_topk_mean,
            'support_count': support_count,
        }

    def _blend_scores(self, coarse_scores, triple_support, beta_override=None):
        alpha = float(self.config.get('alpha', 1.0))
        beta = float(self.config.get('beta', 0.12) if beta_override is None else beta_override)
        blend_mode = self.config.get('blend_mode', 'correction')
        if blend_mode == 'correction':
            return (coarse_scores + beta * (triple_support - coarse_scores)).clamp(0.0, 1.0)
        return (alpha * coarse_scores + beta * triple_support).clamp(0.0, 1.0)

    def fit(self, model, fit_set, device):
        if self.config.get('mode', 'motif_mlp') != 'motif_mlp':
            return False

        graph_feature_list = []
        model.eval()
        for raw_sample in tqdm(fit_set, desc='Fitting reranker'):
            graph_dict = self._collect_graph_features(
                model, raw_sample, device, self.config['top_n'])
            if len(graph_dict['labels']) == 0:
                continue
            if graph_dict['labels'].sum().item() == 0:
                continue
            if len(graph_dict['motif_features']) == 0:
                continue
            graph_feature_list.append({
                'motif_features': graph_dict['motif_features'],
                'motif_targets': graph_dict['motif_targets'],
                'motif_incidence': graph_dict['motif_incidence'],
                'motif_type_ids': graph_dict['motif_type_ids'],
                'labels': graph_dict['labels'],
                'coarse_scores': graph_dict['coarse_scores'],
                'rank_feature': graph_dict['rerank_aux']['rank_feature'],
            })

        if len(graph_feature_list) == 0:
            return False

        self.input_dim = graph_feature_list[0]['motif_features'].shape[1]
        self.scorer = MotifRerankMLP(self.input_dim, self.config['hidden_dim'])
        self.scorer.train()

        optimizer = Adam(
            self.scorer.parameters(),
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay']
        )

        positive_weight = float(self.config.get('positive_weight', 6.0))
        hard_negative_weight = float(self.config.get('hard_negative_weight', 2.0))
        deep_positive_weight = float(self.config.get('deep_positive_weight', 1.5))
        rank_loss_weight = float(self.config.get('rank_loss_weight', 0.5))
        rank_margin = float(self.config.get('rank_margin', 0.1))
        motif_loss_weight = float(self.config.get('motif_loss_weight', 1.0))
        triple_loss_weight = float(self.config.get('triple_loss_weight', 1.0))
        hard_negative_top_k = int(self.config.get('hard_negative_top_k', 20))

        for _ in range(self.config['num_epochs']):
            sample_order = torch.randperm(len(graph_feature_list))
            for sample_idx in sample_order.tolist():
                graph_item = graph_feature_list[sample_idx]
                motif_features = graph_item['motif_features']
                motif_targets = graph_item['motif_targets']
                motif_incidence = graph_item['motif_incidence']
                motif_type_ids = graph_item['motif_type_ids']
                labels = graph_item['labels']
                coarse_scores = graph_item['coarse_scores']
                rank_feature = graph_item['rank_feature'].clamp(0.0, 1.0)

                motif_logits = self.scorer(motif_features)
                motif_probs = torch.sigmoid(motif_logits)

                motif_loss_per_item = F.binary_cross_entropy_with_logits(
                    motif_logits, motif_targets, reduction='none')
                motif_weights = (
                    1.0
                    + (positive_weight - 1.0) * motif_targets
                    + hard_negative_weight * (1.0 - motif_targets) * motif_features[:, 5]
                )
                motif_loss = (motif_loss_per_item * motif_weights).mean()

                triple_support, _ = self._aggregate_motif_scores(
                    coarse_scores, motif_probs, motif_incidence, motif_type_ids)
                final_scores = self._blend_scores(coarse_scores, triple_support).clamp(1e-6, 1.0 - 1e-6)

                triple_loss_per_item = F.binary_cross_entropy(
                    final_scores, labels, reduction='none')
                triple_weights = torch.ones_like(labels)
                pos_mask = labels > 0.5
                neg_mask = ~pos_mask
                if pos_mask.any():
                    triple_weights[pos_mask] += deep_positive_weight * (1.0 - rank_feature[pos_mask])
                if neg_mask.any():
                    triple_weights[neg_mask] += hard_negative_weight * rank_feature[neg_mask]
                class_weights = 1.0 + (positive_weight - 1.0) * labels
                triple_loss = (triple_loss_per_item * triple_weights * class_weights).mean()

                pos_scores = final_scores[labels > 0.5]
                neg_indices = torch.where(labels <= 0.5)[0]
                if len(pos_scores) > 0 and len(neg_indices) > 0:
                    hard_neg_order = torch.argsort(
                        coarse_scores[neg_indices], descending=True)
                    hard_neg_indices = neg_indices[
                        hard_neg_order[:hard_negative_top_k]
                    ]
                    hard_neg_scores = final_scores[hard_neg_indices]
                    hard_neg_weights = 1.0 + hard_negative_weight * rank_feature[hard_neg_indices]
                    rank_loss = F.softplus(
                        hard_neg_scores.unsqueeze(0) - pos_scores.unsqueeze(1) + rank_margin
                    )
                    rank_loss = (rank_loss * hard_neg_weights.unsqueeze(0)).mean()
                else:
                    rank_loss = motif_logits.new_tensor(0.0)

                loss = (
                    motif_loss_weight * motif_loss
                    + triple_loss_weight * triple_loss
                    + rank_loss_weight * rank_loss
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        if self.config.get('auto_tune', True):
            self._auto_tune_rerank_hparams(graph_feature_list)

        self.scorer.eval()
        return True

    @torch.no_grad()
    def _auto_tune_rerank_hparams(self, graph_feature_list):
        if self.scorer is None:
            return

        beta_candidates = self.config.get('beta_candidates', [self.config.get('beta', 0.12)])
        protected_candidates = self.config.get(
            'protected_top_k_candidates',
            [self.config.get('protected_top_k', 3)]
        )

        best_objective = None
        best_beta = self.config.get('beta', 0.12)
        best_protected_top_k = self.config.get('protected_top_k', 3)

        for beta in beta_candidates:
            for protected_top_k in protected_candidates:
                score_sum = 0.0
                count = 0
                for graph_item in graph_feature_list:
                    motif_probs = torch.sigmoid(self.scorer(graph_item['motif_features']))
                    triple_support, _ = self._aggregate_motif_scores(
                        graph_item['coarse_scores'],
                        motif_probs,
                        graph_item['motif_incidence'],
                        graph_item['motif_type_ids']
                    )
                    final_scores = self._blend_scores(
                        graph_item['coarse_scores'], triple_support, beta_override=beta)

                    n = len(graph_item['labels'])
                    p = min(int(protected_top_k), n)
                    if p < n:
                        rest_order = torch.argsort(final_scores[p:], descending=True) + p
                        order = torch.cat([
                            torch.arange(p, dtype=torch.long),
                            rest_order
                        ])
                    else:
                        order = torch.arange(n, dtype=torch.long)

                    top10 = order[:min(10, n)]
                    top20 = order[:min(20, n)]
                    labels = graph_item['labels']
                    pos_total = max(labels.sum().item(), 1.0)

                    rec10 = labels[top10].sum().item() / pos_total
                    rec20 = labels[top20].sum().item() / pos_total
                    hit10 = 1.0 if labels[top10].sum().item() > 0 else 0.0
                    noise10 = 1.0 - labels[top10].mean().item()

                    pos_positions = torch.where(labels[order] > 0.5)[0]
                    rr = 0.0 if len(pos_positions) == 0 else 1.0 / (pos_positions[0].item() + 1.0)

                    objective = (
                        2.0 * hit10
                        + 1.6 * rec10
                        + 0.8 * rec20
                        + 1.0 * rr
                        - 0.35 * noise10
                    )
                    score_sum += objective
                    count += 1

                if count == 0:
                    continue
                avg_score = score_sum / count
                if (best_objective is None) or (avg_score > best_objective):
                    best_objective = avg_score
                    best_beta = float(beta)
                    best_protected_top_k = int(protected_top_k)

        self.config['beta'] = best_beta
        self.config['protected_top_k'] = best_protected_top_k
        self.config['auto_tuned_objective'] = best_objective

    def save(self, file_path):
        if self.scorer is None:
            return
        torch.save({
            'config': self.config,
            'input_dim': self.input_dim,
            'scorer_type': 'motif_rerank_mlp',
            'state_dict': self.scorer.state_dict(),
        }, file_path)

    def load(self, file_path):
        rerank_cpt = torch.load(file_path, map_location='cpu')
        if rerank_cpt.get('scorer_type') != 'motif_rerank_mlp':
            raise ValueError('Incompatible reranker checkpoint format')
        self.config.update(rerank_cpt.get('config', {}))
        self.input_dim = rerank_cpt['input_dim']
        self.scorer = MotifRerankMLP(
            self.input_dim, self.config['hidden_dim'])
        self.scorer.load_state_dict(rerank_cpt['state_dict'])
        self.scorer.eval()

    @torch.no_grad()
    def rerank_from_graph(self, graph_dict, output_k):
        candidate_ids = graph_dict['candidate_ids']
        pred_triple_scores = graph_dict['pred_triple_scores']
        coarse_scores = graph_dict['coarse_scores']
        full_sorted_ids = torch.argsort(pred_triple_scores, descending=True)

        if len(candidate_ids) == 0 or self.scorer is None:
            reranked_ids = full_sorted_ids[:output_k]
            return reranked_ids, {}, coarse_scores

        if len(graph_dict['motif_features']) == 0:
            reranked_ids = full_sorted_ids[:output_k]
            return reranked_ids, {}, coarse_scores

        motif_logits = self.scorer(graph_dict['motif_features'])
        motif_probs = torch.sigmoid(motif_logits)
        triple_support, support_aux = self._aggregate_motif_scores(
            coarse_scores,
            motif_probs,
            graph_dict['motif_incidence'],
            graph_dict['motif_type_ids']
        )
        final_candidate_scores = self._blend_scores(coarse_scores, triple_support)

        protected_top_k = min(int(self.config.get('protected_top_k', 0)), len(candidate_ids))
        protected_ids = candidate_ids[:protected_top_k]

        remaining_ids = candidate_ids[protected_top_k:]
        remaining_scores = final_candidate_scores[protected_top_k:]
        remaining_order = torch.argsort(remaining_scores, descending=True)

        reranked_candidate_ids = torch.cat([
            protected_ids,
            remaining_ids[remaining_order]
        ], dim=0)

        candidate_mask = torch.zeros_like(pred_triple_scores, dtype=torch.bool)
        candidate_mask[candidate_ids] = True
        non_candidate_ids = full_sorted_ids[~candidate_mask[full_sorted_ids]]
        reranked_ids = torch.cat([reranked_candidate_ids, non_candidate_ids], dim=0)[:output_k]

        reranked_order_map = {
            triple_id.item(): rank + 1
            for rank, triple_id in enumerate(reranked_candidate_ids)
        }

        rerank_detail_dict = {}
        for idx, triple_id in enumerate(candidate_ids):
            rerank_detail_dict[triple_id.item()] = {
                'coarse_score': coarse_scores[idx].item(),
                'motif_support_score': triple_support[idx].item(),
                'final_score': final_candidate_scores[idx].item(),
                'coarse_rank': idx + 1,
                'reranked_rank': reranked_order_map[triple_id.item()],
                'motif_count': graph_dict['rerank_aux']['motif_count'][idx].item(),
                'chain_motif_count': graph_dict['rerank_aux']['chain_motif_count'][idx].item(),
                'bridge_motif_count': graph_dict['rerank_aux']['bridge_motif_count'][idx].item(),
                'shared_motif_count': graph_dict['rerank_aux']['shared_motif_count'][idx].item(),
                'motif_support_max': support_aux['support_max'][idx].item(),
                'motif_support_mean': support_aux['support_mean'][idx].item(),
                'motif_support_topk_mean': support_aux['support_topk_mean'][idx].item(),
                'q_rel_sim': graph_dict['rerank_aux']['q_rel_sim'][idx].item(),
                'q_triple_sim': graph_dict['rerank_aux']['q_triple_sim'][idx].item(),
                'triple_lexical_overlap': graph_dict['rerank_aux']['triple_lexical_overlap'][idx].item(),
                'topic_hit': graph_dict['rerank_aux']['any_topic_hit'][idx].item(),
                'dde_signal': graph_dict['rerank_aux']['dde_signal'][idx].item(),
                'chain_in_degree': graph_dict['rerank_aux']['chain_in_degree'][idx].item(),
                'chain_out_degree': graph_dict['rerank_aux']['chain_out_degree'][idx].item(),
                'shared_degree': graph_dict['rerank_aux']['shared_degree'][idx].item(),
                'bridge_candidate_flag': graph_dict['rerank_aux']['bridge_candidate_flag'][idx].item(),
            }

        return reranked_ids, rerank_detail_dict, final_candidate_scores

    @torch.no_grad()
    def rerank_sample(self, model, raw_sample, device, output_k):
        graph_dict = self.collect_graph_features(model, raw_sample, device)
        return self.rerank_from_graph(graph_dict, output_k)


def get_default_rerank_path(checkpoint_path):
    return os.path.join(os.path.dirname(checkpoint_path), 'graph_consistency_reranker.pth')
