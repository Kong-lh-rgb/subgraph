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
    return set(re.findall(r"[a-z0-9]+", text.lower()))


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


class DirectnessRerankMLP(nn.Module):
    def __init__(self, scalar_input_dim, repr_input_dim, hidden_dim):
        super().__init__()
        self.scalar_net = nn.Sequential(
            nn.Linear(scalar_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.repr_net = nn.Sequential(
            nn.Linear(repr_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, scalar_features, repr_features):
        scalar_hidden = self.scalar_net(scalar_features)
        repr_hidden = self.repr_net(repr_features)
        return self.fuse(torch.cat([scalar_hidden, repr_hidden], dim=1)).reshape(-1)


class GraphConsistencyReranker:
    def __init__(self, rerank_config):
        self.config = dict(rerank_config)
        self.motif_scorer = None
        self.direct_scorer = None
        self.motif_input_dim = None
        self.direct_scalar_dim = None
        self.direct_repr_dim = None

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
                return float(self.config.get("pair_partial_target", 0.15))
            return 0.0

        if motif_type == SHARED_MOTIF:
            if pos_count == size:
                return 0.85
            if pos_count > 0:
                return float(self.config.get("shared_partial_target", 0.08))
            return 0.0

        center_is_positive = float(member_labels[1].item()) if size >= 3 else 0.0
        if pos_count >= 2 and center_is_positive > 0.5:
            return 1.0
        if pos_count >= 2:
            return 0.8
        if pos_count > 0:
            return float(self.config.get("bridge_partial_target", 0.10))
        return 0.0

    def _build_rank_feature(self, num_candidates, device):
        return torch.linspace(
            1.0,
            0.0 if num_candidates > 1 else 1.0,
            steps=num_candidates,
            device=device,
        )

    def _build_topheavy_weights(self, num_candidates, device):
        rank_idx = torch.arange(num_candidates, device=device)
        weights = torch.ones(num_candidates, device=device)
        weights += float(self.config.get("top10_weight", 0.35)) * (rank_idx < 10).float()
        weights += float(self.config.get("top5_weight", 0.45)) * (rank_idx < 5).float()
        weights += float(self.config.get("top3_weight", 0.60)) * (rank_idx < 3).float()
        return weights

    def _build_motif_feature(self, motif_type, member_ids, subtype_flags, node_aux):
        member_tensor = torch.tensor(member_ids, dtype=torch.long)

        coarse = node_aux["coarse_scores"][member_tensor]
        q_rel = node_aux["q_rel_sim"][member_tensor]
        q_triple = node_aux["q_triple_sim"][member_tensor]
        lexical = node_aux["triple_lexical_overlap"][member_tensor]
        topic = node_aux["any_topic_hit"][member_tensor]
        dde = node_aux["dde_signal"][member_tensor]
        chain_in = node_aux["chain_in_degree"][member_tensor]
        chain_out = node_aux["chain_out_degree"][member_tensor]
        shared_deg = node_aux["shared_degree"][member_tensor]
        bridge_candidate = node_aux["bridge_candidate_flag"][member_tensor]
        rank_feature = node_aux["rank_feature"][member_tensor]

        center_id = member_ids[1] if motif_type == BRIDGE_MOTIF and len(member_ids) == 3 else None
        if center_id is None:
            center_coarse = coarse.new_tensor(0.0)
            center_q_rel = coarse.new_tensor(0.0)
            center_topic = coarse.new_tensor(0.0)
            center_dde = coarse.new_tensor(0.0)
        else:
            center_coarse = node_aux["coarse_scores"][center_id]
            center_q_rel = node_aux["q_rel_sim"][center_id]
            center_topic = node_aux["any_topic_hit"][center_id]
            center_dde = node_aux["dde_signal"][center_id]

        endpoint_ids = [member_ids[0], member_ids[-1]]
        endpoint_tensor = torch.tensor(endpoint_ids, dtype=torch.long)
        endpoint_topic = node_aux["any_topic_hit"][endpoint_tensor].max()
        endpoint_q_rel = node_aux["q_rel_sim"][endpoint_tensor].max()

        return torch.tensor([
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
            self._pair_compat_mean(coarse).item(),
            self._pair_compat_mean(q_rel).item(),
            self._pair_compat_mean(dde).item(),
            self._pair_compat_mean(lexical).item(),
            chain_in.mean().item(),
            chain_out.mean().item(),
            shared_deg.mean().item(),
            bridge_candidate.mean().item(),
            center_coarse.item(),
            center_q_rel.item(),
            center_topic.item(),
            center_dde.item(),
            float(subtype_flags.get("shared_hh", 0.0)),
            float(subtype_flags.get("shared_ht", 0.0)),
            float(subtype_flags.get("shared_th", 0.0)),
            float(subtype_flags.get("shared_tt", 0.0)),
            endpoint_topic.item(),
            endpoint_q_rel.item(),
            rank_feature.mean().item(),
            rank_feature.min().item(),
        ], dtype=torch.float32)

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
        top_n,
    ):
        num_triples = len(pred_triple_scores)
        num_candidates = min(top_n, num_triples)
        if num_candidates == 0:
            empty_long = pred_triple_scores.new_zeros(0, dtype=torch.long).cpu()
            empty_float = pred_triple_scores.new_zeros(0).cpu()
            empty_bool = pred_triple_scores.new_zeros((0, 0), dtype=torch.bool).cpu()
            return {
                "candidate_ids": empty_long,
                "coarse_scores": empty_float,
                "pred_triple_scores": pred_triple_scores.detach().cpu(),
                "labels": empty_float,
                "motif_features": empty_float.new_zeros((0, 0)),
                "motif_targets": empty_float,
                "motif_incidence": empty_bool,
                "motif_type_ids": empty_long,
                "direct_scalar_features": empty_float.new_zeros((0, 0)),
                "direct_repr_features": empty_float.new_zeros((0, 0)),
                "rerank_aux": {},
            }

        top_results = torch.topk(pred_triple_scores, num_candidates)
        candidate_ids = top_results.indices.detach().cpu()
        coarse_scores = top_results.values.detach().cpu()

        entity_list = raw_sample["text_entity_list"] + raw_sample["non_text_entity_list"]
        relation_list = raw_sample["relation_list"]

        q_vec = _safe_normalize(q_emb.detach().cpu().reshape(-1))
        relation_embs = _safe_normalize(relation_embs.detach().cpu())
        semantic_entity_embs = _safe_normalize(aux_dict["semantic_entity_embs"].detach().cpu())
        structural_entity_embs = aux_dict["structural_entity_embs"].detach().cpu()

        cand_h_ids = h_id_tensor[candidate_ids].detach().cpu()
        cand_r_ids = r_id_tensor[candidate_ids].detach().cpu()
        cand_t_ids = t_id_tensor[candidate_ids].detach().cpu()
        cand_h_texts = [entity_list[h_id.item()] for h_id in cand_h_ids]
        cand_r_texts = [relation_list[r_id.item()] for r_id in cand_r_ids]
        cand_t_texts = [entity_list[t_id.item()] for t_id in cand_t_ids]
        labels = (raw_sample["target_triple_probs"][candidate_ids].detach().cpu() > 0).float()

        q_head_sim = _scale_similarity((semantic_entity_embs[cand_h_ids] * q_vec).sum(dim=1))
        q_rel_sim = _scale_similarity((relation_embs[cand_r_ids] * q_vec).sum(dim=1))
        q_tail_sim = _scale_similarity((semantic_entity_embs[cand_t_ids] * q_vec).sum(dim=1))
        q_triple_sim = torch.stack([q_head_sim, q_rel_sim, q_tail_sim], dim=1).mean(dim=1)

        q_tokens = _simple_tokenize(raw_sample["question"])
        head_lexical_overlap = torch.tensor(
            [_lexical_overlap_ratio(q_tokens, text) for text in cand_h_texts],
            dtype=torch.float32,
        )
        rel_lexical_overlap = torch.tensor(
            [_lexical_overlap_ratio(q_tokens, text) for text in cand_r_texts],
            dtype=torch.float32,
        )
        tail_lexical_overlap = torch.tensor(
            [_lexical_overlap_ratio(q_tokens, text) for text in cand_t_texts],
            dtype=torch.float32,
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

        rank_feature = self._build_rank_feature(num_candidates, coarse_scores.device)
        topheavy_feature = self._build_topheavy_weights(num_candidates, coarse_scores.device)

        topic_entity_ids = set(raw_sample["q_entity_id_list"])
        head_topic_hit = torch.tensor(
            [1.0 if h_id.item() in topic_entity_ids else 0.0 for h_id in cand_h_ids],
            dtype=torch.float32,
        )
        tail_topic_hit = torch.tensor(
            [1.0 if t_id.item() in topic_entity_ids else 0.0 for t_id in cand_t_ids],
            dtype=torch.float32,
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
                    cand_t_ids[j].item() == cand_h_ids[i].item()
                )
                if is_chain:
                    continue

                shared_motif_specs.append((i, j, {
                    "shared_hh": 1.0 if hh else 0.0,
                    "shared_ht": 1.0 if ht else 0.0,
                    "shared_th": 1.0 if th else 0.0,
                    "shared_tt": 1.0 if tt else 0.0,
                }))
                shared_degree[i] += 1.0
                shared_degree[j] += 1.0

        for i in range(num_candidates):
            incoming_chain[i].sort(key=lambda idx: coarse_scores[idx].item(), reverse=True)
            outgoing_chain[i].sort(key=lambda idx: coarse_scores[idx].item(), reverse=True)

        chain_in_degree = torch.tensor(
            [len(incoming_chain[i]) / degree_norm for i in range(num_candidates)],
            dtype=torch.float32,
        )
        chain_out_degree = torch.tensor(
            [len(outgoing_chain[i]) / degree_norm for i in range(num_candidates)],
            dtype=torch.float32,
        )
        shared_degree /= degree_norm
        bridge_candidate_flag = ((chain_in_degree > 0) & (chain_out_degree > 0)).float()

        node_aux = {
            "coarse_scores": coarse_scores,
            "q_rel_sim": q_rel_sim,
            "q_triple_sim": q_triple_sim,
            "triple_lexical_overlap": triple_lexical_overlap,
            "any_topic_hit": any_topic_hit,
            "dde_signal": dde_signal,
            "chain_in_degree": chain_in_degree,
            "chain_out_degree": chain_out_degree,
            "shared_degree": shared_degree,
            "bridge_candidate_flag": bridge_candidate_flag,
            "rank_feature": rank_feature,
        }

        motif_feature_list = []
        motif_target_list = []
        motif_incidence_rows = []
        motif_type_id_list = []

        for src_id, dst_id in chain_motif_specs:
            member_ids = [src_id, dst_id]
            motif_feature_list.append(self._build_motif_feature(CHAIN_MOTIF, member_ids, {}, node_aux))
            motif_target_list.append(self._compute_motif_target(labels[member_ids], CHAIN_MOTIF))
            incidence_row = torch.zeros(num_candidates, dtype=torch.bool)
            incidence_row[src_id] = True
            incidence_row[dst_id] = True
            motif_incidence_rows.append(incidence_row)
            motif_type_id_list.append(CHAIN_MOTIF)

        max_bridge_fanout = int(self.config.get("bridge_fanout", 4))
        for center_id in range(num_candidates):
            incoming_ids = incoming_chain[center_id][:max_bridge_fanout]
            outgoing_ids = outgoing_chain[center_id][:max_bridge_fanout]
            for left_id in incoming_ids:
                for right_id in outgoing_ids:
                    if left_id == right_id:
                        continue
                    member_ids = [left_id, center_id, right_id]
                    motif_feature_list.append(self._build_motif_feature(BRIDGE_MOTIF, member_ids, {}, node_aux))
                    motif_target_list.append(self._compute_motif_target(labels[member_ids], BRIDGE_MOTIF))
                    incidence_row = torch.zeros(num_candidates, dtype=torch.bool)
                    incidence_row[left_id] = True
                    incidence_row[center_id] = True
                    incidence_row[right_id] = True
                    motif_incidence_rows.append(incidence_row)
                    motif_type_id_list.append(BRIDGE_MOTIF)

        for left_id, right_id, subtype_flags in shared_motif_specs:
            member_ids = [left_id, right_id]
            motif_feature_list.append(self._build_motif_feature(SHARED_MOTIF, member_ids, subtype_flags, node_aux))
            motif_target_list.append(self._compute_motif_target(labels[member_ids], SHARED_MOTIF))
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

        head_entity_repr = aux_dict["head_entity_repr"][candidate_ids].detach().cpu()
        relation_triple_embs = aux_dict["relation_triple_embs"][candidate_ids].detach().cpu()
        tail_entity_repr = aux_dict["tail_entity_repr"][candidate_ids].detach().cpu()
        q_expanded = aux_dict["q_emb"].detach().cpu().expand(num_candidates, -1)
        direct_repr_features = torch.cat(
            [q_expanded, head_entity_repr, relation_triple_embs, tail_entity_repr], dim=1
        )

        direct_scalar_features = torch.stack([
            coarse_scores,
            rank_feature,
            topheavy_feature,
            q_head_sim,
            q_rel_sim,
            q_tail_sim,
            q_triple_sim,
            head_lexical_overlap,
            rel_lexical_overlap,
            tail_lexical_overlap,
            triple_lexical_overlap,
            head_topic_hit,
            tail_topic_hit,
            any_topic_hit,
            head_struct_signal,
            tail_struct_signal,
            dde_signal,
            chain_in_degree,
            chain_out_degree,
            shared_degree,
            bridge_candidate_flag,
        ], dim=1)

        rerank_aux = {
            "q_rel_sim": q_rel_sim,
            "q_triple_sim": q_triple_sim,
            "q_head_sim": q_head_sim,
            "q_tail_sim": q_tail_sim,
            "head_lexical_overlap": head_lexical_overlap,
            "rel_lexical_overlap": rel_lexical_overlap,
            "tail_lexical_overlap": tail_lexical_overlap,
            "triple_lexical_overlap": triple_lexical_overlap,
            "head_topic_hit": head_topic_hit,
            "tail_topic_hit": tail_topic_hit,
            "any_topic_hit": any_topic_hit,
            "head_struct_signal": head_struct_signal,
            "tail_struct_signal": tail_struct_signal,
            "dde_signal": dde_signal,
            "chain_in_degree": chain_in_degree,
            "chain_out_degree": chain_out_degree,
            "shared_degree": shared_degree,
            "bridge_candidate_flag": bridge_candidate_flag,
            "rank_feature": rank_feature,
            "topheavy_feature": topheavy_feature,
            "motif_count": motif_incidence.sum(dim=0).float()
            if len(motif_incidence) > 0 else coarse_scores.new_zeros(num_candidates),
            "chain_motif_count": motif_incidence[motif_type_ids == CHAIN_MOTIF].sum(dim=0).float()
            if len(motif_incidence) > 0 and (motif_type_ids == CHAIN_MOTIF).any()
            else coarse_scores.new_zeros(num_candidates),
            "bridge_motif_count": motif_incidence[motif_type_ids == BRIDGE_MOTIF].sum(dim=0).float()
            if len(motif_incidence) > 0 and (motif_type_ids == BRIDGE_MOTIF).any()
            else coarse_scores.new_zeros(num_candidates),
            "shared_motif_count": motif_incidence[motif_type_ids == SHARED_MOTIF].sum(dim=0).float()
            if len(motif_incidence) > 0 and (motif_type_ids == SHARED_MOTIF).any()
            else coarse_scores.new_zeros(num_candidates),
        }

        return {
            "candidate_ids": candidate_ids,
            "coarse_scores": coarse_scores,
            "pred_triple_scores": pred_triple_scores.detach().cpu(),
            "labels": labels,
            "motif_features": motif_features,
            "motif_targets": motif_targets,
            "motif_incidence": motif_incidence,
            "motif_type_ids": motif_type_ids,
            "direct_scalar_features": direct_scalar_features,
            "direct_repr_features": direct_repr_features,
            "rerank_aux": rerank_aux,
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
            return_aux=True,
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
            top_n,
        )
        graph_dict.update({
            "h_id_tensor": h_id_tensor.detach().cpu(),
            "r_id_tensor": r_id_tensor.detach().cpu(),
            "t_id_tensor": t_id_tensor.detach().cpu(),
        })
        return graph_dict

    @torch.no_grad()
    def collect_graph_features(self, model, raw_sample, device):
        return self._collect_graph_features(model, raw_sample, device, self.config["top_n"])

    def _aggregate_struct_support(self, graph_item, motif_probs):
        coarse_scores = graph_item["coarse_scores"]
        motif_incidence = graph_item["motif_incidence"]
        motif_type_ids = graph_item["motif_type_ids"]
        num_candidates = len(coarse_scores)

        if len(motif_probs) == 0:
            empty = coarse_scores.new_zeros(num_candidates)
            return coarse_scores.clone(), {
                "support_max": empty,
                "support_mean": empty,
                "support_topk_mean": empty,
                "support_count": empty,
            }

        type_weights = coarse_scores.new_tensor([
            float(self.config.get("chain_type_weight", 1.0)),
            float(self.config.get("bridge_type_weight", 1.1)),
            float(self.config.get("shared_type_weight", 0.9)),
        ])
        effective_probs = motif_probs * type_weights[motif_type_ids]

        motif_incidence_f = motif_incidence.float()
        support_count = motif_incidence_f.sum(dim=0)
        support_sum = torch.matmul(motif_incidence_f.t(), effective_probs)
        support_mean = support_sum / support_count.clamp(min=1.0)

        masked_scores = torch.where(
            motif_incidence,
            effective_probs.unsqueeze(1).expand(-1, num_candidates),
            effective_probs.new_full((len(effective_probs), num_candidates), -1e4),
        )
        support_max = masked_scores.max(dim=0).values
        support_max[support_count == 0] = 0.0

        top_k = min(int(self.config.get("support_top_k", 3)), len(effective_probs))
        topk_values = torch.topk(masked_scores, k=top_k, dim=0).values.clamp(min=0.0)
        support_topk_mean = topk_values.sum(dim=0) / support_count.clamp(min=1.0).clamp(max=float(top_k))

        count_scale = float(self.config.get("support_count_scale", 6.0))
        count_signal = (support_count / max(count_scale, 1.0)).clamp(0.0, 1.0)

        support_score = (
            float(self.config.get("support_max_weight", 0.45)) * support_max
            + float(self.config.get("support_topk_weight", 0.30)) * support_topk_mean
            + float(self.config.get("support_mean_weight", 0.15)) * support_mean
            + float(self.config.get("support_count_weight", 0.10)) * count_signal
        ).clamp(0.0, 1.0)
        support_score = torch.where(support_count > 0, support_score, coarse_scores)
        return support_score, {
            "support_max": support_max,
            "support_mean": support_mean,
            "support_topk_mean": support_topk_mean,
            "support_count": support_count,
        }

    def _compute_directness_scores(self, graph_item):
        if self.direct_scorer is None:
            return graph_item["coarse_scores"].clone()
        direct_logits = self.direct_scorer(
            graph_item["direct_scalar_features"],
            graph_item["direct_repr_features"],
        )
        return torch.sigmoid(direct_logits)

    def _compute_final_scores(self, graph_item, struct_scores, direct_scores, lambda_struct=None, lambda_direct=None):
        coarse_scores = graph_item["coarse_scores"]
        lambda_struct = float(self.config.get("lambda_struct", 0.14) if lambda_struct is None else lambda_struct)
        lambda_direct = float(self.config.get("lambda_direct", 0.22) if lambda_direct is None else lambda_direct)
        delta_clip = float(self.config.get("delta_clip", 0.18))

        delta_struct = (struct_scores - coarse_scores).clamp(-delta_clip, delta_clip)
        delta_direct = (direct_scores - coarse_scores).clamp(-delta_clip, delta_clip)

        total_correction = lambda_struct * delta_struct + lambda_direct * delta_direct

        protect_top_k = int(self.config.get("protect_top_k", self.config.get("protected_top_k", 3)))
        protect_down_clip = float(self.config.get("protect_down_clip", 0.03))
        protect_up_clip = float(self.config.get("protect_up_clip", 0.08))
        if protect_top_k > 0:
            total_correction[:protect_top_k] = total_correction[:protect_top_k].clamp(
                -protect_down_clip, protect_up_clip
            )

        final_scores = (coarse_scores + total_correction).clamp(0.0, 1.0)
        return final_scores, delta_struct, delta_direct, total_correction

    def _compute_motif_loss(self, motif_logits, motif_targets, motif_features):
        loss_per_item = F.binary_cross_entropy_with_logits(motif_logits, motif_targets, reduction="none")
        positive_weight = float(self.config.get("positive_weight", 6.0))
        hard_negative_weight = float(self.config.get("hard_negative_weight", 2.0))
        motif_weights = (
            1.0
            + (positive_weight - 1.0) * motif_targets
            + hard_negative_weight * (1.0 - motif_targets) * motif_features[:, 5]
        )
        return (loss_per_item * motif_weights).mean()

    def _compute_weighted_bce(self, pred_scores, labels, rank_feature, topheavy_feature, positive_weight, deep_positive_weight, hard_negative_weight):
        pred_scores = pred_scores.clamp(1e-6, 1.0 - 1e-6)
        loss_per_item = F.binary_cross_entropy(pred_scores, labels, reduction="none")
        weights = torch.ones_like(labels)
        pos_mask = labels > 0.5
        neg_mask = ~pos_mask
        if pos_mask.any():
            weights[pos_mask] += deep_positive_weight * (1.0 - rank_feature[pos_mask])
        if neg_mask.any():
            weights[neg_mask] += hard_negative_weight * rank_feature[neg_mask]
        weights = weights * topheavy_feature
        class_weights = 1.0 + (positive_weight - 1.0) * labels
        return (loss_per_item * weights * class_weights).mean()

    def _compute_topheavy_rank_loss(self, final_scores, direct_scores, labels, coarse_scores, rank_feature, topheavy_feature):
        pos_indices = torch.where(labels > 0.5)[0]
        neg_indices = torch.where(labels <= 0.5)[0]
        if len(pos_indices) == 0 or len(neg_indices) == 0:
            zero = final_scores.new_tensor(0.0)
            return zero, zero

        hard_negative_top_k = int(self.config.get("hard_negative_top_k", 20))
        hard_neg_order = torch.argsort(coarse_scores[neg_indices], descending=True)
        hard_neg_indices = neg_indices[hard_neg_order[:hard_negative_top_k]]

        rank_margin = float(self.config.get("rank_margin", 0.1))
        direct_rank_margin = float(self.config.get("direct_rank_margin", 0.05))

        pos_final = final_scores[pos_indices]
        neg_final = final_scores[hard_neg_indices]
        pos_direct = direct_scores[pos_indices]
        neg_direct = direct_scores[hard_neg_indices]

        pos_pair_weights = 1.0 + float(self.config.get("positive_pair_depth_weight", 1.0)) * (1.0 - rank_feature[pos_indices])
        neg_pair_weights = 1.0 + float(self.config.get("negative_pair_topheavy_weight", 1.0)) * topheavy_feature[hard_neg_indices]

        rank_loss = F.softplus(
            neg_final.unsqueeze(0) - pos_final.unsqueeze(1) + rank_margin
        )
        rank_loss = (rank_loss * pos_pair_weights.unsqueeze(1) * neg_pair_weights.unsqueeze(0)).mean()

        direct_rank_loss = F.softplus(
            neg_direct.unsqueeze(0) - pos_direct.unsqueeze(1) + direct_rank_margin
        )
        direct_rank_loss = (direct_rank_loss * pos_pair_weights.unsqueeze(1) * neg_pair_weights.unsqueeze(0)).mean()
        return rank_loss, direct_rank_loss

    def fit(self, model, fit_set, device):
        graph_feature_list = []
        enable_struct_branch = bool(self.config.get("enable_struct_branch", True))
        enable_direct_branch = bool(self.config.get("enable_direct_branch", True))

        model.eval()
        for raw_sample in tqdm(fit_set, desc="Fitting reranker"):
            graph_dict = self._collect_graph_features(model, raw_sample, device, self.config["top_n"])
            if len(graph_dict["labels"]) == 0:
                continue
            if graph_dict["labels"].sum().item() == 0:
                continue
            if (not enable_direct_branch) and enable_struct_branch and len(graph_dict["motif_features"]) == 0:
                continue
            graph_feature_list.append({
                "motif_features": graph_dict["motif_features"],
                "motif_targets": graph_dict["motif_targets"],
                "motif_incidence": graph_dict["motif_incidence"],
                "motif_type_ids": graph_dict["motif_type_ids"],
                "direct_scalar_features": graph_dict["direct_scalar_features"],
                "direct_repr_features": graph_dict["direct_repr_features"],
                "labels": graph_dict["labels"],
                "coarse_scores": graph_dict["coarse_scores"],
                "rerank_aux": graph_dict["rerank_aux"],
            })

        if len(graph_feature_list) == 0:
            return False

        hidden_dim = int(self.config["hidden_dim"])
        if enable_struct_branch:
            motif_dims = [item["motif_features"].shape[1] for item in graph_feature_list if item["motif_features"].numel() > 0]
            if len(motif_dims) > 0:
                self.motif_input_dim = motif_dims[0]
                self.motif_scorer = MotifRerankMLP(self.motif_input_dim, hidden_dim)
                self.motif_scorer.train()

        if enable_direct_branch:
            self.direct_scalar_dim = graph_feature_list[0]["direct_scalar_features"].shape[1]
            self.direct_repr_dim = graph_feature_list[0]["direct_repr_features"].shape[1]
            self.direct_scorer = DirectnessRerankMLP(self.direct_scalar_dim, self.direct_repr_dim, hidden_dim)
            self.direct_scorer.train()

        param_list = []
        if self.motif_scorer is not None:
            param_list.extend(self.motif_scorer.parameters())
        if self.direct_scorer is not None:
            param_list.extend(self.direct_scorer.parameters())
        if len(param_list) == 0:
            return False
        optimizer = Adam(
            param_list,
            lr=self.config["lr"],
            weight_decay=self.config["weight_decay"],
        )

        positive_weight = float(self.config.get("positive_weight", 6.0))
        hard_negative_weight = float(self.config.get("hard_negative_weight", 2.0))
        deep_positive_weight = float(self.config.get("deep_positive_weight", 1.5))
        w_motif = float(self.config.get("w_motif", self.config.get("motif_loss_weight", 0.10)))
        w_triple = float(self.config.get("w_triple", self.config.get("triple_loss_weight", 0.35)))
        w_rank = float(self.config.get("w_rank", self.config.get("rank_loss_weight", 1.0)))
        w_direct = float(self.config.get("w_direct", 0.55))

        for _ in range(self.config["num_epochs"]):
            sample_order = torch.randperm(len(graph_feature_list))
            for sample_idx in sample_order.tolist():
                graph_item = graph_feature_list[sample_idx]
                labels = graph_item["labels"]
                coarse_scores = graph_item["coarse_scores"]
                rank_feature = graph_item["rerank_aux"]["rank_feature"].clamp(0.0, 1.0)
                topheavy_feature = graph_item["rerank_aux"]["topheavy_feature"]

                motif_loss = coarse_scores.new_tensor(0.0)
                if enable_struct_branch and self.motif_scorer is not None and len(graph_item["motif_features"]) > 0:
                    motif_logits = self.motif_scorer(graph_item["motif_features"])
                    motif_probs = torch.sigmoid(motif_logits)
                    motif_loss = self._compute_motif_loss(
                        motif_logits,
                        graph_item["motif_targets"],
                        graph_item["motif_features"],
                    )
                    struct_scores, _ = self._aggregate_struct_support(graph_item, motif_probs)
                else:
                    struct_scores = coarse_scores.clone()

                if enable_direct_branch and self.direct_scorer is not None:
                    direct_scores = self._compute_directness_scores(graph_item)
                    direct_loss = self._compute_weighted_bce(
                        direct_scores,
                        labels,
                        rank_feature,
                        topheavy_feature,
                        positive_weight,
                        deep_positive_weight,
                        hard_negative_weight,
                    )
                else:
                    direct_scores = coarse_scores.clone()
                    direct_loss = coarse_scores.new_tensor(0.0)

                final_scores, _, _, _ = self._compute_final_scores(graph_item, struct_scores, direct_scores)
                triple_loss = self._compute_weighted_bce(
                    final_scores,
                    labels,
                    rank_feature,
                    topheavy_feature,
                    positive_weight,
                    deep_positive_weight,
                    hard_negative_weight,
                )

                rank_loss, direct_rank_loss = self._compute_topheavy_rank_loss(
                    final_scores,
                    direct_scores,
                    labels,
                    coarse_scores,
                    rank_feature,
                    topheavy_feature,
                )

                loss = (
                    w_motif * motif_loss
                    + w_triple * triple_loss
                    + w_rank * rank_loss
                    + w_direct * (direct_loss + direct_rank_loss)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        if self.config.get("auto_tune", True):
            self._auto_tune_rerank_hparams(graph_feature_list)

        if self.motif_scorer is not None:
            self.motif_scorer.eval()
        if self.direct_scorer is not None:
            self.direct_scorer.eval()
        return True

    @torch.no_grad()
    def _auto_tune_rerank_hparams(self, graph_feature_list):
        lambda_struct_candidates = self.config.get("lambda_struct_candidates", [self.config.get("lambda_struct", 0.14)])
        lambda_direct_candidates = self.config.get("lambda_direct_candidates", [self.config.get("lambda_direct", 0.22)])
        protect_candidates = self.config.get(
            "protect_top_k_candidates",
            self.config.get(
                "protected_top_k_candidates",
                [self.config.get("protect_top_k", self.config.get("protected_top_k", 3))],
            ),
        )

        best_objective = None
        best_lambda_struct = self.config.get("lambda_struct", 0.14)
        best_lambda_direct = self.config.get("lambda_direct", 0.22)
        best_protect_top_k = self.config.get("protect_top_k", 3)

        for lambda_struct in lambda_struct_candidates:
            for lambda_direct in lambda_direct_candidates:
                for protect_top_k in protect_candidates:
                    score_sum = 0.0
                    count = 0
                    for graph_item in graph_feature_list:
                        if self.motif_scorer is not None and len(graph_item["motif_features"]) > 0:
                            motif_probs = torch.sigmoid(self.motif_scorer(graph_item["motif_features"]))
                            struct_scores, _ = self._aggregate_struct_support(graph_item, motif_probs)
                        else:
                            struct_scores = graph_item["coarse_scores"].clone()

                        if self.direct_scorer is not None:
                            direct_scores = self._compute_directness_scores(graph_item)
                        else:
                            direct_scores = graph_item["coarse_scores"].clone()

                        old_protect_top_k = self.config.get("protect_top_k", self.config.get("protected_top_k", 3))
                        self.config["protect_top_k"] = int(protect_top_k)
                        final_scores, _, _, _ = self._compute_final_scores(
                            graph_item,
                            struct_scores,
                            direct_scores,
                            lambda_struct=lambda_struct,
                            lambda_direct=lambda_direct,
                        )
                        self.config["protect_top_k"] = old_protect_top_k

                        n = len(graph_item["labels"])
                        order = torch.argsort(final_scores, descending=True)
                        labels = graph_item["labels"]
                        top3 = order[:min(3, n)]
                        top5 = order[:min(5, n)]
                        top10 = order[:min(10, n)]
                        top20 = order[:min(20, n)]
                        pos_total = max(labels.sum().item(), 1.0)

                        rec3 = labels[top3].sum().item() / pos_total
                        rec5 = labels[top5].sum().item() / pos_total
                        rec10 = labels[top10].sum().item() / pos_total
                        rec20 = labels[top20].sum().item() / pos_total
                        hit3 = 1.0 if labels[top3].sum().item() > 0 else 0.0
                        hit5 = 1.0 if labels[top5].sum().item() > 0 else 0.0
                        noise10 = 1.0 - labels[top10].mean().item()

                        pos_positions = torch.where(labels[order] > 0.5)[0]
                        rr = 0.0 if len(pos_positions) == 0 else 1.0 / (pos_positions[0].item() + 1.0)

                        objective = (
                            2.2 * hit3
                            + 1.8 * hit5
                            + 1.8 * rec3
                            + 1.6 * rec5
                            + 1.2 * rec10
                            + 0.8 * rec20
                            + 1.6 * rr
                            - 0.40 * noise10
                        )
                        score_sum += objective
                        count += 1

                    if count == 0:
                        continue
                    avg_score = score_sum / count
                    if (best_objective is None) or (avg_score > best_objective):
                        best_objective = avg_score
                        best_lambda_struct = float(lambda_struct)
                        best_lambda_direct = float(lambda_direct)
                        best_protect_top_k = int(protect_top_k)

        self.config["lambda_struct"] = best_lambda_struct
        self.config["lambda_direct"] = best_lambda_direct
        self.config["protect_top_k"] = best_protect_top_k
        self.config["auto_tuned_objective"] = best_objective

    def save(self, file_path):
        state_dict = {}
        if self.motif_scorer is not None:
            state_dict["motif_state_dict"] = self.motif_scorer.state_dict()
        if self.direct_scorer is not None:
            state_dict["direct_state_dict"] = self.direct_scorer.state_dict()
        torch.save({
            "config": self.config,
            "motif_input_dim": self.motif_input_dim,
            "direct_scalar_dim": self.direct_scalar_dim,
            "direct_repr_dim": self.direct_repr_dim,
            "scorer_type": "dual_signal_reranker",
            **state_dict,
        }, file_path)

    def load(self, file_path):
        rerank_cpt = torch.load(file_path, map_location="cpu")
        if rerank_cpt.get("scorer_type") != "dual_signal_reranker":
            raise ValueError("Incompatible reranker checkpoint format")
        self.config.update(rerank_cpt.get("config", {}))
        hidden_dim = self.config["hidden_dim"]
        self.motif_input_dim = rerank_cpt.get("motif_input_dim")
        self.direct_scalar_dim = rerank_cpt.get("direct_scalar_dim")
        self.direct_repr_dim = rerank_cpt.get("direct_repr_dim")

        if self.motif_input_dim is not None and "motif_state_dict" in rerank_cpt:
            self.motif_scorer = MotifRerankMLP(self.motif_input_dim, hidden_dim)
            self.motif_scorer.load_state_dict(rerank_cpt["motif_state_dict"])
            self.motif_scorer.eval()
        else:
            self.motif_scorer = None

        if self.direct_scalar_dim is not None and self.direct_repr_dim is not None and "direct_state_dict" in rerank_cpt:
            self.direct_scorer = DirectnessRerankMLP(self.direct_scalar_dim, self.direct_repr_dim, hidden_dim)
            self.direct_scorer.load_state_dict(rerank_cpt["direct_state_dict"])
            self.direct_scorer.eval()
        else:
            self.direct_scorer = None

    @torch.no_grad()
    def rerank_from_graph(self, graph_dict, output_k):
        candidate_ids = graph_dict["candidate_ids"]
        pred_triple_scores = graph_dict["pred_triple_scores"]
        coarse_scores = graph_dict["coarse_scores"]
        full_sorted_ids = torch.argsort(pred_triple_scores, descending=True)

        if len(candidate_ids) == 0:
            reranked_ids = full_sorted_ids[:output_k]
            return reranked_ids, {}, coarse_scores

        if self.motif_scorer is not None and len(graph_dict["motif_features"]) > 0:
            motif_probs = torch.sigmoid(self.motif_scorer(graph_dict["motif_features"]))
            struct_scores, support_aux = self._aggregate_struct_support(graph_dict, motif_probs)
        else:
            struct_scores = coarse_scores.clone()
            support_aux = {
                "support_max": coarse_scores.new_zeros(len(coarse_scores)),
                "support_mean": coarse_scores.new_zeros(len(coarse_scores)),
                "support_topk_mean": coarse_scores.new_zeros(len(coarse_scores)),
                "support_count": coarse_scores.new_zeros(len(coarse_scores)),
            }

        if self.direct_scorer is not None:
            direct_scores = self._compute_directness_scores(graph_dict)
        else:
            direct_scores = coarse_scores.clone()

        final_candidate_scores, delta_struct, delta_direct, total_correction = self._compute_final_scores(
            graph_dict,
            struct_scores,
            direct_scores,
        )

        reranked_candidate_ids = candidate_ids[torch.argsort(final_candidate_scores, descending=True)]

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
                "coarse_score": coarse_scores[idx].item(),
                "struct_score": struct_scores[idx].item(),
                "direct_score": direct_scores[idx].item(),
                "final_score": final_candidate_scores[idx].item(),
                "delta_struct": delta_struct[idx].item(),
                "delta_direct": delta_direct[idx].item(),
                "total_correction": total_correction[idx].item(),
                "coarse_rank": idx + 1,
                "reranked_rank": reranked_order_map[triple_id.item()],
                "motif_count": graph_dict["rerank_aux"]["motif_count"][idx].item(),
                "chain_motif_count": graph_dict["rerank_aux"]["chain_motif_count"][idx].item(),
                "bridge_motif_count": graph_dict["rerank_aux"]["bridge_motif_count"][idx].item(),
                "shared_motif_count": graph_dict["rerank_aux"]["shared_motif_count"][idx].item(),
                "motif_support_max": support_aux["support_max"][idx].item(),
                "motif_support_mean": support_aux["support_mean"][idx].item(),
                "motif_support_topk_mean": support_aux["support_topk_mean"][idx].item(),
                "q_head_sim": graph_dict["rerank_aux"]["q_head_sim"][idx].item(),
                "q_rel_sim": graph_dict["rerank_aux"]["q_rel_sim"][idx].item(),
                "q_tail_sim": graph_dict["rerank_aux"]["q_tail_sim"][idx].item(),
                "q_triple_sim": graph_dict["rerank_aux"]["q_triple_sim"][idx].item(),
                "head_lexical_overlap": graph_dict["rerank_aux"]["head_lexical_overlap"][idx].item(),
                "rel_lexical_overlap": graph_dict["rerank_aux"]["rel_lexical_overlap"][idx].item(),
                "tail_lexical_overlap": graph_dict["rerank_aux"]["tail_lexical_overlap"][idx].item(),
                "triple_lexical_overlap": graph_dict["rerank_aux"]["triple_lexical_overlap"][idx].item(),
                "head_topic_hit": graph_dict["rerank_aux"]["head_topic_hit"][idx].item(),
                "tail_topic_hit": graph_dict["rerank_aux"]["tail_topic_hit"][idx].item(),
                "topic_hit": graph_dict["rerank_aux"]["any_topic_hit"][idx].item(),
                "head_struct_signal": graph_dict["rerank_aux"]["head_struct_signal"][idx].item(),
                "tail_struct_signal": graph_dict["rerank_aux"]["tail_struct_signal"][idx].item(),
                "dde_signal": graph_dict["rerank_aux"]["dde_signal"][idx].item(),
                "chain_in_degree": graph_dict["rerank_aux"]["chain_in_degree"][idx].item(),
                "chain_out_degree": graph_dict["rerank_aux"]["chain_out_degree"][idx].item(),
                "shared_degree": graph_dict["rerank_aux"]["shared_degree"][idx].item(),
                "bridge_candidate_flag": graph_dict["rerank_aux"]["bridge_candidate_flag"][idx].item(),
            }

        return reranked_ids, rerank_detail_dict, final_candidate_scores

    @torch.no_grad()
    def rerank_sample(self, model, raw_sample, device, output_k):
        graph_dict = self.collect_graph_features(model, raw_sample, device)
        return self.rerank_from_graph(graph_dict, output_k)


def get_default_rerank_path(checkpoint_path):
    return os.path.join(os.path.dirname(checkpoint_path), "graph_consistency_reranker.pth")
