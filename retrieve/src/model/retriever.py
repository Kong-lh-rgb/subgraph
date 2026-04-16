import torch
import torch.nn as nn

from torch_geometric.nn import MessagePassing

class PEConv(MessagePassing):
    def __init__(self):
        super().__init__(aggr='mean')

    def forward(self, edge_index, x):
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        return x_j

class DDE(nn.Module):
    def __init__(
        self,
        num_rounds,
        num_reverse_rounds
    ):
        super().__init__()
        
        self.layers = nn.ModuleList()
        for _ in range(num_rounds):
            self.layers.append(PEConv())
        
        self.reverse_layers = nn.ModuleList()
        for _ in range(num_reverse_rounds):
            self.reverse_layers.append(PEConv())
    
    def forward(
        self,
        topic_entity_one_hot,
        edge_index,
        reverse_edge_index
    ):
        result_list = []
        
        h_pe = topic_entity_one_hot
        for layer in self.layers:
            h_pe = layer(edge_index, h_pe)
            result_list.append(h_pe)
        
        h_pe_rev = topic_entity_one_hot
        for layer in self.reverse_layers:
            h_pe_rev = layer(reverse_edge_index, h_pe_rev)
            result_list.append(h_pe_rev)
        
        return result_list

class Retriever(nn.Module):
    def __init__(
        self,
        emb_size,
        topic_pe,
        DDE_kwargs
    ):
        super().__init__()
        
        self.non_text_entity_emb = nn.Embedding(1, emb_size)
        self.topic_pe = topic_pe
        self.dde = DDE(**DDE_kwargs)
        
        pred_in_size = 4 * emb_size
        if topic_pe:
            pred_in_size += 2 * 2
        pred_in_size += 2 * 2 * (DDE_kwargs['num_rounds'] + DDE_kwargs['num_reverse_rounds'])

        self.pred = nn.Sequential(
            nn.Linear(pred_in_size, emb_size),
            nn.ReLU(),
            nn.Linear(emb_size, 1)
        )

    def encode_entities(
        self,
        h_id_tensor,
        t_id_tensor,
        entity_embs,
        num_non_text_entities,
        topic_entity_one_hot
    ):
        device = entity_embs.device

        semantic_entity_embs = torch.cat(
            [
                entity_embs,
                self.non_text_entity_emb(
                    torch.LongTensor([0]).to(device)).expand(num_non_text_entities, -1)
            ],
            dim=0
        )

        edge_index = torch.stack([
            h_id_tensor,
            t_id_tensor
        ], dim=0)
        reverse_edge_index = torch.stack([
            t_id_tensor,
            h_id_tensor
        ], dim=0)
        dde_list = self.dde(topic_entity_one_hot, edge_index, reverse_edge_index)

        structural_feature_list = []
        if self.topic_pe:
            structural_feature_list.append(topic_entity_one_hot)
        structural_feature_list.extend(dde_list)

        if len(structural_feature_list) == 0:
            structural_entity_embs = semantic_entity_embs.new_zeros(
                semantic_entity_embs.shape[0], 0)
        else:
            structural_entity_embs = torch.cat(structural_feature_list, dim=1)

        full_entity_embs = torch.cat(
            [semantic_entity_embs, structural_entity_embs], dim=1)

        aux_dict = {
            'semantic_entity_embs': semantic_entity_embs,
            'structural_entity_embs': structural_entity_embs,
            'full_entity_embs': full_entity_embs,
            'topic_entity_one_hot': topic_entity_one_hot,
            'dde_list': dde_list,
        }

        return full_entity_embs, aux_dict

    def build_triple_repr(
        self,
        h_id_tensor,
        r_id_tensor,
        t_id_tensor,
        q_emb,
        entity_embs,
        num_non_text_entities,
        relation_embs,
        topic_entity_one_hot
    ):
        full_entity_embs, aux_dict = self.encode_entities(
            h_id_tensor,
            t_id_tensor,
            entity_embs,
            num_non_text_entities,
            topic_entity_one_hot)

        relation_triple_embs = relation_embs[r_id_tensor]
        triple_repr = torch.cat([
            q_emb.expand(len(relation_triple_embs), -1),
            full_entity_embs[h_id_tensor],
            relation_triple_embs,
            full_entity_embs[t_id_tensor]
        ], dim=1)

        aux_dict.update({
            'q_emb': q_emb,
            'relation_triple_embs': relation_triple_embs,
            'head_entity_repr': full_entity_embs[h_id_tensor],
            'tail_entity_repr': full_entity_embs[t_id_tensor],
            'h_id_tensor': h_id_tensor,
            'r_id_tensor': r_id_tensor,
            't_id_tensor': t_id_tensor,
        })

        return triple_repr, aux_dict

    def forward(
        self,
        h_id_tensor,
        r_id_tensor,
        t_id_tensor,
        q_emb,
        entity_embs,
        num_non_text_entities,
        relation_embs,
        topic_entity_one_hot,
        return_aux=False
    ):
        h_triple, aux_dict = self.build_triple_repr(
            h_id_tensor,
            r_id_tensor,
            t_id_tensor,
            q_emb,
            entity_embs,
            num_non_text_entities,
            relation_embs,
            topic_entity_one_hot)

        pred_logits = self.pred(h_triple)
        if return_aux:
            return pred_logits, aux_dict
        return pred_logits
