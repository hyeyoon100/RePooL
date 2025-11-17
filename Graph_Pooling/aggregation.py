import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Union
from data_structures import BipartiteGraph, TokenTriple, SpanTriple


# ============================================================================
# Entity (Token/Span) Embedding Updater
# ============================================================================

class EntityEmbeddingUpdater(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        alpha: float = 0.1,          # Residual weight
        tau: float = 1.0,            # Temperature for softmax
        detach_scores: bool = True,  # Detach scores from gradient
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.alpha = alpha
        self.tau = tau
        self.detach_scores = detach_scores
        
        # Transformation layer
        self.linear = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(
        self,
        graph: BipartiteGraph,
        filtered_triples: List[Union[TokenTriple, SpanTriple]],
        triple_embeds: torch.Tensor,  # [K_top, D] - Top-K만
        scores: torch.Tensor,         # [K_top] - Top-K scores
    ) -> BipartiteGraph:

        if len(filtered_triples) == 0:
            return graph
        
        device = graph.x.device
        N_nodes = graph.x.shape[0]
        D = self.hidden_dim
        
        # Node types
        TOKEN = 0
        SPAN = 2
        
        # -------------------------------------------------------------------------
        # 1. Build neighbor map: node_id -> list of triple indices
        # -------------------------------------------------------------------------
        neighbors: List[List[int]] = [[] for _ in range(N_nodes)]
        
        for tri_idx, triple in enumerate(filtered_triples):
            head_gid = triple.head
            tail_gid = triple.tail
            
            # Head node (entity)
            if 0 <= head_gid < N_nodes:
                node_type = graph.node_type[head_gid].item()
                if node_type in (TOKEN, SPAN):
                    neighbors[head_gid].append(tri_idx)
            
            # Tail node (entity, if span-level or compound_with)
            if 0 <= tail_gid < N_nodes:
                node_type = graph.node_type[tail_gid].item()
                if node_type in (TOKEN, SPAN):
                    neighbors[tail_gid].append(tri_idx)
        
        # -------------------------------------------------------------------------
        # 2. Update each entity node
        # -------------------------------------------------------------------------
        updated_embeds = graph.x.clone()
        
        for node_id in range(N_nodes):
            # Skip non-entity nodes
            node_type = graph.node_type[node_id].item()
            if node_type not in (TOKEN, SPAN):
                continue
            
            # Get neighbor triple indices
            tri_indices = neighbors[node_id]
            if len(tri_indices) == 0:
                continue
            
            # Gather scores and embeddings
            tri_idx_tensor = torch.tensor(tri_indices, device=device, dtype=torch.long)
            neighbor_scores = scores[tri_idx_tensor]  # [m]
            neighbor_embeds = triple_embeds[tri_idx_tensor]  # [m, D]
            
            # Detach scores if needed (prevent gradient flow)
            if self.detach_scores:
                neighbor_scores = neighbor_scores.detach()
            
            # Softmax weights with temperature
            weights = F.softmax(neighbor_scores / self.tau, dim=0)  # [m]
            
            # Weighted sum
            message = torch.sum(weights.unsqueeze(-1) * neighbor_embeds, dim=0)  # [D]
            
            # Safety: handle NaN
            message = torch.nan_to_num(message, nan=0.0)
            
            # L2 normalize message (논문에는 없지만 안정성 위해)
            if message.norm() > 1e-6:
                message = F.normalize(message, p=2, dim=-1)
            
            # Residual update: v' = v + α * Linear(message)
            transformed = self.linear(message)
            updated_embeds[node_id] = graph.x[node_id] + self.alpha * transformed
        
        # Update graph
        graph.x = updated_embeds
        
        return graph


# ============================================================================
# Relation Embedding Updater
# ============================================================================

class RelationEmbeddingUpdater(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, graph: BipartiteGraph) -> BipartiteGraph:
        RELATION = 1
        
        # Find relation nodes
        rel_mask = (graph.node_type == RELATION)
        
        if rel_mask.any():
            rel_embeds = graph.x[rel_mask]  # [N_rel, D]
            
            # Self-transformation
            transformed = self.linear(rel_embeds)
            
            # Residual update
            updated = rel_embeds + transformed
            
            # Update in graph
            graph.x = graph.x.clone()  # Make writable
            graph.x[rel_mask] = updated
        
        return graph


# ============================================================================
# Combined Aggregation Module
# ============================================================================

class ValidityAwareAggregation(nn.Module):   
    def __init__(
        self,
        config,  # RePooLConfig
        level: str = "token",  # "token" or "span"
    ):
        super().__init__()
        self.level = level
        
        # Entity updater (with validity-aware aggregation)
        self.entity_updater = EntityEmbeddingUpdater(
            hidden_dim=config.hidden_dim,
            alpha=config.aggregation_alpha,      # e.g., 0.1
            tau=config.aggregation_tau,          # e.g., 1.0
            detach_scores=config.aggregation_detach_scores,  # True
        )
        
        # Relation updater (simple self-transform)
        self.relation_updater = RelationEmbeddingUpdater(
            hidden_dim=config.hidden_dim,
        )
    
    def forward(
        self,
        graph: BipartiteGraph,
        filtered_triples: List[Union[TokenTriple, SpanTriple]],
        triple_embeds: torch.Tensor,
        scores: torch.Tensor,
    ) -> BipartiteGraph:
        # 1. Update entity nodes (validity-aware)
        graph = self.entity_updater(graph, filtered_triples, triple_embeds, scores)
        
        # 2. Update relation nodes (self-transform)
        graph = self.relation_updater(graph)
        
        return graph


# ============================================================================
# Helper Functions
# ============================================================================

def update_entity_nodes(
    graph: BipartiteGraph,
    filtered_triples: List[Union[TokenTriple, SpanTriple]],
    triple_embeds: torch.Tensor,
    scores: torch.Tensor,
    config,
) -> BipartiteGraph:
    updater = EntityEmbeddingUpdater(
        hidden_dim=config.hidden_dim,
        alpha=config.aggregation_alpha,
        tau=config.aggregation_tau,
        detach_scores=config.aggregation_detach_scores,
    ).to(graph.x.device)
    
    return updater(graph, filtered_triples, triple_embeds, scores)


def update_relation_nodes(graph: BipartiteGraph, config) -> BipartiteGraph:
    updater = RelationEmbeddingUpdater(
        hidden_dim=config.hidden_dim,
    ).to(graph.x.device)
    
    return updater(graph)