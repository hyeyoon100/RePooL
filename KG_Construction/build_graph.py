import torch
from typing import Dict, List, Tuple, Optional
from torch_geometric.data import Data

from data_structures import SubwordBatch, BipartiteGraph, RePooLConfig
from KG_Construction.embeddings import RePooLEmbeddings
from KG_Construction.prefiltering import (
    TokenPrefilter,
    create_token_prefilter_labels,
    apply_token_mask
)


# ============================================================================
# Main Graph Construction
# ============================================================================

def build_dual_view_graph(
    batch: SubwordBatch,
    embeddings: RePooLEmbeddings,
    prefilter: TokenPrefilter,
    config: RePooLConfig,
    training: bool = True,
) -> Tuple[BipartiteGraph, Optional[torch.Tensor]]:

    device = next(embeddings.parameters()).device
    
    # -------------------------------------------------------------------------
    # 1. Token Embedding (contextualized)
    # -------------------------------------------------------------------------
    token_embeds, valid_mask = embeddings.get_token_embeddings(batch)

    # -------------------------------------------------------------------------
    # 2. Token Prefiltering (Top-K selection)
    # -------------------------------------------------------------------------
    if training:
        gold_labels = create_token_prefilter_labels(batch, device)
    else:
        gold_labels = None
    
    scores, keep_mask, keep_indices, prefilter_loss = prefilter(
        token_embeds, valid_mask, gold_labels
    )
 
    # -------------------------------------------------------------------------
    # 3. Apply mask → Flat embeddings
    # -------------------------------------------------------------------------
    flat_token_embeds, batch_assign, sample_lengths = apply_token_mask(
        token_embeds, keep_mask, keep_indices
    )

    # -------------------------------------------------------------------------
    # 4. Relation Embedding 
    # -------------------------------------------------------------------------
    relation_embeds = embeddings.get_relation_embeddings()  # [N_rel, D]
    relation_embeds = relation_embeds.to(device)
    N_rel = relation_embeds.shape[0]
    
    # -------------------------------------------------------------------------
    # 5. Edge Type Embedding
    # -------------------------------------------------------------------------
    edge_type_ids = torch.tensor([0, 1, 2], device=device)  # subject_of, object_of, compound_with
    edge_type_embeds = embeddings.get_edge_embeddings(edge_type_ids)  # [3, D]
    edge_type_embeds = edge_type_embeds.to(device)
    # -------------------------------------------------------------------------
    # 6. Compute token positions (for compound_with edges)
    # -------------------------------------------------------------------------
    token_positions = compute_token_positions(keep_indices, device)

    # -------------------------------------------------------------------------
    # 7. Build Bipartite Graph
    # -------------------------------------------------------------------------
    graph = build_bipartite_graph(
        token_embeds=flat_token_embeds,
        relation_embeds=relation_embeds,
        edge_type_embeds=edge_type_embeds,
        batch_assign=batch_assign,
        token_positions=token_positions,
        sample_lengths=sample_lengths,
        config=config,
        device=device,
    )
    
    return graph, prefilter_loss


# ============================================================================
# Bipartite Graph Construction
# ============================================================================

def build_bipartite_graph(
    token_embeds: torch.Tensor,      # [N_token, D]
    relation_embeds: torch.Tensor,   # [N_rel, D]
    edge_type_embeds: torch.Tensor,  # [3, D] (subject_of, object_of, compound_with)
    batch_assign: torch.Tensor,      # [N_token] - batch index
    token_positions: torch.Tensor,   # [N_token] - position in original sequence
    sample_lengths: List[int],       # [B] - number of tokens per sample
    config: RePooLConfig,
    device: torch.device,
) -> BipartiteGraph:

    N_token = token_embeds.shape[0]
    N_rel = relation_embeds.shape[0]
    D = token_embeds.shape[1]
    
    # -------------------------------------------------------------------------
    # Node Construction: [Tokens; Relations]
    # -------------------------------------------------------------------------
    x = torch.cat([token_embeds, relation_embeds], dim=0)  # [N_token + N_rel, D]
    
    node_type = torch.cat([
        torch.zeros(N_token, dtype=torch.long, device=device),  # 0: token
        torch.ones(N_rel, dtype=torch.long, device=device),     # 1: relation
    ])  # [N_token + N_rel]
    
    # -------------------------------------------------------------------------
    # Node ID Mapping
    # -------------------------------------------------------------------------
    # Token node IDs: [0, N_token)
    token_node_ids = torch.arange(N_token, dtype=torch.long, device=device)
    
    # Relation node IDs: [N_token, N_token + N_rel)
    relation_node_ids = torch.arange(N_rel, dtype=torch.long, device=device) + N_token
    
    # -------------------------------------------------------------------------
    # Edge Construction
    # -------------------------------------------------------------------------
    edge_index_list = []
    edge_type_list = []
    edge_attr_list = []
    
    # (1) Token → Relation edges (subject_of, object_of)
    if N_token > 0 and N_rel > 0:
        # Fully connected bipartite: every token connects to every relation
        token_ids = token_node_ids.unsqueeze(1).expand(-1, N_rel).reshape(-1)  # [N_token * N_rel]
        rel_ids = relation_node_ids.unsqueeze(0).expand(N_token, -1).reshape(-1)  # [N_token * N_rel]
        
        # subject_of edges
        edge_index_subj = torch.stack([token_ids, rel_ids], dim=0)  # [2, N_token * N_rel]
        edge_type_subj = torch.zeros(N_token * N_rel, dtype=torch.long, device=device)
        edge_attr_subj = edge_type_embeds[0].unsqueeze(0).expand(N_token * N_rel, -1)  # [N_token * N_rel, D]
        
        # object_of edges
        edge_index_obj = torch.stack([token_ids, rel_ids], dim=0)  # Same structure
        edge_type_obj = torch.ones(N_token * N_rel, dtype=torch.long, device=device)
        edge_attr_obj = edge_type_embeds[1].unsqueeze(0).expand(N_token * N_rel, -1)
        
        edge_index_list.extend([edge_index_subj, edge_index_obj])
        edge_type_list.extend([edge_type_subj, edge_type_obj])
        edge_attr_list.extend([edge_attr_subj, edge_attr_obj])
    
    # (2) Token → Token edges (compound_with, consecutive only)
    if N_token >= 2:
        compound_edges = build_compound_with_edges(
            batch_assign, token_positions, token_node_ids, device
        )
        
        if compound_edges is not None:
            edge_index_comp, num_comp = compound_edges
            edge_type_comp = torch.full((num_comp,), 2, dtype=torch.long, device=device)
            edge_attr_comp = edge_type_embeds[2].unsqueeze(0).expand(num_comp, -1)
            
            edge_index_list.append(edge_index_comp)
            edge_type_list.append(edge_type_comp)
            edge_attr_list.append(edge_attr_comp)
    
    # -------------------------------------------------------------------------
    # Concatenate Edges
    # -------------------------------------------------------------------------
    if len(edge_index_list) > 0:
        edge_index = torch.cat(edge_index_list, dim=1)
        edge_type = torch.cat(edge_type_list, dim=0)
        edge_attr = torch.cat(edge_attr_list, dim=0)
    else:
        edge_index = torch.empty(2, 0, dtype=torch.long, device=device)
        edge_type = torch.empty(0, dtype=torch.long, device=device)
        edge_attr = torch.empty(0, D, dtype=token_embeds.dtype, device=device)
    
    # -------------------------------------------------------------------------
    # Construct BipartiteGraph
    # -------------------------------------------------------------------------
    graph = BipartiteGraph(
        x=x,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_attr=edge_attr,
        node_type=node_type,
    )
    
    # Masks
    graph.token_mask = (node_type == 0)
    graph.relation_mask = (node_type == 1)
    
    # Mappings
    graph.token_flat_to_gid = token_node_ids  # [N_token]
    graph.relation_id_to_gid = relation_node_ids  # [N_rel]
    
    # Reverse mappings
    graph.token_gid_to_flat = create_reverse_mapping(
        node_type, 0, N_token, device
    )
    graph.relation_gid_to_id = create_reverse_mapping(
        node_type, 1, N_rel, device
    )
    
    # Batch metadata
    graph.batch_index = batch_assign  # [N_token]
    graph.token_positions = token_positions  # [N_token]
    graph.lengths = torch.tensor(sample_lengths, dtype=torch.long, device=device)
    graph.offsets = torch.cat([
        torch.tensor([0], device=device),
        torch.tensor(sample_lengths, device=device).cumsum(0)[:-1]
    ])
    
    return graph


# ============================================================================
# Helper Functions
# ============================================================================

def build_compound_with_edges(
    batch_assign: torch.Tensor,     # [N_token]
    token_positions: torch.Tensor,  # [N_token]
    token_node_ids: torch.Tensor,   # [N_token]
    device: torch.device,
) -> Optional[Tuple[torch.Tensor, int]]:
    N_token = batch_assign.shape[0]
    
    if N_token < 2:
        return None
    
    # Sort by (batch_idx, position)
    max_pos = token_positions.max().item() + 2 if token_positions.numel() > 0 else 1024
    sort_key = batch_assign * max_pos + token_positions
    sort_order = torch.argsort(sort_key, stable=True)
    
    # Sorted arrays
    batch_sorted = batch_assign[sort_order]
    pos_sorted = token_positions[sort_order]
    ids_sorted = token_node_ids[sort_order]
    
    # Find consecutive pairs
    same_batch = (batch_sorted[1:] == batch_sorted[:-1])
    consecutive_pos = (pos_sorted[1:] - pos_sorted[:-1]) == 1
    valid = same_batch & consecutive_pos
    
    if not valid.any():
        return None
    
    # Build edges
    src_nodes = ids_sorted[:-1][valid]
    dst_nodes = ids_sorted[1:][valid]
    edge_index = torch.stack([src_nodes, dst_nodes], dim=0)  # [2, E]
    
    return edge_index, valid.sum().item()


def compute_token_positions(
    keep_indices: List[torch.Tensor],  # [B] list of selected indices
    device: torch.device,
) -> torch.Tensor:

    positions = []
    for indices in keep_indices:
        positions.append(indices)
    
    if len(positions) > 0:
        return torch.cat(positions, dim=0).to(device)
    else:
        return torch.empty(0, dtype=torch.long, device=device)


def create_reverse_mapping(
    node_type: torch.Tensor,  # [N_nodes]
    target_type: int,         # 0 or 1
    num_targets: int,         # N_token or N_rel _ 해당 타입의 노드 개수
    device: torch.device,
) -> torch.Tensor:

    N_nodes = node_type.shape[0]
    mapping = torch.full((N_nodes,), -1, dtype=torch.long, device=device)
    
    mask = (node_type == target_type)
    indices = torch.arange(num_targets, dtype=torch.long, device=device)
    mapping[mask] = indices
    
    return mapping