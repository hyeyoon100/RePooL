import torch
from typing import List, Tuple, Optional, Dict
from data_structures import BipartiteGraph, TokenTriple, SpanTriple
from KG_Construction.embeddings import EdgeTypeEmbedding


# ============================================================================
# Token-Level Triple Extraction
# ============================================================================

def extract_token_triples(
    graph: BipartiteGraph,
) -> Tuple[List[TokenTriple], torch.Tensor]:

    device = graph.x.device
    edge_index = graph.edge_index  # [2, E]
    edge_type = graph.edge_type    # [E]
    node_type = graph.node_type    # [N_nodes]
    
    E = edge_index.shape[1]
    
    # Edge type IDs
    SUBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['subject_of']      # 0
    OBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['object_of']        # 1
    COMPOUND_WITH = EdgeTypeEmbedding.EDGE_TYPES['compound_with']  # 2
    
    # -------------------------------------------------------------------------
    # Edge filtering masks
    # -------------------------------------------------------------------------
    src = edge_index[0]  # [E]
    dst = edge_index[1]  # [E]
    
    # Node type checks
    is_token_src = (node_type[src] == 0)
    is_relation_dst = (node_type[dst] == 1)
    is_token_dst = (node_type[dst] == 0)
    
    # Triple type masks
    is_subject = (edge_type == SUBJECT_OF) & is_token_src & is_relation_dst
    is_object = (edge_type == OBJECT_OF) & is_token_src & is_relation_dst
    is_compound = (edge_type == COMPOUND_WITH) & is_token_src & is_token_dst
    
    # -------------------------------------------------------------------------
    # Extract triples
    # -------------------------------------------------------------------------
    triples = []
    edge_indices = []
    
    def _extract_triples(mask: torch.Tensor, edge_type_id: int):
        if not mask.any():
            return
        
        # Indices of valid edges
        valid_idx = torch.nonzero(mask, as_tuple=False).view(-1)  # [N_valid]
        
        # Extract head, tail node IDs
        heads = src[valid_idx].tolist()
        tails = dst[valid_idx].tolist()
        
        # Create TokenTriple objects
        for i, (h, t) in enumerate(zip(heads, tails)):
            triple = TokenTriple(
                head=h,           # token/token node global ID
                relation=edge_type_id,  # edge type ID
                tail=t,           # relation/token node global ID
                score=0.0         # Will be computed later
            )
            triples.append(triple)
            edge_indices.append(valid_idx[i].item())
    
    # Extract each type
    _extract_triples(is_subject, SUBJECT_OF)
    _extract_triples(is_object, OBJECT_OF)
    _extract_triples(is_compound, COMPOUND_WITH)
    
    # Convert to tensor
    edge_indices_tensor = torch.tensor(edge_indices, dtype=torch.long, device=device)
    
    return triples, edge_indices_tensor


# ============================================================================
# Span-Level Triple Extraction 
# ============================================================================

def extract_span_triples(
    graph: BipartiteGraph,
) -> Tuple[List[SpanTriple], torch.Tensor]:
    
    SUBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['subject_of']      # 0
    OBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['object_of']        # 1
    
    TOKEN = 0
    RELATION = 1
    SPAN = 2
    
    triples = []
    edge_refs = []  # Track which edges each triple uses
    
    # Build adjacency: entity -> [(relation_id, edge_type, edge_idx)]
    entity_to_relations: Dict[int, List[Tuple[int, int, int]]] = {}
    
    for edge_idx in range(graph.edge_index.shape[1]):
        src = graph.edge_index[0, edge_idx].item()
        dst = graph.edge_index[1, edge_idx].item()
        edge_type = graph.edge_type[edge_idx].item()
        
        src_type = graph.node_type[src].item()
        dst_type = graph.node_type[dst].item()
        
        # Entity → Relation edges
        if edge_type in (SUBJECT_OF, OBJECT_OF):
            if src_type in (TOKEN, SPAN) and dst_type == RELATION:
                if src not in entity_to_relations:
                    entity_to_relations[src] = []
                entity_to_relations[src].append((dst, edge_type, edge_idx))
    
    # Generate triples: (head_entity, relation, tail_entity)
    for head_id, head_rels in entity_to_relations.items():
        # Group by relation
        rel_groups: Dict[int, List[Tuple[int, int]]] = {}  # rel_id -> [(edge_type, edge_idx)]
        
        for rel_id, edge_type, edge_idx in head_rels:
            if rel_id not in rel_groups:
                rel_groups[rel_id] = []
            rel_groups[rel_id].append((edge_type, edge_idx))
        
        # For each relation, find head/tail pairs
        for rel_id, edges in rel_groups.items():
            has_subject = any(et == SUBJECT_OF for et, _ in edges)
            has_object = any(et == OBJECT_OF for et, _ in edges)
            
            if not (has_subject and has_object):
                continue
            
            # Find tail entities (entities with object_of to this relation)
            for tail_id, tail_rels in entity_to_relations.items():
                if tail_id == head_id:
                    continue
                
                # Check if tail connects to same relation with object_of
                tail_to_rel = [(rid, et, eidx) for rid, et, eidx in tail_rels 
                              if rid == rel_id and et == OBJECT_OF]
                
                if tail_to_rel:
                    # Create triple
                    triple = SpanTriple(
                        head=head_id,
                        relation=rel_id,
                        tail=tail_id,
                        score=0.0,
                    )
                    triples.append(triple)
                    
                    # Track edges: subject_of edge + object_of edge
                    subj_edges = [eidx for et, eidx in edges if et == SUBJECT_OF]
                    obj_edges = [eidx for _, _, eidx in tail_to_rel]
                    edge_refs.append((subj_edges[0] if subj_edges else -1,
                                    obj_edges[0] if obj_edges else -1))
    
    return triples, edge_refs

# ============================================================================
# Helper Functions
# ============================================================================

def get_triple_node_embeddings(
    triples: List[TokenTriple],
    graph: BipartiteGraph,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Triple의 head, relation, tail 노드 embedding 추출.
    
    Args:
        triples: List[TokenTriple]
        graph: BipartiteGraph
    
    Returns:
        head_embeds: [N_triples, D]
        relation_embeds: [N_triples, D] (edge type embeddings)
        tail_embeds: [N_triples, D]
    """
    if len(triples) == 0:
        D = graph.x.shape[1]
        device = graph.x.device
        empty = torch.empty(0, D, device=device)
        return empty, empty, empty
    
    device = graph.x.device
    
    # Extract node IDs
    head_ids = torch.tensor([t.head for t in triples], dtype=torch.long, device=device)
    tail_ids = torch.tensor([t.tail for t in triples], dtype=torch.long, device=device)
    edge_type_ids = torch.tensor([t.relation for t in triples], dtype=torch.long, device=device)
    
    # Get embeddings
    head_embeds = graph.x[head_ids]  # [N_triples, D]
    tail_embeds = graph.x[tail_ids]  # [N_triples, D]
    
    # Edge type embeddings (from graph.edge_attr or separate module)
    if hasattr(graph, 'edge_attr') and graph.edge_attr is not None:
        # Use precomputed edge embeddings (need to match edge_type_ids)
        # For now, we'll use a simpler approach
        relation_embeds = graph.edge_attr[:3][edge_type_ids]  # [N_triples, D]
    else:
        # Fallback: zeros (should not happen in practice)
        relation_embeds = torch.zeros_like(head_embeds)
    
    return head_embeds, relation_embeds, tail_embeds


def filter_triples_by_edge_type(
    triples: List[TokenTriple],
    edge_type: int,
) -> List[TokenTriple]:
    """
    특정 edge type의 triples만 필터링.
    
    Args:
        triples: List[TokenTriple]
        edge_type: 0=subject_of, 1=object_of, 2=compound_with
    
    Returns:
        filtered_triples: List[TokenTriple]
    """
    return [t for t in triples if t.relation == edge_type]


def group_triples_by_relation(
    triples: List[TokenTriple],
) -> Dict[int, List[TokenTriple]]:
    """
    Relation node ID로 triples 그룹화.
    
    Args:
        triples: List[TokenTriple] (subject_of or object_of only)
    
    Returns:
        grouped: Dict[rel_node_id → List[TokenTriple]]
    """
    grouped = {}
    for triple in triples:
        # triple.tail은 relation node ID (subject_of/object_of인 경우)
        rel_id = triple.tail
        if rel_id not in grouped:
            grouped[rel_id] = []
        grouped[rel_id].append(triple)
    return grouped


def validate_token_triples(
    triples: List[TokenTriple],
    graph: BipartiteGraph,
) -> bool:
    """
    Triple 유효성 검증 (디버깅용).
    
    Checks:
    - Head/tail node IDs are valid
    - Node types match triple type
    - Edge types are valid
    """
    N_nodes = graph.x.shape[0]
    node_type = graph.node_type
    
    for triple in triples:
        # Node ID bounds check
        if triple.head >= N_nodes or triple.tail >= N_nodes:
            return False
        
        # Type consistency check
        if triple.relation == EdgeTypeEmbedding.get_edge_type_id('subject_of'):
            # head: token, tail: relation
            if node_type[triple.head] != 0 or node_type[triple.tail] != 1:
                return False
        
        elif triple.relation == EdgeTypeEmbedding.get_edge_type_id('object_of'):
            # head: token, tail: relation
            if node_type[triple.head] != 0 or node_type[triple.tail] != 1:
                return False
        
        elif triple.relation == EdgeTypeEmbedding.get_edge_type_id('compound_with'):
            # head: token, tail: token
            if node_type[triple.head] != 0 or node_type[triple.tail] != 0:
                return False
        
        else:
            # Invalid edge type
            return False
    
    return True