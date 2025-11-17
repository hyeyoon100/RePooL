import torch
import torch.nn as nn
from typing import List, Tuple, Optional
from data_structures import TokenTriple, SpanTriple, BipartiteGraph, RePooLConfig
from KG_Construction.embeddings import EdgeTypeEmbedding


# ============================================================================
# Triple Encoder Module
# ============================================================================

class TripleEncoder(nn.Module):
    def __init__(self, config: RePooLConfig, edge_type_embeds: Optional[torch.Tensor] = None):
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_dim
        
        # Special token embeddings
        self.cls_embedding = nn.Parameter(torch.randn(1, config.hidden_dim))
        
        # Segment embeddings (to distinguish HEAD/REL/TAIL)
        self.segment_embeddings = nn.Embedding(4, config.hidden_dim)
        # 0: [CLS], 1: [HEAD], 2: [REL], 3: [TAIL]

        self.register_buffer(
            'segment_ids',
            torch.tensor([0, 1, 2, 3], dtype=torch.long)
        )
        
        # Layer normalization
        self.layernorm = nn.LayerNorm(config.hidden_dim)
        
        # Self-attention
        self.attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True,
        )
        
        # Initialize
        nn.init.normal_(self.cls_embedding, std=0.02)
        nn.init.normal_(self.segment_embeddings.weight, std=0.02)

        # Edge type embeddings (초기화 시 전달되면 바로 설정)
        if edge_type_embeds is not None:
            self.attach_edge_embeddings(edge_type_embeds)
        else:
            self.edge_type_embeddings = None
    
    def attach_edge_embeddings(
        self,
        edge_type_embeds: torch.Tensor,  # [3, D]
    ):
        device = next(self.parameters()).device
        edge_type_embeds = edge_type_embeds.to(device)
        # Register as buffer (not trainable, but saved with model)
        self.register_buffer('edge_type_embeddings_cache', edge_type_embeds)
        
        # Create frozen embedding layer
        self.edge_type_embeddings = nn.Embedding.from_pretrained(
            edge_type_embeds,
            freeze=True,
        )
        self.edge_type_embeddings = self.edge_type_embeddings.to(device)

    
    def forward(
        self,
        head_embeds: torch.Tensor,  # [N_triples, D]
        rel_embeds: torch.Tensor,   # [N_triples, D]
        tail_embeds: torch.Tensor,  # [N_triples, D]
    ) -> torch.Tensor:

        N = head_embeds.shape[0]
        device = head_embeds.device
        
        if N == 0:
            return torch.empty(0, self.hidden_dim, device=device)
        
        # -------------------------------------------------------------------------
        # 1. Construct sequence: [CLS, HEAD, REL, TAIL]
        # -------------------------------------------------------------------------
        cls_tokens = self.cls_embedding.expand(N, -1)  # [N, D]
        
        sequence = torch.stack([
            cls_tokens,   # [N, D]
            head_embeds,  # [N, D]
            rel_embeds,   # [N, D]
            tail_embeds,  # [N, D]
        ], dim=1)  # [N, 4, D]
        
        # -------------------------------------------------------------------------
        # 2. Add segment embeddings
        # -------------------------------------------------------------------------
        segment_ids = self.segment_ids.unsqueeze(0).expand(N, -1)  # [N, 4]
        segment_embeds = self.segment_embeddings(segment_ids)
        sequence = sequence + segment_embeds  # [N, 4, D]
        
        # -------------------------------------------------------------------------
        # 3. Layer normalization
        # -------------------------------------------------------------------------
        sequence = self.layernorm(sequence)  # [N, 4, D]
        
        # -------------------------------------------------------------------------
        # 4. Self-attention
        # -------------------------------------------------------------------------
        attn_output, _ = self.attention(
            query=sequence,
            key=sequence,
            value=sequence,
            need_weights=False,
        )  # [N, 4, D]
        
        # -------------------------------------------------------------------------
        # 5. Extract [CLS] token as triple embedding
        # -------------------------------------------------------------------------
        triple_embeds = attn_output[:, 0, :]  # [N, D]
        
        return triple_embeds


# ============================================================================
# Token-Level Triple Encoding
# ============================================================================
def encode_token_triples(
    triples: List[TokenTriple],
    graph: BipartiteGraph,
    encoder: TripleEncoder,
) -> torch.Tensor:

    if len(triples) == 0:
        D = graph.x.shape[1]
        device = graph.x.device
        return torch.empty(0, D, device=device)
    
    device = graph.x.device
    N_triples = len(triples)
    D = graph.x.shape[1]
    
    # Extract node IDs
    head_ids = torch.tensor([t.head for t in triples], dtype=torch.long, device=device)
    tail_ids = torch.tensor([t.tail for t in triples], dtype=torch.long, device=device)
    edge_type_ids = torch.tensor([t.relation for t in triples], dtype=torch.long, device=device)
    
    # -------------------------------------------------------------------------
    # Get head embeddings 
    # -------------------------------------------------------------------------
    head_embeds = graph.x[head_ids]  # [N_triples, D]
    
    # -------------------------------------------------------------------------
    # Get edge type embeddings
    # -------------------------------------------------------------------------
    if not hasattr(encoder, 'edge_type_embeddings'):
        raise RuntimeError(
            "Edge type embeddings not found in encoder. "
        )
    encoder = encoder.to(device)
    edge_embeds = encoder.edge_type_embeddings(edge_type_ids)
    
    # -------------------------------------------------------------------------
    # Get tail embeddings (relation or token nodes depending on edge type)
    # -------------------------------------------------------------------------
    tail_embeds = torch.zeros(N_triples, D, device=device)
    
    SUBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['subject_of']      # 0
    OBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['object_of']        # 1
    COMPOUND_WITH = EdgeTypeEmbedding.EDGE_TYPES['compound_with']  # 2
    
    # Case 1: compound_with → tail is token node
    is_compound = (edge_type_ids == COMPOUND_WITH)
    if is_compound.any():
        tail_embeds[is_compound] = graph.x[tail_ids[is_compound]]
    
    # Case 2: subject_of / object_of → tail is relation node
    is_relation = (edge_type_ids == SUBJECT_OF) | (edge_type_ids == OBJECT_OF)
    if is_relation.any():
        tail_embeds[is_relation] = graph.x[tail_ids[is_relation]]
    
    # -------------------------------------------------------------------------
    # Encode triples
    # -------------------------------------------------------------------------
    triple_embeds = encoder(head_embeds, edge_embeds, tail_embeds)
    
    return triple_embeds


# ============================================================================
# Span-Level Triple Encoding
# ============================================================================

def encode_span_triples(
    triples: List[SpanTriple],
    graph: BipartiteGraph,
    encoder: TripleEncoder,
) -> torch.Tensor:
    if len(triples) == 0:
        D = graph.x.shape[1]
        device = graph.x.device
        return torch.empty(0, D, device=device)
    
    device = graph.x.device
    
    # Extract node IDs
    head_ids = torch.tensor([t.head for t in triples], dtype=torch.long, device=device)
    rel_ids = torch.tensor([t.relation for t in triples], dtype=torch.long, device=device)
    tail_ids = torch.tensor([t.tail for t in triples], dtype=torch.long, device=device)
    
    # Get embeddings
    head_embeds = graph.x[head_ids]  # [N_triples, D] - span nodes
    rel_embeds = graph.x[rel_ids]   # [N_triples, D] - relation nodes
    tail_embeds = graph.x[tail_ids]  # [N_triples, D] - span nodes
    
    # Encode
    triple_embeds = encoder(head_embeds, rel_embeds, tail_embeds)
    
    return triple_embeds