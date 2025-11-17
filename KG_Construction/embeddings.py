import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple
from transformers import AutoModel
from sentence_transformers import SentenceTransformer

from data_structures import SubwordBatch, RePooLConfig


# ============================================================================
# Token Embedding (Contextual)
# ============================================================================

class TokenEmbedding(nn.Module): 
    def __init__(self, config: RePooLConfig):
        super().__init__()
        self.config = config
        
        # Pretrained encoder
        self.encoder = AutoModel.from_pretrained(config.token_encoder)
        
        if config.freeze_token_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        
        # Hidden dim 확인
        self.hidden_dim = self.encoder.config.hidden_size
        
        # Projection (if needed)
        if self.hidden_dim != config.hidden_dim:
            self.proj = nn.Linear(self.hidden_dim, config.hidden_dim)
        else:
            self.proj = nn.Identity()
    
    def forward(
        self,
        batch: SubwordBatch
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device
        
        input_ids = batch.input_ids.to(device)  # [B, L_max]
        attention_mask = batch.attention_mask.to(device)  # [B, L_max]
        
        # BERT encoding
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # [B, L_max, H]
        hidden_states = outputs.last_hidden_state
        
        # Projection to config.hidden_dim
        token_embeds = self.proj(hidden_states)  # [B, L_max, D]
        
        # Valid mask (exclude special tokens and padding)
        valid_mask = attention_mask.bool()  # [B, L_max]
        
        return token_embeds, valid_mask


# ============================================================================
# Relation Embedding (Frozen)
# ============================================================================

class RelationEmbedding(nn.Module):
    def __init__(
        self,
        config: RePooLConfig,
        relation_labels: List[str],  # e.g., ["USED-FOR", "PART-OF", ...]
    ):
        super().__init__()
        self.config = config
        self.relation_labels = relation_labels
        self.num_relations = len(relation_labels)
        
        # Sentence-BERT model (frozen)
        self.sentence_model = SentenceTransformer(config.relation_encoder)
        self.sentence_model.eval()
        for param in self.sentence_model.parameters():
            param.requires_grad = False
        
        # Encode relation labels → fixed embeddings
        with torch.no_grad():
            # relation_labels을 문장으로 변환 (예: "USED-FOR" → "used for")
            label_texts = [self._label_to_text(label) for label in relation_labels]
            rel_embeds = self.sentence_model.encode(
                label_texts,
                convert_to_tensor=True,
                show_progress_bar=False
            )  # [N_rel, D_sbert]
        
        # Register as buffer (not trainable)
        self.register_buffer('relation_embeds', rel_embeds)
        
        # Projection to hidden_dim (trainable)
        sbert_dim = rel_embeds.shape[1]
        if sbert_dim != config.hidden_dim:
            self.proj = nn.Linear(sbert_dim, config.hidden_dim)
        else:
            self.proj = nn.Identity()
    
    def _label_to_text(self, label: str) -> str:
        text = label.lower().replace('-', ' ').replace('_', ' ')
        return text
    
    def forward(self, relation_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        rel_embeds = self.proj(self.relation_embeds)  # [N_rel, D]
        
        if relation_ids is not None:
            rel_embeds = rel_embeds[relation_ids]  # [N, D]
        
        return rel_embeds


# ============================================================================
# Edge Type Embedding (Structural Relations)
# ============================================================================
class EdgeTypeEmbedding(nn.Module):

    EDGE_TYPES = {
        'subject_of': 0,
        'object_of': 1,
        'compound_with': 2,
    }

    EDGE_DESCRIPTIONS = {
        'subject_of': "can be the subject of",
        'object_of': "can be the object of",
        'compound_with': "can compound with",
    }
    
    def __init__(self, config: RePooLConfig):
        super().__init__()
        self.config = config
        self.num_edge_types = len(self.EDGE_TYPES)
        
        # Sentence-BERT model (frozen)
        sentence_model = SentenceTransformer(config.relation_encoder)
        sentence_model.eval()
        
        # Encode edge descriptions
        descriptions = [
            self.EDGE_DESCRIPTIONS['subject_of'],
            self.EDGE_DESCRIPTIONS['object_of'],
            self.EDGE_DESCRIPTIONS['compound_with'],
        ]
        
        with torch.no_grad():
            edge_vecs = sentence_model.encode(
                descriptions,
                convert_to_tensor=True,
                show_progress_bar=False
            )  # [3, D_sbert]
        
        # Register as buffer (frozen)
        self.register_buffer('edge_embeds_base', edge_vecs)
        
        # Projection to hidden_dim (trainable)
        sbert_dim = edge_vecs.shape[1]
        if sbert_dim != config.hidden_dim:
            self.proj = nn.Linear(sbert_dim, config.hidden_dim)
        else:
            self.proj = nn.Identity()
    
    def forward(self, edge_type_ids: torch.Tensor) -> torch.Tensor:
        device = edge_type_ids.device
        edge_embeds_base = self.edge_embeds_base.clone().to(device)
        
        # Frozen semantic embeddings → trainable projection
        edge_embeds_all = self.proj(edge_embeds_base)  # [3, D]
        
        # Select requested edges
        edge_embeds = edge_embeds_all[edge_type_ids]  # [E, D]
        
        return edge_embeds

# ============================================================================
# Unified Embedding Module
# ============================================================================

class RePooLEmbeddings(nn.Module):
    
    def __init__(
        self,
        config: RePooLConfig,
        relation_labels: List[str],
    ):
        super().__init__()
        self.config = config
        
        # Token embedding (contextual)
        self.token_embedding = TokenEmbedding(config)
        
        # Relation embedding (frozen)
        self.relation_embedding = RelationEmbedding(config, relation_labels)
        
        # Edge type embedding (learnable)
        self.edge_embedding = EdgeTypeEmbedding(config)
    
    def get_token_embeddings(
        self,
        batch: SubwordBatch
    ) -> Tuple[torch.Tensor, torch.Tensor]:
 
        return self.token_embedding(batch)
    
    def get_relation_embeddings(
        self,
        relation_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        return self.relation_embedding(relation_ids)
    
    def get_edge_embeddings(
        self,
        edge_type_ids: torch.Tensor
    ) -> torch.Tensor:

        return self.edge_embedding(edge_type_ids)
    
    def get_all_relation_labels(self) -> List[str]:
        """Get list of relation labels."""
        return self.relation_embedding.relation_labels
    
    def get_num_relations(self) -> int:
        """Get number of relation types."""
        return self.relation_embedding.num_relations


# ============================================================================
# Helper Functions
# ============================================================================

def flatten_token_embeddings(
    token_embeds: torch.Tensor,  # [B, L_max, D]
    valid_mask: torch.Tensor,    # [B, L_max]
    lengths: torch.Tensor,        # [B]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, L_max, D = token_embeds.shape
    device = token_embeds.device
    
    flat_list = []
    batch_idx_list = []
    position_list = []
    
    for b in range(B):
        L = lengths[b].item()
        # Valid tokens in this sample
        valid = valid_mask[b, :L]  # [L]
        
        # Extract embeddings
        embeds_b = token_embeds[b, :L][valid]  # [N_valid, D]
        N_valid = embeds_b.shape[0]
        
        flat_list.append(embeds_b)
        batch_idx_list.append(torch.full((N_valid,), b, dtype=torch.long, device=device))
        
        # Positions
        positions_b = torch.arange(L, device=device)[valid]
        position_list.append(positions_b)
    
    flat_embeds = torch.cat(flat_list, dim=0)  # [N_total, D]
    batch_indices = torch.cat(batch_idx_list, dim=0)  # [N_total]
    positions = torch.cat(position_list, dim=0)  # [N_total]
    
    return flat_embeds, batch_indices, positions