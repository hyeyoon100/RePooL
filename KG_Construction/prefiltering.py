import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional
from data_structures import SubwordBatch, RePooLConfig


# ============================================================================
# Token Prefilter Module
# ============================================================================

class TokenPrefilter(nn.Module):
    def __init__(self, config: RePooLConfig):
        super().__init__()
        self.config = config
        
        # Scoring head (simple linear + sigmoid)
        self.dropout = nn.Dropout(config.prefilter_dropout)
        self.scorer = nn.Linear(config.hidden_dim, 1)
        
        # Loss weight (from config)
        self.loss_weight = config.w_token_prefilter
        
        # Initialize with small values
        nn.init.normal_(self.scorer.weight, std=0.02)
        nn.init.zeros_(self.scorer.bias)
    
    def compute_scores(
        self,
        token_embeds: torch.Tensor,  # [B, L_max, D]
        valid_mask: torch.Tensor,    # [B, L_max] bool
    ) -> torch.Tensor:
        # Dropout + Linear
        x = self.dropout(token_embeds)  # [B, L_max, D]
        logits = self.scorer(x).squeeze(-1)  # [B, L_max]
        
        # Sigmoid
        scores = torch.sigmoid(logits)  # [B, L_max]
        
        # Mask out invalid positions
        scores = scores * valid_mask.float()
        
        return scores
    
    def select_topk(
        self,
        scores: torch.Tensor,     # [B, L_max]
        valid_mask: torch.Tensor, # [B, L_max] bool
        ratio: float,             # e.g., 0.4 (keep top 40%)
        min_keep: int = 1,        # 최소 유지 개수
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:

        B, L_max = scores.shape
        device = scores.device
        
        # Safety checks
        ratio = max(1e-6, min(1.0, float(ratio)))
        scores = torch.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
        
        keep_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        keep_indices = []
        
        for b in range(B):
            # Valid tokens in this sample
            valid_idx = torch.nonzero(valid_mask[b], as_tuple=False).flatten()
            
            if valid_idx.numel() == 0:
                keep_indices.append(torch.empty(0, dtype=torch.long, device=device))
                continue
            
            # Compute K for this sample
            num_valid = valid_idx.numel()
            k_ratio = int(round(num_valid * ratio))
            k_eff = max(min_keep, k_ratio, 1)  # At least min_keep
            k_eff = min(k_eff, num_valid)      # At most num_valid
            
            # Select top-K
            scores_b = scores[b, valid_idx]  # [num_valid]
            top_idx_local = torch.topk(scores_b, k=k_eff, largest=True).indices  # [k_eff]
            
            # Map back to global indices
            selected_global = valid_idx[top_idx_local]  # [k_eff]
            
            # Update mask
            keep_mask[b, selected_global] = True
            keep_indices.append(selected_global)
        
        return keep_mask, keep_indices
    
    def compute_loss(
        self,
        scores: torch.Tensor,     # [B, L_max]
        valid_mask: torch.Tensor, # [B, L_max] bool
        gold_labels: torch.Tensor, # [B, L_max] bool (True if token in gold entity)
    ) -> torch.Tensor:
        # Convert to logits for BCE
        scores_clamped = torch.clamp(scores, 1e-7, 1 - 1e-7)
        logits = torch.logit(scores_clamped)  # [B, L_max]
        
        # BCE with valid mask
        loss_elem = F.binary_cross_entropy_with_logits(
            logits,
            gold_labels.float(),
            reduction='none'
        )  # [B, L_max]
        
        # Mask out invalid positions
        loss_elem = loss_elem * valid_mask.float()
        
        # Average over valid tokens
        num_valid = valid_mask.float().sum().clamp_min(1.0)
        loss = loss_elem.sum() / num_valid
        
        return loss
    
    def forward(
        self,
        token_embeds: torch.Tensor,  # [B, L_max, D]
        valid_mask: torch.Tensor,    # [B, L_max] bool
        gold_labels: Optional[torch.Tensor] = None,  # [B, L_max] bool (training only)
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], Optional[torch.Tensor]]:
        # 1. Compute scores
        scores = self.compute_scores(token_embeds, valid_mask)
        
        # 2. Top-K selection
        keep_mask, keep_indices = self.select_topk(
            scores,
            valid_mask,
            ratio=self.config.token_prefilter_ratio,
            min_keep=self.config.token_prefilter_min_keep
        )
        
        # 3. Loss (if training)
        loss = None
        if gold_labels is not None:
            loss = self.compute_loss(scores, valid_mask, gold_labels)
            loss = loss * self.loss_weight
        
        return scores, keep_mask, keep_indices, loss


# ============================================================================
# Gold Label Generator (for Training)
# ============================================================================

def create_token_prefilter_labels(
    batch: SubwordBatch,
    device: torch.device,
) -> torch.Tensor:

    B = batch.input_ids.shape[0]
    L_max = batch.input_ids.shape[1]
    
    labels = torch.zeros(B, L_max, dtype=torch.bool, device=device)
    
    for b in range(B):
        # Gold entities for this sample (subword-level, end-exclusive)
        gold_entities = batch.gold_ner[b]  # List[(start, end, label)]
        
        for start, end, _ in gold_entities:
            # Mark all tokens in [start, end) as positive
            labels[b, start:end] = True
    
    return labels


# ============================================================================
# Helper: Apply Masking (for Graph Construction)
# ============================================================================

def apply_token_mask(
    token_embeds: torch.Tensor,  # [B, L_max, D]
    keep_mask: torch.Tensor,     # [B, L_max] bool
    keep_indices: List[torch.Tensor],  # [B] list of indices
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """
    Filtered tokens를 flat tensor로 변환.
    
    논문: "masked tokens are excluded from triple composition and message passing"
    
    Returns:
        flat_embeds: [N_kept, D]
        batch_assign: [N_kept] - which batch each token belongs to
        sample_lengths: [B] - number of kept tokens per sample
    """
    B, L_max, D = token_embeds.shape
    device = token_embeds.device
    
    flat_list = []
    batch_assign_list = []
    sample_lengths = []
    
    for b in range(B):
        indices_b = keep_indices[b]  # [K_b]
        K_b = indices_b.numel()
        
        if K_b == 0:
            sample_lengths.append(0)
            continue
        
        # Extract kept embeddings
        embeds_b = token_embeds[b, indices_b]  # [K_b, D]
        flat_list.append(embeds_b)
        
        # Batch assignment
        batch_assign_list.append(
            torch.full((K_b,), b, dtype=torch.long, device=device)
        )
        
        sample_lengths.append(K_b)
    
    # Concatenate
    if len(flat_list) > 0:
        flat_embeds = torch.cat(flat_list, dim=0)  # [N_kept, D]
        batch_assign = torch.cat(batch_assign_list, dim=0)  # [N_kept]
    else:
        flat_embeds = torch.empty(0, D, device=device)
        batch_assign = torch.empty(0, dtype=torch.long, device=device)
    
    return flat_embeds, batch_assign, sample_lengths