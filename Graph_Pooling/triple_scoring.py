import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
from data_structures import TokenTriple, SpanTriple, RePooLConfig


# ============================================================================
# Base Triple Scorer
# ============================================================================

class BaseTripleScorer(nn.Module):
    def __init__(self, config: RePooLConfig):
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_dim
        
        # Scoring head
        self.dropout = nn.Dropout(config.scorer_dropout)
        self.scorer = nn.Linear(config.hidden_dim, 1)
        
        # Initialize
        nn.init.normal_(self.scorer.weight, std=0.02)
        nn.init.zeros_(self.scorer.bias)
    
    def compute_scores(
        self,
        triple_embeds: torch.Tensor,  # [N_triples, D]
    ) -> torch.Tensor:
        if triple_embeds.shape[0] == 0:
            return torch.empty(0, device=triple_embeds.device)
        
        # Dropout + Linear + Sigmoid
        x = self.dropout(triple_embeds)  # [N, D]
        logits = self.scorer(x).squeeze(-1)  # [N]
        scores = torch.sigmoid(logits)  # [N]
        
        return scores
    
    def filter_triples(
        self,
        scores: torch.Tensor,
        triples: List,
    ) -> Tuple[List, torch.Tensor]:

        raise NotImplementedError("Subclass must implement filter_triples()")
    
# ============================================================================
# Token-Level Triple Scorer (Top-K)
# ============================================================================

class TokenTripleScorer(BaseTripleScorer):    
    def __init__(self, config: RePooLConfig):
        super().__init__(config)
        self.topk_ratio = config.token_pooling_topk  
    
    def filter_triples(
        self,
        scores: torch.Tensor,     # [N_triples]
        triples: List[TokenTriple],
    ) -> Tuple[List[TokenTriple], torch.Tensor]:
        N = len(triples)
        
        if N == 0:
            return [], torch.empty(0, dtype=torch.long, device=scores.device)
        
        # Compute K
        K = max(1, int(N * self.topk_ratio))
        K = min(K, N)
        
        # Top-K selection
        top_scores, top_indices = torch.topk(scores, k=K, largest=True)
        
        # Filter triples
        filtered_triples = [triples[i] for i in top_indices.tolist()]
        
        # Update scores in triples
        for i, triple_idx in enumerate(top_indices.tolist()):
            filtered_triples[i].score = top_scores[i].item()
        
        return filtered_triples, top_indices
    
    def forward(
        self,
        triple_embeds: torch.Tensor,
        triples: List[TokenTriple],
        training: bool = True,
    ) -> Tuple[List[TokenTriple], torch.Tensor, Optional[torch.Tensor]]:
        # 1. Compute scores
        scores = self.compute_scores(triple_embeds)
        
        # 2. Filter triples (Top-K)
        filtered_triples, top_indices = self.filter_triples(scores, triples)
        
        return filtered_triples, scores, top_indices


# ============================================================================
# Span-Level Triple Scorer (Threshold)
# ============================================================================

class SpanTripleScorer(BaseTripleScorer):
    def __init__(self, config: RePooLConfig):
        super().__init__(config)
        
        # Progressive threshold
        self.threshold_start = config.span_pooling_threshold_start  
        self.threshold_end = config.span_pooling_threshold_end     
        self.warmup_steps = config.span_pooling_warmup_steps       
        
        # Min/max keep
        self.min_keep = config.span_pooling_min_keep 
        self.max_keep = config.span_pooling_max_keep 
        
        # Current step (for progressive threshold)
        self.register_buffer('current_step', torch.tensor(0, dtype=torch.long))
    
    def get_current_threshold(self, global_step: Optional[int] = None) -> float:
        if global_step is None:
            return self.threshold_end
        
        step = int(global_step)
        
        if step >= self.warmup_steps:
            return self.threshold_end
        
        # Linear interpolation
        progress = float(step) / max(self.warmup_steps, 1)
        threshold = self.threshold_start + (self.threshold_end - self.threshold_start) * progress
        
        return float(threshold)
    
    def filter_triples(
        self,
        scores: torch.Tensor,      # [N_triples]
        triples: List[SpanTriple],
        force_keep_mask: Optional[torch.Tensor] = None, 
        global_step: Optional[int] = None,
    ) -> Tuple[List[SpanTriple], torch.Tensor]:

        N = len(triples)
        
        if N == 0:
            return [], torch.empty(0, dtype=torch.long, device=scores.device)
        
        device = scores.device
        
        # Get current threshold
        threshold = self.get_current_threshold(global_step)
        
        # Threshold-based selection
        above_threshold = scores >= threshold

        if force_keep_mask is not None:
            above_threshold = above_threshold | force_keep_mask

        selected_indices = torch.nonzero(above_threshold, as_tuple=False).view(-1)
        
        # Apply min/max constraints
        K = selected_indices.numel()
        
        if K < self.min_keep:
            # Keep at least min_keep (select top-K)
            K_target = min(self.min_keep, N)
            _, top_indices = torch.topk(scores, k=K_target, largest=True)

            if force_keep_mask is not None:
                force_indices = torch.nonzero(force_keep_mask, as_tuple=False).view(-1)
                # Union of top_k and force_keep
                combined_mask = torch.zeros(N, dtype=torch.bool, device=device)
                combined_mask[top_indices] = True
                combined_mask[force_indices] = True
                selected_indices = torch.nonzero(combined_mask, as_tuple=False).view(-1)
            else:
                selected_indices = top_indices

        # Apply max constraint    
        elif K > self.max_keep:
            # Prioritize force_keep, then top scores
            if force_keep_mask is not None:
                force_indices = torch.nonzero(force_keep_mask, as_tuple=False).view(-1)
                num_force = force_indices.numel()
                
                if num_force >= self.max_keep: 
                    selected_indices = force_indices[:self.max_keep]
                else: 
                    # Keep all force + top others
                    remaining_slots = self.max_keep - num_force
                    
                    # Get non-force indices above threshold
                    non_force_mask = above_threshold & ~force_keep_mask
                    non_force_indices = torch.nonzero(non_force_mask, as_tuple=False).view(-1)
                    
                    if non_force_indices.numel() > remaining_slots:
                        # Select top remaining_slots from non-force
                        non_force_scores = scores[non_force_indices]
                        _, top_k_in_non_force = torch.topk(non_force_scores, k=remaining_slots, largest=True)
                        selected_non_force = non_force_indices[top_k_in_non_force]
                        
                        # Combine
                        selected_indices = torch.cat([force_indices, selected_non_force], dim=0)
                    else:
                        # All non-force fit
                        selected_indices = torch.cat([force_indices, non_force_indices], dim=0)
            else:
                # No force keep: just take top max_keep
                selected_scores = scores[selected_indices]
                _, top_k_in_selected = torch.topk(selected_scores, k=self.max_keep, largest=True)
                selected_indices = selected_indices[top_k_in_selected]
        
        # Filter triples
        filtered_triples = [triples[i] for i in selected_indices.tolist()]
        
        # Update scores
        for i, triple_idx in enumerate(selected_indices.tolist()):
            filtered_triples[i].score = scores[triple_idx].item()
        
        return filtered_triples, selected_indices
    
    def forward(
        self,
        triple_embeds: torch.Tensor,
        triples: List[SpanTriple],
        training: bool = True,
        force_keep_mask: Optional[torch.Tensor] = None,  #
        global_step: Optional[int] = None,  
        injected_indices=None,
    ) -> Tuple[List[SpanTriple], torch.Tensor, Optional[torch.Tensor]]:

        # 1. Compute scores
        scores = self.compute_scores(triple_embeds)

        if injected_indices:
            scores = scores.clone() 
            for idx in injected_indices:
                scores[idx] = 1.0
        
        # 2. Filter triples (Threshold)
        filtered_triples, top_indices = self.filter_triples(
            scores,
            triples,
            force_keep_mask=force_keep_mask,
            global_step=global_step,
        )
        
        return filtered_triples, scores, top_indices