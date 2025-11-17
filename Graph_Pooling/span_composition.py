import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Set
from data_structures import BipartiteGraph, RePooLConfig
from KG_Construction.embeddings import EdgeTypeEmbedding

# ============================================================================
# Span Prefilter (Binary Classifier)
# ============================================================================

class SpanPrefilter(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.1,
        pos_weight: float = 1.0,
    ):
        super().__init__()
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, 1)
        
        # BCE loss with positive weight
        self.pos_weight = pos_weight
        
        # Init
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(
        self,
        span_embeds: torch.Tensor,  # [N_spans, D]
        labels: Optional[torch.Tensor] = None,  # [N_spans] binary
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:

        # Classify
        x = self.dropout(span_embeds)
        logits = self.classifier(x).squeeze(-1)  # [N_spans]

        scores = torch.sigmoid(logits)

        # Loss (if labels provided)
        loss = None
        if labels is not None:
            pos_weight_tensor = torch.tensor([self.pos_weight], device=logits.device)
            loss = F.binary_cross_entropy_with_logits(
                logits,
                labels.float(),
                pos_weight=pos_weight_tensor,
            )
        
        return scores, loss


# ============================================================================
# Candidate Span Generation
# ============================================================================

def generate_candidate_spans(
    lengths: torch.Tensor,  # [B] sequence lengths
    max_span_length: int = 5,
) -> List[Tuple[int, int]]:
    spans = []
    offset = 0
    
    for length in lengths.tolist():
        # For each sequence in batch
        for start in range(offset, offset + length):
            for span_len in range(1, min(max_span_length + 1, offset + length - start + 1)):
                end = start + span_len
                if end <= offset + length:
                    spans.append((start, end))
        
        offset += length
    
    return spans


# ============================================================================
# Span Embedding Computation
# ============================================================================

def compute_span_embeddings(
    token_embeds: torch.Tensor,  # [N_tokens, D]
    spans: List[Tuple[int, int]],
    method: str = "mean",
) -> torch.Tensor:

    if len(spans) == 0:
        D = token_embeds.shape[1]
        device = token_embeds.device
        return torch.empty(0, D, device=device)
    
    device = token_embeds.device
    D = token_embeds.shape[1]
    N_tokens = token_embeds.shape[0]

    span_embeds = []

    

    for i, (start, end) in enumerate(spans):
        is_invalid = False
        
        # Validity checks
        if start >= end or end > N_tokens or start < 0:
            # Invalid span: use zero embedding
            span_embeds.append(torch.zeros(D, device=device))
            continue
        
        # Valid span - extract tokens
        constituent_embeds = token_embeds[start:end]  # [span_len, D]

        # Pool
        if method == "mean":
            span_emb = constituent_embeds.mean(dim=0)  # [D]
        elif method == "max":
            span_emb = constituent_embeds.max(dim=0)[0]  # [D]
        else:
            raise ValueError(f"Unknown pooling method: {method}")
        
        span_embeds.append(span_emb)
    
    return torch.stack(span_embeds, dim=0)  # [N_spans, D]


# ============================================================================
# Span Selection
# ============================================================================

def select_spans_by_threshold(
    scores: torch.Tensor,  # [N_spans]
    threshold: float,
    min_keep: int = 16,
    max_keep: int = 512,
    force_keep_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:

    device = scores.device
    N = scores.numel()
    
    if N == 0:
        return torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.bool, device=device)
    
    # Threshold selection
    above_threshold = (scores >= threshold)

    if force_keep_mask is not None:
        above_threshold = above_threshold | force_keep_mask

    num_selected = above_threshold.sum().item()
    
    # Apply min constraint
    if num_selected < min_keep:
        K = min(min_keep, N)
        _, top_indices = torch.topk(scores, k=K, largest=True)
        selected_mask = torch.zeros(N, dtype=torch.bool, device=device)
        selected_mask[top_indices] = True

        # Ensure force_keep included
        if force_keep_mask is not None:
            selected_mask |= force_keep_mask

        selected_indices = torch.nonzero(selected_mask, as_tuple=False).view(-1)
    
    # Apply max constraint
    elif num_selected > max_keep:
        if force_keep_mask is not None:
            force_indices = torch.nonzero(force_keep_mask, as_tuple=False).view(-1)
            num_force = force_indices.numel()
            
            if num_force >= max_keep:
                selected_indices = force_indices[:max_keep]
            else:
                remaining_slots = max_keep - num_force
                non_force_mask = above_threshold & ~force_keep_mask
                non_force_indices = torch.nonzero(non_force_mask, as_tuple=False).view(-1)
                
                if non_force_indices.numel() > remaining_slots:
                    non_force_scores = scores[non_force_indices]
                    _, top_k = torch.topk(non_force_scores, k=remaining_slots, largest=True)
                    selected_non_force = non_force_indices[top_k]
                    selected_indices = torch.cat([force_indices, selected_non_force], dim=0)
                else:
                    selected_indices = torch.cat([force_indices, non_force_indices], dim=0)
        else:
            # No force keep: just take top max_keep
            above_indices = torch.nonzero(above_threshold, as_tuple=False).view(-1)
            above_scores = scores[above_indices]
            _, top_k = torch.topk(above_scores, k=max_keep, largest=True)
            selected_indices = above_indices[top_k]
        
        selected_mask = torch.zeros(N, dtype=torch.bool, device=device)
        selected_mask[selected_indices] = True
    
    else:
        # Normal case
        selected_mask = above_threshold
        selected_indices = torch.nonzero(selected_mask, as_tuple=False).view(-1)
    
    return selected_indices, selected_mask


# ============================================================================
# Graph Update: Add Span Nodes
# ============================================================================

def add_span_nodes(
    graph: BipartiteGraph,
    span_embeds: torch.Tensor,  # [N_spans, D]
) -> Tuple[BipartiteGraph, torch.Tensor]:

    device = graph.x.device
    N_spans = span_embeds.shape[0]
    
    if N_spans == 0:
        return graph, torch.empty(0, dtype=torch.long, device=device)
    
    # Current number of nodes
    N_nodes = graph.x.shape[0]
    
    # New span node IDs
    span_node_ids = torch.arange(N_nodes, N_nodes + N_spans, device=device, dtype=torch.long)
    
    # Update node embeddings
    graph.x = torch.cat([graph.x, span_embeds], dim=0)  # [N_nodes + N_spans, D]
    
    # Update node types (2 = SPAN)
    SPAN = 2
    span_types = torch.full((N_spans,), SPAN, device=device, dtype=graph.node_type.dtype)
    graph.node_type = torch.cat([graph.node_type, span_types], dim=0)
    
    # Update span mask
    if hasattr(graph, 'span_mask') and graph.span_mask is not None:
        span_mask_new = torch.ones(N_spans, dtype=torch.bool, device=device)
        graph.span_mask = torch.cat([graph.span_mask, span_mask_new], dim=0)
    else:
        span_mask = torch.zeros(N_nodes + N_spans, dtype=torch.bool, device=device)
        span_mask[span_node_ids] = True
        graph.span_mask = span_mask
    
    return graph, span_node_ids


# ============================================================================
# Span→Relation Edge Creation
# ============================================================================

def extract_token_relation_edges(graph: BipartiteGraph) -> List[Tuple[int, int, int]]:

    SUBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['subject_of']      # 0
    OBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['object_of']        # 1
    
    edges = []
    
    for i in range(graph.edge_index.shape[1]):
        src = graph.edge_index[0, i].item()
        dst = graph.edge_index[1, i].item()
        edge_type = graph.edge_type[i].item()
        
        # Token→Relation edges only
        if edge_type in (SUBJECT_OF, OBJECT_OF):
            src_type = graph.node_type[src].item()
            dst_type = graph.node_type[dst].item()
            
            TOKEN = 0
            RELATION = 1
            
            if src_type == TOKEN and dst_type == RELATION:
                edges.append((src, dst, edge_type))
    
    return edges


def create_span_relation_edges(
    token_rel_edges: List[Tuple[int, int, int]],
    span_ranges: List[Tuple[int, int]],
    span_node_ids: List[int],
) -> List[Tuple[int, int, int]]:

    span_edges = []
    
    for span_id, (start, end) in zip(span_node_ids, span_ranges):
        # Get constituent tokens
        constituent_tokens = set(range(start, end))
        
        # Find relations connected to these tokens
        connected_relations: Dict[int, Set[int]] = {}  # relation_id -> set of edge_types
        
        for token_id, rel_id, edge_type in token_rel_edges:
            if token_id in constituent_tokens:
                if rel_id not in connected_relations:
                    connected_relations[rel_id] = set()
                connected_relations[rel_id].add(edge_type)
        
        # Create span→relation edges
        for rel_id, edge_types in connected_relations.items():
            for edge_type in edge_types:
                span_edges.append((span_id, rel_id, edge_type))
    
    return span_edges


def extract_gold_entity_spans_from_ner(
    gold_ner: List[List[Tuple[int, int, str]]],
    # word_ids_batch: List[List[Optional[int]]],
    preprocessor,
) -> Set[Tuple[int, int]]:

    spans = set()

    if not gold_ner:
        return spans
    
    for sample_ner in gold_ner:
        for start, end, label in sample_ner:
            spans.add((start, end))
    
    return spans

# ============================================================================
# Main Span Composition Module
# ============================================================================

class SpanCompositionModule(nn.Module):
    def __init__(self, config: RePooLConfig, preprocessor=None):
        super().__init__()
        self.config = config
        self.preprocessor = preprocessor
        
        # Parameters
        self.max_span_length = config.max_span_length  # e.g., 5
        self.span_prefilter_threshold = config.span_prefilter_threshold  # e.g., 0.5
        self.min_keep = config.span_min_keep  # e.g., 16
        self.max_keep = config.span_max_keep  # e.g., 512
        
        # Span prefilter
        self.prefilter = SpanPrefilter(
            hidden_dim=config.hidden_dim,
            dropout=config.span_prefilter_dropout,
            pos_weight=config.span_prefilter_pos_weight,
        )

        self.gold_inject = config.span_gold_inject
        self.gold_inject_warmup = config.span_gold_inject_warmup

    def _should_inject_gold(self, global_step: Optional[int]) -> bool:
        if not self.training:
            return False
        if not self.gold_inject:
            return False
        if global_step is None:
            return False
        
        return global_step < self.gold_inject_warmup
    
    def forward(
        self,
        graph: BipartiteGraph,
        gold_spans: Optional[List[List[Tuple[int, int, str]]]] = None,  # NER spans per sample
        # word_ids_batch: Optional[List[List[Optional[int]]]] = None,
        global_step: Optional[int] = None,
        training: bool = True,
    ) -> Tuple[BipartiteGraph, Optional[torch.Tensor]]:

        device = graph.x.device
        
        # 1. Get token embeddings
        TOKEN = 0
        token_mask = (graph.node_type == TOKEN)
        token_embeds = graph.x[token_mask]  # [N_tokens, D]

        # 2. Generate candidate spans
        lengths = graph.lengths if hasattr(graph, 'lengths') else torch.tensor([token_mask.sum()])
        candidate_spans = generate_candidate_spans(lengths, self.max_span_length)
        
        if len(candidate_spans) == 0:
            # No candidates: return unchanged
            empty_loss = torch.tensor(0.0, device=device) if training else None
            graph.span_node_ids = torch.empty(0, dtype=torch.long, device=device)
            graph.span_ranges = []
            return graph, empty_loss
        
        # 2-1. Extract gold spans
        gold_entity_spans = set()

        if self._should_inject_gold(global_step) and gold_spans:
            if self.preprocessor:
                gold_entity_spans = extract_gold_entity_spans_from_ner(
                    gold_spans,
                    # word_ids_batch,
                    self.preprocessor,
                )
            
                # Add missing gold spans to candidates
                candidate_set = set(candidate_spans)
                missing_gold = sorted(gold_entity_spans - candidate_set)
                
                if missing_gold:
                    candidate_spans.extend(missing_gold)
        
        # 3. Compute span embeddings
        span_embeds = compute_span_embeddings(token_embeds, candidate_spans, method="mean")

        # 4. Gold labels (if training)
        labels = None
        if training and gold_entity_spans:
            labels = torch.zeros(len(candidate_spans), dtype=torch.long, device=device)
            for i, span in enumerate(candidate_spans):
                if span in gold_entity_spans:
                    labels[i] = 1
        
        # 5. Span prefiltering
        scores, prefilter_loss = self.prefilter(span_embeds, labels)

        # Ensure loss is valid
        if training and prefilter_loss is None:
            # No gold labels: use unsupervised loss or zero
            prefilter_loss = torch.tensor(0.0, device=device)
        
        # 6. Select spans (force keep gold during warmup)
        force_keep_mask = None
        if self._should_inject_gold(global_step) and labels is not None:
            force_keep_mask = (labels == 1)
        
        selected_indices, _ = select_spans_by_threshold(
            scores,
            self.span_prefilter_threshold,
            self.min_keep,
            self.max_keep,
            force_keep_mask=force_keep_mask,
        )
        
        if selected_indices.numel() == 0:
            empty_loss = prefilter_loss if prefilter_loss is not None else torch.tensor(0.0, device=device)
            graph.span_node_ids = torch.empty(0, dtype=torch.long, device=device)
            graph.span_ranges = []
            return graph, empty_loss
        
        # 7. Filter
        selected_spans = [candidate_spans[i] for i in selected_indices.tolist()]
        selected_embeds = span_embeds[selected_indices]

        # 8. Extract token→relation edges (before adding span nodes)
        token_rel_edges = extract_token_relation_edges(graph)
        
        # 9. Add span nodes
        graph, span_node_ids = add_span_nodes(graph, selected_embeds)
        
        # Store metadata
        graph.span_node_ids = span_node_ids
        graph.span_ranges = selected_spans
        
        # 10. Create span→relation edges
        span_edges = create_span_relation_edges(
            token_rel_edges,
            selected_spans,
            span_node_ids.tolist(),
        )
        
        if len(span_edges) > 0:
            new_edge_index = torch.tensor(
                [[e[0], e[1]] for e in span_edges],
                device=device,
                dtype=torch.long,
            ).t()  # [2, E_new]
            
            new_edge_type = torch.tensor(
                [e[2] for e in span_edges],
                device=device,
                dtype=graph.edge_type.dtype,
            )
            
            # Concat
            graph.edge_index = torch.cat([graph.edge_index, new_edge_index], dim=1)
            graph.edge_type = torch.cat([graph.edge_type, new_edge_type], dim=0)
            
            # Edge attributes (placeholder)
            if hasattr(graph, 'edge_attr') and graph.edge_attr is not None:
                D = graph.edge_attr.shape[1]
                new_edge_attr = torch.zeros(len(span_edges), D, device=device)
                graph.edge_attr = torch.cat([graph.edge_attr, new_edge_attr], dim=0)
        
        loss = prefilter_loss if training else None
        if training and loss is None:
            loss = torch.tensor(0.0, device=device)
        
        return graph, loss
