import torch
import torch.nn as nn
from typing import List, Tuple, Dict, Optional
from data_structures import BipartiteGraph, SpanTriple, RePooLConfig


# ============================================================================
# NER Prediction
# ============================================================================

class NERPredictor(nn.Module):
    def __init__(
        self,
        config: RePooLConfig,
        num_entity_types: int,
    ):
        super().__init__()
        self.config = config
        self.num_entity_types = num_entity_types
        
        # Classifier
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_dim, num_entity_types)
        
        # Init
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)
    
    def forward(
        self,
        span_embeds: torch.Tensor,  # [N_spans, D]
    ) -> torch.Tensor:
        x = self.dropout(span_embeds)
        logits = self.classifier(x)  # [N_spans, num_entity_types]
        return logits


def extract_ner_predictions(
    graph: BipartiteGraph,
    ner_logits: torch.Tensor,  # [N_spans, num_types]
    entity_labels: List[str],
    threshold: float = 0.0,
) -> List[Tuple[int, int, str]]:
    if not hasattr(graph, 'span_ranges') or not graph.span_ranges:
        return []
    
    predictions = []
    
    # Get predictions
    probs = torch.softmax(ner_logits, dim=-1)  # [N_spans, num_types]
    pred_types = torch.argmax(probs, dim=-1)  # [N_spans]
    pred_scores = torch.max(probs, dim=-1).values  # [N_spans]
    
    # Filter by threshold
    for i, (start, end) in enumerate(graph.span_ranges):
        if i >= len(pred_types):
            break
        
        score = pred_scores[i].item()
        if score < threshold:
            continue
        
        type_id = pred_types[i].item()
        if type_id < len(entity_labels):
            label = entity_labels[type_id]
            predictions.append((start, end, label))
    
    return predictions


# ============================================================================
# RE Prediction
# ============================================================================

class REPredictor(nn.Module):

    def __init__(self, config: RePooLConfig):
        super().__init__()
        self.config = config
        # No additional parameters needed
    
    def forward(
        self,
        triple_scores: torch.Tensor,  # [N_triples]
    ) -> torch.Tensor:

        return triple_scores


def extract_re_predictions(
    filtered_triples: List[SpanTriple],
    graph: BipartiteGraph,
    relation_labels: List[str],
    threshold: float = 0.5,
) -> List[Tuple[int, int, str, int, int]]:

    if not hasattr(graph, 'span_ranges'):
        return []
    
    predictions = []
    
    # Build mapping: span_node_id → (start, end)
    span_id_to_range = {}
    if hasattr(graph, 'span_node_ids') and hasattr(graph, 'span_ranges'):
        for span_id, span_range in zip(graph.span_node_ids.tolist(), graph.span_ranges):
            span_id_to_range[span_id] = span_range
    
    # Build mapping: relation_node_id → label
    rel_node_to_label = {}
    if hasattr(graph, 'relation_gid_to_id'):
        for node_id in range(graph.x.shape[0]):
            if graph.node_type[node_id].item() == 1:  # RELATION
                rel_id = graph.relation_gid_to_id[node_id].item()
                if 0 <= rel_id < len(relation_labels):
                    rel_node_to_label[node_id] = relation_labels[rel_id]
    
    # Extract predictions
    for triple in filtered_triples:
        if triple.score < threshold:
            continue
        
        # Get head span
        head_range = span_id_to_range.get(triple.head)
        if head_range is None:
            continue
        
        # Get tail span
        tail_range = span_id_to_range.get(triple.tail)
        if tail_range is None:
            continue
        
        # Get relation label
        rel_label = rel_node_to_label.get(triple.relation)
        if rel_label is None:
            continue
        
        h_start, h_end = head_range
        t_start, t_end = tail_range
        
        predictions.append((h_start, h_end, rel_label, t_start, t_end))
    
    return predictions


# ============================================================================
# Loss Computation
# ============================================================================

def compute_ner_loss(
    ner_logits: torch.Tensor,  # [N_spans, num_types]
    gold_ner: List[List[Tuple[int, int, str]]],  # Per sample
    graph: BipartiteGraph,
    entity_label_to_id: Dict[str, int],
    none_weight: float = 0.3,
) -> torch.Tensor:
    device = ner_logits.device
    N_spans = ner_logits.shape[0]
    
    if N_spans == 0:
        return torch.tensor(0.0, device=device)
    
    # Create labels
    labels = torch.zeros(N_spans, dtype=torch.long, device=device)
    
    # Build span→label mapping
    gold_span_labels = {}
    for sample_ner in gold_ner:
        for start, end, label in sample_ner:
            if label in entity_label_to_id:
                gold_span_labels[(start, end)] = entity_label_to_id[label]
    
    # Assign labels
    if hasattr(graph, 'span_ranges'):
        for i, (start, end) in enumerate(graph.span_ranges):
            if i >= N_spans:
                break
            if (start, end) in gold_span_labels:
                labels[i] = gold_span_labels[(start, end)]
    
    # Class weights
    class_weights = torch.ones(ner_logits.shape[1], device=device)
    class_weights[0] = none_weight  # "O" class
    
    # Cross-entropy loss
    loss = torch.nn.functional.cross_entropy(
        ner_logits,
        labels,
        weight=class_weights,
    )
    
    return loss


def compute_re_loss(
    triple_scores: torch.Tensor,  # [N_triples]
    triples: List[SpanTriple],
    gold_relations: List[List[Tuple[int, int, str, int, int]]],
    graph: BipartiteGraph,
    relation_labels: List[str],
    pos_weight: Optional[float] = None,
) -> torch.Tensor:

    device = triple_scores.device
    N_triples = len(triples)
    
    if N_triples == 0:
        return torch.tensor(0.0, device=device)
    
    # Create labels
    labels = torch.zeros(N_triples, dtype=torch.long, device=device)
    
    # Build gold triple set
    gold_triples = set()
    
    # Build mappings
    span_id_to_range = {}
    if hasattr(graph, 'span_node_ids') and hasattr(graph, 'span_ranges'):
        for span_id, span_range in zip(graph.span_node_ids.tolist(), graph.span_ranges):
            span_id_to_range[span_id] = span_range
    
    rel_label_to_node = {}
    if hasattr(graph, 'relation_gid_to_id'):
        for node_id in range(graph.x.shape[0]):
            if graph.node_type[node_id].item() == 1:
                rel_id = graph.relation_gid_to_id[node_id].item()
                if 0 <= rel_id < len(relation_labels):
                    rel_label_to_node[relation_labels[rel_id]] = node_id
    
    # Build gold triple set
    for sample_rels in gold_relations:
        for h_start, h_end, rel_label, t_start, t_end in sample_rels:
            # Find corresponding node IDs
            head_node = None
            tail_node = None
            rel_node = rel_label_to_node.get(rel_label)
            
            for span_id, (s, e) in span_id_to_range.items():
                if (s, e) == (h_start, h_end):
                    head_node = span_id
                if (s, e) == (t_start, t_end):
                    tail_node = span_id
            
            if head_node is not None and tail_node is not None and rel_node is not None:
                gold_triples.add((head_node, rel_node, tail_node))
    
    # Assign labels
    for i, triple in enumerate(triples):
        if (triple.head, triple.relation, triple.tail) in gold_triples:
            labels[i] = 1
    
    # Auto pos_weight
    if pos_weight is None:
        num_pos = labels.sum().item()
        num_neg = N_triples - num_pos
        if num_pos > 0:
            pos_weight = num_neg / num_pos
        else:
            pos_weight = 1.0
    
    # BCE loss
    scores_clamped = torch.clamp(triple_scores, 1e-7, 1 - 1e-7)
    logits = torch.logit(scores_clamped)
    
    pos_weight_tensor = torch.tensor([pos_weight], device=device)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels.float(),
        pos_weight=pos_weight_tensor,
    )
    
    return loss