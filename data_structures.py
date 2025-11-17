from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import torch
from torch_geometric.data import Data
from dotenv import load_dotenv
import os

load_dotenv()

# ============================================================================
# Input Data Structures (Word-level)
# ============================================================================

@dataclass
class WordLevelSample:
    doc_key: str
    sentences: List[List[str]]  # [n_sent, n_words_per_sent]
    
    # NER: [n_sent, n_entities] where entity = (start, end, label)
    ner: List[List[Tuple[int, int, str]]]
    
    # Relations: [n_sent, n_rels] where rel = (h_start, h_end, t_start, t_end, label)
    relations: List[List[Tuple[int, int, int, int, str]]]
    
    # Optional
    clusters: Optional[List[List[List[int]]]] = None


# ============================================================================
# Preprocessed Batch (Subword-level)
# ============================================================================

@dataclass
class SubwordBatch:
    # Tokenizer outputs
    input_ids: torch.Tensor        # [B, L_max]
    attention_mask: torch.Tensor   # [B, L_max]
    
    # Word-Subword alignment
    word_ids: List[List[Optional[int]]]  # [B, L_max] - None for special tokens
    
    # Lengths
    seq_lengths: torch.Tensor      # [B] - actual lengths (subword)
    
    # Gold labels (subword-level, end-exclusive)
    gold_ner: List[List[Tuple[int, int, str]]]       # [B, n_entities]
    gold_relations: List[List[Tuple[int, int, str, int, int]]]  # [B, n_rels]
    
    # Original tokens (for text reconstruction)
    tokens: List[List[str]]        # [B, L_max]
    
    # Metadata
    doc_keys: List[str]


# ============================================================================
# Graph Structures
# ============================================================================

class BipartiteGraph(Data):
    """
    Node types:
        0: Token (Entity)
        1: Relation
        2: Span (after composition)
    
    Edge types (structural relations):
        - subject_of: Token → Relation
        - object_of: Token → Relation
        - compound_with: Token → Token (consecutive)
        - (later) Span → Relation
    """

    def __init__(
        self,
        x: Optional[torch.Tensor] = None,
        edge_index: Optional[torch.Tensor] = None,
        edge_type: Optional[torch.Tensor] = None,
        node_type: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        relation_mask: Optional[torch.Tensor] = None,
        span_mask: Optional[torch.Tensor] = None,
        token_flat_to_gid: Optional[torch.Tensor] = None,
        relation_id_to_gid: Optional[torch.Tensor] = None,
        span_idx_to_gid: Optional[torch.Tensor] = None,
        token_gid_to_flat: Optional[torch.Tensor] = None,
        relation_gid_to_id: Optional[torch.Tensor] = None,
        batch_index: Optional[torch.Tensor] = None,
        token_positions: Optional[torch.Tensor] = None,
        lengths: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
        span_ranges: Optional[List[Tuple[int, int]]] = None,
        **kwargs,
    ):

        super().__init__()
        
        # Core attributes
        self.x = x
        self.edge_index = edge_index
        self.edge_type = edge_type
        self.node_type = node_type
        self.edge_attr = edge_attr
        
        # Node type masks
        self.token_mask = token_mask
        self.relation_mask = relation_mask
        self.span_mask = span_mask
        
        # Forward mappings
        self.token_flat_to_gid = token_flat_to_gid
        self.relation_id_to_gid = relation_id_to_gid
        self.span_idx_to_gid = span_idx_to_gid
        
        # Reverse mappings
        self.token_gid_to_flat = token_gid_to_flat
        self.relation_gid_to_id = relation_gid_to_id
        
        # Batch metadata
        self.batch_index = batch_index
        self.token_positions = token_positions
        self.lengths = lengths
        self.offsets = offsets
        
        # Span metadata
        self.span_ranges = span_ranges
        
        # Additional kwargs (for future extensions)
        for key, value in kwargs.items():
            setattr(self, key, value)

# ============================================================================
# Triple Structures
# ============================================================================

@dataclass
class TokenTriple:
    """Token-level triple: (token_gid, edge_type_id, relation_gid)"""
    head: int           # token node global id
    relation: int       # edge type id (subject_of/object_of/compound_with)
    tail: int           # relation/token node global id
    score: float = 0.0
    
    def to_tuple(self) -> Tuple[int, int, int]:
        return (self.head, self.relation, self.tail)


@dataclass
class SpanTriple:
    """Span-level triple: (span_gid, relation_gid, span_gid)"""
    head: int           # head entity node global id
    relation: int       # relation node global id
    tail: int           # tail entity node global id
    score: float = 0.0
    
    def to_tuple(self) -> Tuple[int, int, int]:
        return (self.head, self.relation, self.tail)


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class RePooLConfig:
    
    # Model architecture
    hidden_dim: int = 768
    num_layers_token: int = 1
    num_layers_span: int = 1
    
    # Token encoder
    token_encoder: str = "bert-base-cased"  # or "allenai/scibert_scivocab_cased"
    freeze_token_encoder: bool = False
    
    # Relation encoder
    relation_encoder: str = "all-mpnet-base-v2"
    freeze_relation_encoder: bool = True
    
    # Token-level filtering
    token_prefilter_ratio: float = 0.4     
    token_prefilter_min_keep: int = 1
    token_pooling_topk: float = 0.3        
    
    # Span-level filtering
    span_prefilter_threshold_start: float = 0.30
    span_prefilter_threshold_end: float = 0.65
    span_prefilter_warmup_steps: int = 5000
    span_prefilter_min_keep: int = 16
    span_prefilter_max_keep: int = 512
    
    span_pooling_threshold_start: float = 0.30
    span_pooling_threshold_end: float = 0.60
    span_pooling_warmup_steps: int = 8000
    span_pooling_min_keep: int = 20
    span_pooling_max_keep: int = 1000
    
    # Span Composition
    max_span_length: int = 5
    span_prefilter_threshold: float = 0.5
    span_prefilter_dropout: float = 0.1
    span_prefilter_pos_weight: float = 1.0
    span_min_keep: int = 16
    span_max_keep: int = 512
    
    # Teacher forcing (gold injection)
    span_gold_inject: bool = True
    span_gold_inject_warmup: int = 3000
    triple_gold_inject: bool = True
    triple_gold_inject_warmup: int = 3000
    
    # Aggregation parameters
    aggregation_alpha: float = 0.1      
    aggregation_tau: float = 1.0          
    aggregation_detach_scores: bool = True  
    
    # LLM alignment
    llm_alignment_sample_size: int = 6
    llm_alignment_detach_scores: bool = False
    llm_alignment_normalize_readout: bool = False
    openai_api_key: Optional[str] = field(default_factory=lambda: os.getenv('OPENAI_API_KEY'))
    openai_model: str = "gpt-4o-mini"
    
    # Loss weights
    w_token_prefilter: float = 0.2
    w_span_prefilter: float = 0.2
    w_token_align: float = 0.5
    w_span_align: float = 0.5
    w_ner: float = 1.0
    w_re: float = 1.0
    
    # Training
    learning_rate_encoder: float = 2e-5
    learning_rate_other: float = 5e-5
    warmup_ratio: float = 0.1
    max_steps: int = 50000
    
    # NER class weighting
    ner_none_weight: float = 0.3
    
    # RE pos_weight (auto if None)
    re_pos_weight: Optional[float] = None
    
    # Dropout
    prefilter_dropout: float = 0.1
    scorer_dropout: float = 0.1
    classifier_dropout: float = 0.1
    
    # Device
    device: str = "cuda"
    seed: int = 42

@dataclass
class RePooLOutput: 
    # Token-level
    token_triples: List[TokenTriple]
    
    # Span-level
    span_triples: List[SpanTriple]
    
    # Predictions
    predicted_entities: List[Tuple[int, int, str]]
    predicted_relations: List[Tuple[int, int, str, int, int]]
    
    # Logits/scores
    ner_logits: torch.Tensor
    re_scores: torch.Tensor
    
    # Loss
    loss: Optional[torch.Tensor] = None
    loss_components: Optional[Dict[str, float]] = None
    
    # Optional fields
    token_validation_output: Optional[object] = None
    span_validation_output: Optional[object] = None
    final_graph: Optional[BipartiteGraph] = None