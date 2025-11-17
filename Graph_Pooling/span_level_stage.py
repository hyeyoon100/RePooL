import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Set
from data_structures import BipartiteGraph, SpanTriple, RePooLConfig
from Graph_Pooling.triple_encoder import TripleEncoder, encode_token_triples
from Graph_Pooling.triple_scoring import SpanTripleScorer
from Graph_Pooling.aggregation import ValidityAwareAggregation
from Graph_Pooling.llm_alignment import LLMAlignmentModule
from KG_Construction.embeddings import EdgeTypeEmbedding
from Graph_Pooling.triple_extraction import extract_span_triples

# ============================================================================
# Span Triple Extraction
# ============================================================================

# def extract_span_candidate_triples(
#     graph: BipartiteGraph,
# ) -> Tuple[List[SpanTriple], List[int]]:

#     SUBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['subject_of']      # 0
#     OBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['object_of']        # 1
    
#     TOKEN = 0
#     RELATION = 1
#     SPAN = 2
    
#     triples = []
#     edge_refs = []  # Track which edges each triple uses
    
#     # Build adjacency: entity -> [(relation_id, edge_type, edge_idx)]
#     entity_to_relations: Dict[int, List[Tuple[int, int, int]]] = {}
    
#     for edge_idx in range(graph.edge_index.shape[1]):
#         src = graph.edge_index[0, edge_idx].item()
#         dst = graph.edge_index[1, edge_idx].item()
#         edge_type = graph.edge_type[edge_idx].item()
        
#         src_type = graph.node_type[src].item()
#         dst_type = graph.node_type[dst].item()
        
#         # Entity → Relation edges
#         if edge_type in (SUBJECT_OF, OBJECT_OF):
#             if src_type in (TOKEN, SPAN) and dst_type == RELATION:
#                 if src not in entity_to_relations:
#                     entity_to_relations[src] = []
#                 entity_to_relations[src].append((dst, edge_type, edge_idx))
    
#     # Generate triples: (head_entity, relation, tail_entity)
#     for head_id, head_rels in entity_to_relations.items():
#         # Group by relation
#         rel_groups: Dict[int, List[Tuple[int, int]]] = {}  # rel_id -> [(edge_type, edge_idx)]
        
#         for rel_id, edge_type, edge_idx in head_rels:
#             if rel_id not in rel_groups:
#                 rel_groups[rel_id] = []
#             rel_groups[rel_id].append((edge_type, edge_idx))
        
#         # For each relation, find head/tail pairs
#         for rel_id, edges in rel_groups.items():
#             has_subject = any(et == SUBJECT_OF for et, _ in edges)
#             has_object = any(et == OBJECT_OF for et, _ in edges)
            
#             if not (has_subject and has_object):
#                 continue
            
#             # Find tail entities (entities with object_of to this relation)
#             for tail_id, tail_rels in entity_to_relations.items():
#                 if tail_id == head_id:
#                     continue
                
#                 # Check if tail connects to same relation with object_of
#                 tail_to_rel = [(rid, et, eidx) for rid, et, eidx in tail_rels 
#                               if rid == rel_id and et == OBJECT_OF]
                
#                 if tail_to_rel:
#                     # Create triple
#                     triple = SpanTriple(
#                         head=head_id,
#                         relation=rel_id,
#                         tail=tail_id,
#                         score=0.0,
#                     )
#                     triples.append(triple)
                    
#                     # Track edges: subject_of edge + object_of edge
#                     subj_edges = [eidx for et, eidx in edges if et == SUBJECT_OF]
#                     obj_edges = [eidx for _, _, eidx in tail_to_rel]
#                     edge_refs.append((subj_edges[0] if subj_edges else -1,
#                                     obj_edges[0] if obj_edges else -1))
    
#     return triples, edge_refs


# ============================================================================
# Gold Triple Injection
# ============================================================================

def inject_gold_triples(
    triples: List[SpanTriple],
    graph: BipartiteGraph,
    gold_relations: List[List[Tuple[int, int, str, int, int]]],  # Per sample
    relation_labels: List[str],
    word_ids_batch: Optional[List[List[Optional[int]]]] = None,
    preprocessor: Optional[object] = None,
) -> Tuple[List[SpanTriple], List[int]]:

    if not gold_relations:
        return triples, []
    
    device = graph.x.device
    
    # Build span lookup: (start, end) -> span_node_id
    span_lookup: Dict[Tuple[int, int], int] = {}
    if hasattr(graph, 'span_ranges') and hasattr(graph, 'span_node_ids'):
        for span_id, (start, end) in zip(graph.span_node_ids.tolist(), graph.span_ranges):
            span_lookup[(start, end)] = span_id
        
    
    # Build relation lookup: label -> relation_node_id
    rel_label_to_id: Dict[str, int] = {}
    if hasattr(graph, 'relation_gid_to_id'):
        for node_id in range(graph.x.shape[0]):
            if graph.node_type[node_id].item() == 1:  # RELATION
                rel_id = graph.relation_gid_to_id[node_id].item()
                if 0 <= rel_id < len(relation_labels):
                    rel_label_to_id[relation_labels[rel_id]] = node_id
    
    # Existing triples (for deduplication)
    existing = set((t.head, t.relation, t.tail) for t in triples)
    
    injected_indices = []
    
    # Process gold relations
    for sample_idx, sample_rels in enumerate(gold_relations):
        if not sample_rels:
            continue
        
        # Get word_ids for this sample
        # word_ids = word_ids_batch[sample_idx] if word_ids_batch and sample_idx < len(word_ids_batch) else None
        
        for rel_tuple in sample_rels:
            # Parse different formats
            if len(rel_tuple) == 5:
                h_start, h_end, rel_label, t_start, t_end = rel_tuple
            else:
                continue
            
            # Get relation node
            rel_node = rel_label_to_id.get(rel_label)
            if rel_node is None:
                continue
            
            # Get head span
            head_node = span_lookup.get((h_start, h_end))
            if head_node is None:
                continue
            
            # Get tail span
            tail_node = span_lookup.get((t_start, t_end))
            if tail_node is None:
                continue
            
            # Check if exists
            triple_key = (head_node, rel_node, tail_node)
            if triple_key in existing:
                continue
            
            # Inject!
            injected_triple = SpanTriple(
                head=head_node,
                relation=rel_node,
                tail=tail_node,
                score=1.0,
            )
            
            injected_indices.append(len(triples))
            triples.append(injected_triple)
            existing.add(triple_key)
    
    return triples, injected_indices


# ============================================================================
# Edge Removal (for filtered triples)
# ============================================================================

def compute_edges_to_remove(
    all_edge_refs: List[Tuple[int, int]],
    kept_edge_refs: List[Tuple[int, int]],
) -> List[int]:
    # Flatten all edges
    all_edges = set()
    for subj_edge, obj_edge in all_edge_refs:
        if subj_edge >= 0:
            all_edges.add(subj_edge)
        if obj_edge >= 0:
            all_edges.add(obj_edge)
    
    # Flatten kept edges
    kept_edges = set()
    for subj_edge, obj_edge in kept_edge_refs:
        if subj_edge >= 0:
            kept_edges.add(subj_edge)
        if obj_edge >= 0:
            kept_edges.add(obj_edge)
    
    # Remove = all - kept
    to_remove = sorted(all_edges - kept_edges)
    
    return to_remove


def remove_edges_by_indices(
    graph: BipartiteGraph,
    edge_indices_to_remove: List[int],
) -> BipartiteGraph:
    if not edge_indices_to_remove:
        return graph
    
    device = graph.edge_index.device
    num_edges = graph.edge_index.shape[1]
    
    # Create keep mask
    keep_mask = torch.ones(num_edges, dtype=torch.bool, device=device)
    remove_tensor = torch.tensor(edge_indices_to_remove, device=device, dtype=torch.long)
    keep_mask[remove_tensor] = False
    
    # Filter
    graph.edge_index = graph.edge_index[:, keep_mask]
    graph.edge_type = graph.edge_type[keep_mask]
    
    if hasattr(graph, 'edge_attr') and graph.edge_attr is not None:
        graph.edge_attr = graph.edge_attr[keep_mask]
    
    return graph


# ============================================================================
# Span-Level Stage Module
# ============================================================================

class SpanLevelStage(nn.Module):

    def __init__(
        self,
        config: RePooLConfig,
        embeddings,  # RePooLEmbeddings
        relation_labels: List[str],
        preprocessor=None,
    ):
        super().__init__()
        self.config = config
        self.embeddings = embeddings
        self.relation_labels = relation_labels
        self.preprocessor = preprocessor
        
        # Device
        self.device = torch.device(config.device)
        
        # Modules
        # Triple encoder (reuse token encoder architecture)
        edge_type_embeds = embeddings.get_edge_embeddings(
            torch.tensor([0, 1, 2], device=self.device)
        ).to(self.device)
        self.encoder = TripleEncoder(config, edge_type_embeds=edge_type_embeds)
        
        # Span-level scorer (threshold-based)
        self.scorer = SpanTripleScorer(config)
        
        # Aggregation
        self.aggregator = ValidityAwareAggregation(config, level="span")
        
        # LLM alignment (optional)
        if config.openai_api_key:
            self.aligner = LLMAlignmentModule(
                config,
                openai_api_key=config.openai_api_key,
            )
        else:
            self.aligner = None
        
        # Gold injection settings
        self.gold_inject = config.span_gold_inject
        self.gold_inject_warmup = config.span_gold_inject_warmup
        
        # Move to device
        self.to(self.device)
    
    def _should_inject_gold(self, global_step: Optional[int]) -> bool:
        """Check if gold injection should happen."""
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
        gold_relations: Optional[List[List[Tuple[int, int, str, int, int]]]] = None,
        input_text: Optional[List[List[str]]] = None,
        word_ids_batch: Optional[List[List[Optional[int]]]] = None,
        global_step: Optional[int] = None,
        training: bool = True,
    ) -> Tuple[BipartiteGraph, List[SpanTriple], torch.Tensor, Optional[torch.Tensor]]:
 
        device = next(self.parameters()).device
        
        # Device sync
        if graph.x.device != device:
            graph = graph.to(device)
        
        # -------------------------------------------------------------------------
        # 1. Extract span triples
        # -------------------------------------------------------------------------
        triples, edge_refs = extract_span_triples(graph)
        
        if len(triples) == 0:
            empty_loss = torch.tensor(0.0, device=device) if training else None
            return graph, [], torch.empty(0, device=device), empty_loss
        
        # -------------------------------------------------------------------------
        # 2. Gold injection (if warmup)
        # -------------------------------------------------------------------------
        injected_indices = []
        if self._should_inject_gold(global_step) and gold_relations:
            triples, injected_indices = inject_gold_triples(
                triples,
                graph,
                gold_relations,
                self.relation_labels,
                word_ids_batch=word_ids_batch,  
                preprocessor=self.preprocessor,  
            )
        
        # Create force keep mask
        force_keep_mask = None
        if injected_indices:
            force_keep_mask = torch.zeros(len(triples), dtype=torch.bool, device=device)
            force_keep_mask[torch.tensor(injected_indices, device=device)] = True
        
        # -------------------------------------------------------------------------
        # 3. Encode triples
        # -------------------------------------------------------------------------
        # Get embeddings
        TOKEN = 0
        RELATION = 1
        SPAN = 2
        
        token_mask = (graph.node_type == TOKEN)
        relation_mask = (graph.node_type == RELATION)
        span_mask = (graph.node_type == SPAN)
        
        # Extract triple components
        head_ids = torch.tensor([t.head for t in triples], device=device, dtype=torch.long)
        rel_ids = torch.tensor([t.relation for t in triples], device=device, dtype=torch.long)
        tail_ids = torch.tensor([t.tail for t in triples], device=device, dtype=torch.long)
        
        # Get embeddings (heads/tails can be token or span)
        head_embeds = graph.x[head_ids]
        rel_embeds = graph.x[rel_ids]
        tail_embeds = graph.x[tail_ids]
        
        # Encode
        triple_embeds = self.encoder(head_embeds, rel_embeds, tail_embeds)
        
        # -------------------------------------------------------------------------
        # 4. Score & filter
        # -------------------------------------------------------------------------
        # Force keep gold triples
        force_keep_mask = None
        if injected_indices:
            force_keep_mask = torch.zeros(len(triples), dtype=torch.bool, device=device)
            force_keep_mask[torch.tensor(injected_indices, device=device)] = True
        
        filtered_triples, scores, top_indices = self.scorer(
            triple_embeds=triple_embeds,
            triples=triples,
            training=training,
            force_keep_mask=force_keep_mask,
            global_step=global_step,
            injected_indices=injected_indices,
        )

        filtered_scores = scores[top_indices]
        
        # -------------------------------------------------------------------------
        # 5. Remove low-scoring edges
        # -------------------------------------------------------------------------
        kept_edge_refs = [edge_refs[i] for i in top_indices.tolist() if i < len(edge_refs)]
        edges_to_remove = compute_edges_to_remove(edge_refs, kept_edge_refs)
        graph = remove_edges_by_indices(graph, edges_to_remove)
        
        # -------------------------------------------------------------------------
        # 6. Aggregation
        # -------------------------------------------------------------------------
        top_triple_embeds = triple_embeds[top_indices]
        top_scores = scores[top_indices]
        
        graph = self.aggregator(
            graph=graph,
            filtered_triples=filtered_triples,
            triple_embeds=top_triple_embeds,
            scores=top_scores,
        )
        
        # -------------------------------------------------------------------------
        # 7. LLM alignment
        # -------------------------------------------------------------------------
        loss_align = torch.tensor(0.0, device=device, dtype=torch.float32)
        
        if training and self.aligner and input_text is not None:
            try:
                loss_align, align_stats = self.aligner(
                    graph=graph,
                    filtered_triples=filtered_triples,
                    triple_embeds=top_triple_embeds,
                    scores=top_scores,
                    all_triples=triples,
                    all_triple_embeds=triple_embeds,
                    all_scores=scores,
                    input_text=input_text,
                    level="span",
                    relation_labels=self.relation_labels,
                )
            except Exception as e:
                print(f"[Warning] Span-level alignment failed: {e}")
        
        # -------------------------------------------------------------------------
        # Total loss
        # -------------------------------------------------------------------------
        total_loss = loss_align if training else None
        
        return graph, filtered_triples, filtered_scores, total_loss