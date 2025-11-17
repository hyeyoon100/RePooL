import torch
import torch.nn as nn
from typing import List, Tuple, Optional, Dict

from data_structures import SubwordBatch, BipartiteGraph, RePooLConfig, RePooLOutput
from KG_Construction.embeddings import RePooLEmbeddings
from KG_Construction.prefiltering import TokenPrefilter, create_token_prefilter_labels
from KG_Construction.build_graph import build_dual_view_graph
from Graph_Pooling.token_level_stage import TokenLevelStage
from Graph_Pooling.span_composition import SpanCompositionModule
from Graph_Pooling.span_level_stage import SpanLevelStage
from Prediction.prediction import (
    NERPredictor,
    REPredictor,
    extract_ner_predictions,
    extract_re_predictions,
    compute_ner_loss,
    compute_re_loss,
)


class RePooLModel(nn.Module):
    def __init__(
        self,
        config: RePooLConfig,
        relation_labels: List[str],
        entity_labels: List[str],
        preprocessor=None,
    ):

        super().__init__()
        self.config = config
        self.relation_labels = relation_labels
        self.entity_labels = entity_labels
        self.preprocessor = preprocessor
        
        # Entity label mapping
        self.entity_label_to_id = {label: i for i, label in enumerate(entity_labels)}
        self.num_entity_types = len(entity_labels)
        
        # Device
        self.device = torch.device(config.device)
        
        # =========================================================================
        # 1. Embeddings
        # =========================================================================
        self.embeddings = RePooLEmbeddings(
            config=config,
            relation_labels=relation_labels,
        )
        
        # =========================================================================
        # 2. Token Prefiltering
        # =========================================================================
        self.token_prefilter = TokenPrefilter(config)
        
        # =========================================================================
        # 3. Token-Level Stage
        # =========================================================================
        self.token_stage = TokenLevelStage(
            config=config,
            embeddings=self.embeddings,
        )
        
        # =========================================================================
        # 4. Span Composition
        # =========================================================================
        self.span_composer = SpanCompositionModule(
            config=config,
            preprocessor=preprocessor,
        )
        
        # =========================================================================
        # 5. Span-Level Stage
        # =========================================================================
        self.span_stage = SpanLevelStage(
            config=config,
            embeddings=self.embeddings,
            relation_labels=relation_labels,
            preprocessor=preprocessor,
        )
        
        # =========================================================================
        # 6. Prediction Heads
        # =========================================================================
        self.ner_predictor = NERPredictor(
            config=config,
            num_entity_types=self.num_entity_types,
        )
        
        self.re_predictor = REPredictor(config=config)
        
        # Move to device
        self.to(self.device)
    
    def forward(
        self,
        batch: SubwordBatch,
        global_step: Optional[int] = None,
        training: bool = True,
    ) -> RePooLOutput:
        device = self.device
        
        # =====================================================================
        # 1. Dual-View KG Construction
        # =====================================================================
        graph, loss_token_prefilter = build_dual_view_graph(
            batch=batch,
            embeddings=self.embeddings,
            prefilter=self.token_prefilter,
            config=self.config,
            training=training,
        )
        
        graph = graph.to(device)
        
        # =====================================================================
        # 2. Token-Level Stage
        # =====================================================================
        # Prepare input text for LLM alignment
        input_text = batch.tokens if hasattr(batch, 'tokens') else None
        
        graph, token_triples, token_scores, loss_token_align = self.token_stage(
            graph=graph,
            input_text=input_text,
            training=training,
        )
        
        # =====================================================================
        # 3. Span Composition
        # =====================================================================
        graph, loss_span_prefilter = self.span_composer(
            graph=graph,
            gold_spans=batch.gold_ner,
            global_step=global_step,
            training=training,
        )
        
        # =====================================================================
        # 4. Span-Level Stage
        # =====================================================================
        graph, span_triples, span_scores, loss_span_align = self.span_stage(
            graph=graph,
            gold_relations=batch.gold_relations,
            input_text=input_text,
            word_ids_batch=batch.word_ids,
            global_step=global_step,
            training=training,
        )
        
        # =====================================================================
        # 5. NER Prediction
        # =====================================================================
        # Get span embeddings
        SPAN = 2
        span_mask = (graph.node_type == SPAN)
        span_embeds = graph.x[span_mask]  # [N_spans, D]
        
        # Predict entity types
        ner_logits = self.ner_predictor(span_embeds)  # [N_spans, num_types]
        
        # Extract predictions
        predicted_entities = extract_ner_predictions(
            graph=graph,
            ner_logits=ner_logits,
            entity_labels=self.entity_labels,
            threshold=0.0,
        )
        
        # =====================================================================
        # 6. RE Prediction
        # =====================================================================
        # Already done in span_stage
        predicted_relations = extract_re_predictions(
            filtered_triples=span_triples,
            graph=graph,
            relation_labels=self.relation_labels,
            threshold=0.5,
        )
        
        # =====================================================================
        # 7. Loss Computation
        # =====================================================================
        loss_ner = torch.tensor(0.0, device=device)
        loss_re = torch.tensor(0.0, device=device)
        
        if training:
            # NER loss
            loss_ner = compute_ner_loss(
                ner_logits=ner_logits,
                gold_ner=batch.gold_ner,
                graph=graph,
                entity_label_to_id=self.entity_label_to_id,
                none_weight=self.config.ner_none_weight,
            )
            
            # RE loss
            loss_re = compute_re_loss(
                triple_scores=span_scores,
                triples=span_triples,
                gold_relations=batch.gold_relations,
                graph=graph,
                relation_labels=self.relation_labels,
                pos_weight=self.config.re_pos_weight,
            )
        
        # =====================================================================
        # 8. Total Loss
        # =====================================================================
        if training:
            total_loss = (
                self.config.w_token_prefilter * loss_token_prefilter +
                self.config.w_token_align * loss_token_align +
                self.config.w_span_prefilter * loss_span_prefilter +
                self.config.w_span_align * loss_span_align +
                self.config.w_ner * loss_ner +
                self.config.w_re * loss_re
            )
            
            # Handle None losses
            loss_token_prefilter = loss_token_prefilter if loss_token_prefilter is not None else torch.tensor(0.0, device=device)
            loss_token_align = loss_token_align if loss_token_align is not None else torch.tensor(0.0, device=device)
            loss_span_prefilter = loss_span_prefilter if loss_span_prefilter is not None else torch.tensor(0.0, device=device)
            loss_span_align = loss_span_align if loss_span_align is not None else torch.tensor(0.0, device=device)
            loss_ner = loss_ner if loss_ner is not None else torch.tensor(0.0, device=device)
            loss_re = loss_re if loss_re is not None else torch.tensor(0.0, device=device)
  
            total_loss = (
                self.config.w_token_prefilter * loss_token_prefilter +
                self.config.w_token_align * loss_token_align +  
                self.config.w_span_prefilter * loss_span_prefilter +
                self.config.w_span_align * loss_span_align +  
                self.config.w_ner * loss_ner +
                self.config.w_re * loss_re
            )
            
            loss_components = {
                'token_prefilter': loss_token_prefilter.item(),
                'token_align': loss_token_align.item(),
                'span_prefilter': loss_span_prefilter.item(),
                'span_align': loss_span_align.item(),
                'ner': loss_ner.item(),
                're': loss_re.item(),
                'total': total_loss.item(),
            }
        else:
            total_loss = None
            loss_components = None
        
        # =====================================================================
        # 9. Return
        # =====================================================================
        return RePooLOutput(
            # Token-level
            token_triples=token_triples,
            token_validation_output=None,  # Optional
            
            # Span-level
            span_triples=span_triples,
            span_validation_output=None,  # Optional
            
            # Predictions
            predicted_entities=predicted_entities,
            predicted_relations=predicted_relations,
            
            # Logits/scores
            ner_logits=ner_logits,
            re_scores=span_scores,
            
            # Loss
            loss=total_loss,
            loss_components=loss_components,
            
            # Final graph
            final_graph=graph,
        )