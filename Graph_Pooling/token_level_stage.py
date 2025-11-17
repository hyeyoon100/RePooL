import torch
import torch.nn as nn
from typing import Tuple, Optional, List
from data_structures import BipartiteGraph, RePooLConfig, TokenTriple
from KG_Construction.embeddings import RePooLEmbeddings
from Graph_Pooling.triple_extraction import extract_token_triples
from Graph_Pooling.triple_encoder import TripleEncoder, encode_token_triples
from Graph_Pooling.triple_scoring import TokenTripleScorer
from Graph_Pooling.aggregation import ValidityAwareAggregation
from Graph_Pooling.llm_alignment import LLMAlignmentModule


class TokenLevelStage(nn.Module):
    def __init__(
        self,
        config: RePooLConfig,
        embeddings: RePooLEmbeddings,
    ):
        super().__init__()
        self.config = config
        self.embeddings = embeddings
        
        # Get edge type embeddings 
        self.device = torch.device(config.device)

        edge_type_embeds = embeddings.get_edge_embeddings(
            torch.tensor([0, 1, 2], device=self.device)
        ).to(self.device)  # [3, D] - subject_of, object_of, compound_with
        
        # Initialize modules
        self.encoder = TripleEncoder(config, edge_type_embeds=edge_type_embeds)
        self.scorer = TokenTripleScorer(config)
        self.to(self.device)

        self.aggregator = ValidityAwareAggregation(config, level="token")

        if config.openai_api_key:
            self.aligner = LLMAlignmentModule(
                config,
                openai_api_key=config.openai_api_key,
            )
        else:
            self.aligner = None

        self.to(self.device)
    
    def forward(
        self,
        graph: BipartiteGraph,
        input_text: Optional[List[List[str]]] = None,
        training: bool = True,
    ) -> Tuple[BipartiteGraph, List[TokenTriple], torch.Tensor, Optional[torch.Tensor]]:

        device = next(self.parameters()).device
        if graph.x.device != device:
            graph = graph.to(device)
        
        # -------------------------------------------------------------------------
        # 1. Extract token triples
        # -------------------------------------------------------------------------
        triples, edge_indices = extract_token_triples(graph)
        
        if len(triples) == 0:
            empty_loss = torch.tensor(0.0, device=device) if training else None
            return graph, [], torch.empty(0, device=device), empty_loss
        
        # -------------------------------------------------------------------------
        # 2. Encode triples
        # -------------------------------------------------------------------------
        triple_embeds = encode_token_triples(triples, graph, self.encoder)

        # -------------------------------------------------------------------------
        # 3. Score & filter (Top-K)
        # -------------------------------------------------------------------------
        filtered_triples, scores, top_indices = self.scorer(
            triple_embeds=triple_embeds,
            triples=triples,
            training=training,
        )

        # -------------------------------------------------------------------------
        # 4. Validity-aware aggregation 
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
        # 5. LLM alignment 
        # -------------------------------------------------------------------------
        loss_align = torch.tensor(0.0, device=device)
        
        if training and self.aligner and input_text:
            loss_align, align_stats = self.aligner(
                graph=graph,
                filtered_triples=filtered_triples,
                triple_embeds=top_triple_embeds,
                scores=top_scores,
                all_triples=triples,
                all_triple_embeds=triple_embeds,
                all_scores=scores,
                input_text=input_text,
                level="token",
            )


        total_loss = loss_align if training else None

        return graph, filtered_triples, scores, total_loss