import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Union
from sentence_transformers import SentenceTransformer
from data_structures import BipartiteGraph, TokenTriple, SpanTriple, RePooLConfig
import random
from openai import OpenAI
from dotenv import load_dotenv
import os



# ============================================================================
# Text Encoder (Sentence-BERT)
# ============================================================================

class TextEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "all-mpnet-base-v2",
        normalize: bool = True,
    ):
        super().__init__()
        self.model = SentenceTransformer(model_name)
        self.model.eval()  # Frozen
        self.normalize = normalize
        
        # Lazy projection layer (if target_dim != model_dim)
        self.projection: Optional[nn.Linear] = None
    
    def forward(
        self,
        sentences: List[List[str]],  # List of token lists
        target_dim: Optional[int] = None,
    ) -> torch.Tensor:
        # 1. Flatten to single string
        text = " ".join(" ".join(sent) for sent in sentences if sent)
        
        # 2. Encode (frozen)
        with torch.no_grad():
            emb = self.model.encode(
                text,
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=False,  # Normalize later
            )
        
        # 3. Project if needed
        if target_dim is not None and emb.shape[-1] != target_dim:
            in_dim = emb.shape[-1]
            if (self.projection is None 
                or self.projection.in_features != in_dim 
                or self.projection.out_features != target_dim):
                self.projection = nn.Linear(in_dim, target_dim, bias=False)
            
            emb = self.projection(emb)
        
        # 4. Normalize (optional)
        if self.normalize:
            emb = F.normalize(emb, p=2, dim=-1)
        
        return emb  # [D]


# ============================================================================
# Triple Verbalization
# ============================================================================
def get_node_text(graph: BipartiteGraph, node_id: int) -> str:
    # Check if graph has node_texts metadata
    if hasattr(graph, 'node_texts') and graph.node_texts is not None:
        if 0 <= node_id < len(graph.node_texts):
            return graph.node_texts[node_id]
    
    # Check node type
    node_type = graph.node_type[node_id].item()
    
    TOKEN = 0
    RELATION = 1
    SPAN = 2
    
    if node_type == TOKEN:
        # Try to get token text from token_flat_to_gid reverse lookup
        if hasattr(graph, 'token_gid_to_flat') and graph.token_gid_to_flat is not None:
            flat_idx = graph.token_gid_to_flat[node_id].item()
            if flat_idx >= 0 and hasattr(graph, 'tokens') and graph.tokens is not None:
                if flat_idx < len(graph.tokens):
                    return graph.tokens[flat_idx]
        
        return f"Token_{node_id}"
    
    elif node_type == RELATION:
        # Relation node
        if hasattr(graph, 'relation_gid_to_id') and graph.relation_gid_to_id is not None:
            rel_id = graph.relation_gid_to_id[node_id].item()
            if rel_id >= 0 and hasattr(graph, 'relation_labels') and graph.relation_labels is not None:
                if rel_id < len(graph.relation_labels):
                    return graph.relation_labels[rel_id]
        
        return f"Relation_{node_id}"
    
    elif node_type == SPAN:
        # Span node
        return f"Span_{node_id}"
    
    else:
        return f"Node_{node_id}"


def verbalize_token_triples(
    triples: List[TokenTriple],
    graph: BipartiteGraph,
) -> str:
    if not triples:
        return "No valid token-level triples found."
    
    from KG_Construction.embeddings import EdgeTypeEmbedding
    
    SUBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['subject_of']      # 0
    OBJECT_OF = EdgeTypeEmbedding.EDGE_TYPES['object_of']        # 1
    COMPOUND_WITH = EdgeTypeEmbedding.EDGE_TYPES['compound_with']  # 2
    
    verbalized = []
    for triple in triples:
        # Get node text (from graph metadata)
        head_text = get_node_text(graph, triple.head)
        tail_text = get_node_text(graph, triple.tail)
        
        # Verbalize based on edge type
        if triple.relation == SUBJECT_OF:
            verbalized.append(f"{head_text} can be the subject of {tail_text}")
        elif triple.relation == OBJECT_OF:
            verbalized.append(f"{head_text} can be the object of {tail_text}")
        elif triple.relation == COMPOUND_WITH:
            verbalized.append(f"{head_text} can compound with {tail_text}")
        else:
            verbalized.append(f"{head_text} relates to {tail_text}")
    
    return "\n".join(verbalized)


def verbalize_span_triples(
    triples: List[SpanTriple],
    graph: BipartiteGraph,
    relation_labels: List[str],
    relation_phrase_map: Optional[Dict[str, str]] = None,
) -> str:

    if not triples:
        return "No valid span-level triples found."
    
    verbalized = []
    for triple in triples:
        head_text = get_node_text(graph, triple.head)
        tail_text = get_node_text(graph, triple.tail)
        
        # Get relation label
        rel_id = triple.relation
        rel_label = relation_labels[rel_id] if rel_id < len(relation_labels) else f"REL_{rel_id}"
        
        # Get natural phrase
        if relation_phrase_map and rel_label in relation_phrase_map:
            phrase = relation_phrase_map[rel_label]
        else:
            phrase = rel_label.replace("_", " ").replace("-", " ").lower()
        
        verbalized.append(f"{head_text} {phrase} {tail_text}")
    
    return "\n".join(verbalized)



# ============================================================================
# LLM Preference Query
# ============================================================================

def ask_llm_preference(
    client,  # OpenAI client
    model: str,
    input_text: str,
    summary_a: str,
    summary_b: str,
    temperature: float = 0.0,
    max_input_chars: int = 6000,
) -> str:
    """
    Query LLM to select preferred summary (A or B).
    
    Returns:
        "A" or "B"
    """
    # Truncate input if too long
    if len(input_text) > max_input_chars:
        input_text = input_text[:max_input_chars] + " ..."
    
    system_prompt = (
        "You are a rigorous evaluator of relational triples. "
        "Your task is to decide which candidate summary (A or B) "
        "better preserves the semantic relationships from the INPUT text. "
        "Rules:\n"
        "- Base your judgment primarily on the INPUT text.\n"
        "- Focus on whether entity spans and their relations are coherent and aligned.\n"
        "- Output EXACTLY one character: 'A' or 'B'. No explanation.\n"
        "- If both are equally good, default to 'A'.\n"
    )
    
    user_prompt = (
        f"INPUT:\n{input_text}\n\n"
        f"SUMMARY A:\n{summary_a}\n\n"
        f"SUMMARY B:\n{summary_b}\n\n"
        "Answer with A or B only."
    )
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=1,
        )
        
        answer = response.choices[0].message.content.strip().upper()
        
        # Parse
        if answer and answer[0] in ("A", "B"):
            return answer[0]
        
        return "A"  # Fallback
        
    except Exception as e:
        print(f"[LLM Preference] API call failed: {e}")
        return "A"  # Fallback


# ============================================================================
# LLM Alignment Module
# ============================================================================

class LLMAlignmentModule(nn.Module):
    def __init__(
        self,
        config: RePooLConfig,
        openai_api_key: Optional[str] = None,
        openai_model: str = "gpt-4o-mini",
    ):
        super().__init__()
        self.config = config
        self.M = config.llm_alignment_sample_size  # e.g., 6
        self.detach_scores = config.llm_alignment_detach_scores
        self.normalize_readout = config.llm_alignment_normalize_readout
        
        # Text encoder
        self.text_encoder = TextEncoder(
            model_name=config.relation_encoder,  # Reuse same model
            normalize=True,
        )
        
        # OpenAI client (optional)
        self.openai_client = None
        self.openai_model = openai_model
        if openai_api_key:
            self.openai_client = OpenAI(api_key=openai_api_key)
    
    def _unique_disjoint(
        self,
        top_indices: torch.Tensor,
        bottom_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = top_indices.device
        top_u = torch.unique(top_indices)
        bot_u = torch.unique(bottom_indices)
        
        if top_u.numel() == 0 or bot_u.numel() == 0:
            return top_u, bot_u
        
        # Remove overlap from bottom
        mask = ~torch.isin(bot_u, top_u)
        bot_u = bot_u[mask]
        
        return top_u.to(device), bot_u.to(device)
    
    def _sample_without_replacement(
        self,
        pool: torch.Tensor,
        m: int,
        rng: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        if pool.numel() == m:
            return pool
        
        perm = torch.randperm(pool.numel(), generator=rng, device=pool.device)[:m]
        return pool[perm]
    
    def _readout(
        self,
        indices: torch.Tensor,
        scores: torch.Tensor,
        embeds: torch.Tensor,
    ) -> torch.Tensor:
        device = embeds.device
        D = embeds.shape[1]
        
        if indices.numel() == 0:
            return torch.zeros(D, device=device)
        
        # Index select
        selected_scores = scores[indices]
        selected_embeds = embeds[indices]
        
        # Detach scores if needed
        if self.detach_scores:
            selected_scores = selected_scores.detach()
        
        # Weighted sum
        z = torch.sum(selected_scores.unsqueeze(-1) * selected_embeds, dim=0)
        
        # Safety
        z = torch.nan_to_num(z, nan=0.0)
        
        # Normalize (optional)
        if self.normalize_readout and z.norm() > 1e-6:
            z = F.normalize(z, p=2, dim=-1)
        
        return z
    
    def forward(
        self,
        graph: BipartiteGraph,
        filtered_triples: List[Union[TokenTriple, SpanTriple]],
        triple_embeds: torch.Tensor,  # [K_top, D]
        scores: torch.Tensor,         # [K_top]
        all_triples: List[Union[TokenTriple, SpanTriple]],
        all_triple_embeds: torch.Tensor,  # [R, D]
        all_scores: torch.Tensor,    # [R]
        input_text: List[List[str]],
        level: str = "token",
        relation_labels: Optional[List[str]] = None,
        relation_phrase_map: Optional[Dict[str, str]] = None,
    ) -> Tuple[torch.Tensor, Dict]:

        device = triple_embeds.device
        D = triple_embeds.shape[1]
        
        # 1. Encode input text
        text_emb = self.text_encoder(input_text, target_dim=D).to(device)
        if text_emb.dim() == 2:
            text_emb = text_emb.squeeze(0)
        
        # 2. Get top/bottom indices
        # Top: filtered triples (already top-K)
        top_indices = torch.arange(len(filtered_triples), device=device)
        
        # Bottom: lowest-scoring triples from all_triples
        num_bottom = min(len(all_triples) - len(filtered_triples), len(filtered_triples))
        if num_bottom <= 0:
            # Not enough bottom triples
            return torch.tensor(0.0, device=device), {"pairs": 0}
        
        _, bottom_indices = torch.topk(all_scores, k=num_bottom, largest=False)
        
        # 3. Ensure disjoint
        top_u, bot_u = self._unique_disjoint(top_indices, bottom_indices)
        
        # 4. Determine effective M
        M_eff = min(self.M, top_u.numel(), bot_u.numel())
        if M_eff <= 0:
            return torch.tensor(0.0, device=device), {"pairs": 0, "M_eff": 0}
        
        # 5. Sample from each pool
        rng = torch.Generator(device=device).manual_seed(random.randint(0, 2**32 - 1))
        A_idx = self._sample_without_replacement(top_u, M_eff, rng)
        B_idx = self._sample_without_replacement(bot_u, M_eff, rng)
        
        # 6. Verbalize
        A_triples = [filtered_triples[i] for i in A_idx.tolist()]
        B_triples = [all_triples[i] for i in B_idx.tolist()]
        
        if level == "token":
            summary_a = verbalize_token_triples(A_triples, graph)
            summary_b = verbalize_token_triples(B_triples, graph)
        else:  # span
            summary_a = verbalize_span_triples(A_triples, graph, relation_labels, relation_phrase_map)
            summary_b = verbalize_span_triples(B_triples, graph, relation_labels, relation_phrase_map)
        
        # 7. Query LLM (if available)
        prefer_top = True  # Default
        if self.openai_client:
            input_text_str = " ".join(" ".join(s) for s in input_text)
            llm_pref = ask_llm_preference(
                self.openai_client,
                self.openai_model,
                input_text_str,
                summary_a,
                summary_b,
            )
            prefer_top = (llm_pref == "A")
        
        # 8. Assign preferred/dispreferred
        pref_idx, dispref_idx = (A_idx, B_idx) if prefer_top else (B_idx, A_idx)
        
        # 9. Readout
        z_pref = self._readout(pref_idx, all_scores, all_triple_embeds)
        z_dispref = self._readout(dispref_idx, all_scores, all_triple_embeds)
        
        # 10. BPR loss
        cos_pref = F.cosine_similarity(text_emb, z_pref, dim=0)
        cos_dispref = F.cosine_similarity(text_emb, z_dispref, dim=0)
        
        loss = -torch.log(torch.sigmoid(cos_pref - cos_dispref) + 1e-12)
        
        # Stats
        stats = {
            "pairs": 1,
            "M_eff": M_eff,
            "cos_pref": cos_pref.item(),
            "cos_dispref": cos_dispref.item(),
            "prefer_top": prefer_top,
        }
        
        return loss, stats