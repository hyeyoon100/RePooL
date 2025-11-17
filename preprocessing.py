from typing import List, Tuple, Optional
import torch
from transformers import AutoTokenizer
from data_structures import WordLevelSample, SubwordBatch


class DataPreprocessor:
    def __init__(self, tokenizer_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        # Ensure padding token exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def word_to_subword_index(
        self,
        word_idx: int,
        word_ids: List[Optional[int]],
        mode: str = "first"  # "first", "last", "all"
    ) -> Optional[int]:

        indices = [i for i, wid in enumerate(word_ids) if wid == word_idx]
        
        if not indices:
            return None
        
        if mode == "first":
            return indices[0]
        elif mode == "last":
            return indices[-1]
        elif mode == "all":
            return indices
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    def convert_word_span_to_subword(
        self,
        word_start: int,
        word_end: int,  # inclusive in input
        word_ids: List[Optional[int]],
    ) -> Optional[Tuple[int, int]]:

        # Find first subword of word_start
        sw_start = self.word_to_subword_index(word_start, word_ids, mode="first")
        # Find last subword of word_end
        sw_end_last = self.word_to_subword_index(word_end, word_ids, mode="last")
        
        if sw_start is None or sw_end_last is None:
            return None
        
        # Convert to end-exclusive
        sw_end = sw_end_last + 1
        
        return (sw_start, sw_end)
    
    def process_sample(
        self,
        sample: WordLevelSample,
        max_length: int = 512
    ) -> SubwordBatch:

        all_words = []
        word_to_sent = [] 
        word_offset_in_sent = []  
        
        for sent_idx, sent in enumerate(sample.sentences):
            for word_idx, word in enumerate(sent):
                all_words.append(word)
                word_to_sent.append(sent_idx)
                word_offset_in_sent.append(word_idx)
        
        encoding = self.tokenizer(
            all_words,
            is_split_into_words=True,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            padding=False,  
            return_tensors=None  
        )
        
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        word_ids = encoding.word_ids()  # [L] - None for [CLS], [SEP]

        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        
        # Convert gold NER (word → subword)
        gold_ner_subword = []
        for start_word, end_word, label in sample.ner[0]:
            span_sub = self.convert_word_span_to_subword(start_word, end_word, word_ids)
            if span_sub:
                gold_ner_subword.append((span_sub[0], span_sub[1], label))
        
        # Convert gold relations (word → subword)
        gold_relations_subword = []
        for h_start_word, h_end_word, t_start_word, t_end_word, rel_label in (sample.relations[0] if sample.relations else []):
            h_span_sub = self.convert_word_span_to_subword(h_start_word, h_end_word, word_ids)
            t_span_sub = self.convert_word_span_to_subword(t_start_word, t_end_word, word_ids)
            
            if h_span_sub and t_span_sub:
                gold_relations_subword.append((
                    h_span_sub[0], h_span_sub[1],
                    rel_label,
                    t_span_sub[0], t_span_sub[1],
                ))
        
        # 6. Batch 구성 (단일 샘플이지만 [B=1, L] 형태)
        return SubwordBatch(
            input_ids=torch.tensor([input_ids]),
            attention_mask=torch.tensor([attention_mask]),
            # word_ids=[word_ids],
            seq_lengths=torch.tensor([len(input_ids)]),
            gold_ner=[gold_ner_subword],
            gold_relations=[gold_relations_subword],
            word_ids=[word_ids],
            tokens=[tokens],
            doc_keys=[sample.doc_key]
        )
    
    def collate_fn(self, samples: List[WordLevelSample]) -> SubwordBatch:

        if len(samples) == 1:
            return self.process_sample(samples[0])
        
        # 각 샘플을 개별 처리
        batches = [self.process_sample(s) for s in samples]

        # Concatenate inputs
        input_ids = torch.cat([b.input_ids for b in batches], dim=1)
        attention_mask = torch.cat([b.attention_mask for b in batches], dim=1)
        
        # Concatenate word_ids and tokens
        word_ids_batch = []
        tokens_batch = []
        for b in batches:
            word_ids_batch.extend(b.word_ids)
            tokens_batch.extend(b.tokens)
        
        # Convert gold annotations to batch-level indices
        gold_ner_batch = []
        gold_relations_batch = []
        
        cumulative_offset = 0
        
        for batch_idx, batch in enumerate(batches):
            # NER: Add offset
            ner_with_offset = []
            for start, end, label in batch.gold_ner[0]:
                ner_with_offset.append((
                    start + cumulative_offset,
                    end + cumulative_offset,
                    label
                ))
            gold_ner_batch.append(ner_with_offset)
            
            # Relations: Add offset
            rels_with_offset = []
            for h_start, h_end, rel_label, t_start, t_end in batch.gold_relations[0]:
                rels_with_offset.append((
                    h_start + cumulative_offset,
                    h_end + cumulative_offset,
                    rel_label,
                    t_start + cumulative_offset,
                    t_end + cumulative_offset,
                ))
            gold_relations_batch.append(rels_with_offset)
            
            # Update offset
            num_tokens = sum(1 for wid in batch.word_ids[0] if wid is not None)
            cumulative_offset += num_tokens
        
        return SubwordBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            gold_ner=gold_ner_batch,
            gold_relations=gold_relations_batch,
            word_ids=word_ids_batch,
            tokens=tokens_batch,
        )