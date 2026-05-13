"""Thin wrapper around Qwen2.5-Omni for the four tasks."""

from __future__ import annotations
import re
from typing import Optional
import numpy as np

_STOP_MARKERS = ("Human:", "Assistant:", "User:", "Qwen:")

def postprocess_text(text: str, task: str) -> str:
    t = text.strip()
    for marker in _STOP_MARKERS:
        if marker in t:
            t = t.split(marker)[0].strip()
    t = t.split("\n")[0].strip()
    t = t.strip('"').strip("'").strip()

    if task == "asr":
        t = re.sub(r"[^\w\s]", "", t)
        t = re.sub(r"\s+", " ", t).strip().upper()
    elif task in {"ser", "vsc"}:
        t = t.lower().strip(".")
    return t


class QwenOmniRunner:
    """Lazily loads the model so test-time-only scripts (e.g. sampling) don't pay GPU cost."""

    DEFAULT_MODEL = "Qwen/Qwen2.5-Omni-7B"

    def __init__(self, model_name: str = DEFAULT_MODEL, device_map: str = "auto"):
        self.model_name = model_name
        self.device_map = device_map
        self._model = None
        self._processor = None

    def load(self) -> None:
        if self._model is not None:
            return
        import torch  # noqa: F401
        from transformers import (
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        self._processor = Qwen2_5OmniProcessor.from_pretrained(self.model_name)
        self._model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            self.model_name,
            torch_dtype="auto",
            device_map=self.device_map,
        )
        self._model.eval()

    @property
    def model(self):
        self.load()
        return self._model

    @property
    def processor(self):
        self.load()
        return self._processor

    def generate(
        self,
        messages: list[dict],
        task: str,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: Optional[float] = None,
        use_constrained_decoding: bool = True,
    ) -> str:
        import torch
        from transformers import LogitsProcessor, LogitsProcessorList
        from ..config import TASKS

        self.load()
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        ).to(self._model.device)

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": 1.1 
        }
        if do_sample:
            gen_kwargs["do_sample"] = True
            if temperature is not None:
                gen_kwargs["temperature"] = temperature

        if use_constrained_decoding:
            tokenizer = self._processor.tokenizer
            eos_id = tokenizer.eos_token_id
            labels = TASKS[task].labels
            allowed_seqs = []
            for label in labels:
                variants = [label, " " + label, label.capitalize(), " " + label.capitalize()]
                for variant in variants:
                    seq = tokenizer.encode(variant, add_special_tokens=False)
                    if seq not in allowed_seqs:
                        allowed_seqs.append(seq)
            
            input_len = inputs["input_ids"].shape[1]

            class PrefixConstrainedLogitsProcessor(LogitsProcessor):
                def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
                    mask = torch.full_like(scores, -float("inf"))
                    
                    for b in range(input_ids.shape[0]):
                        generated_tokens = input_ids[b, input_len:].tolist()
                        step = len(generated_tokens)
                        
                        valid_next_tokens = set()
                        can_eos = False
                        
                        for seq in allowed_seqs:
                            if len(seq) > step:
                                if seq[:step] == generated_tokens:
                                    valid_next_tokens.add(seq[step])
                            elif len(seq) == step:
                                if seq == generated_tokens:
                                    can_eos = True
                                    
                        if valid_next_tokens:
                            for t_id in valid_next_tokens:
                                mask[b, t_id] = scores[b, t_id]
                        
                        if can_eos and eos_id is not None:
                            mask[b, eos_id] = scores[b, eos_id]
                            
                        if not valid_next_tokens and not can_eos and eos_id is not None:
                            mask[b, eos_id] = scores[b, eos_id]
                            
                    return mask

            processors = LogitsProcessorList([PrefixConstrainedLogitsProcessor()])
            gen_kwargs["logits_processor"] = processors

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        gen_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        raw = self._processor.batch_decode(
            gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return postprocess_text(raw, task)
    
    def generate_cd(
        self,
        messages_pos: list[dict],
        messages_neg: list[dict],
        task: str,
        alpha: float = 0.5,
        max_new_tokens: int = 64,
        min_new_tokens: int = 2,
        use_constrained_decoding: bool = True,
    ) -> str:

        """Auto-regressive Contrastive Decoding."""
        import torch
        from ..config import TASKS

        self.load()
        tokenizer = self._processor.tokenizer
        eos_id = tokenizer.eos_token_id
        device = self._model.device

        allowed_seqs = []
        if use_constrained_decoding:
            labels = TASKS[task].labels
            for label in labels:
                variants = [label, " " + label, label.capitalize(), " " + label.capitalize()]
                for variant in variants:
                    seq = tokenizer.encode(variant, add_special_tokens=False)
                    if seq not in allowed_seqs:
                        allowed_seqs.append(seq)

        inputs_pos = self._processor.apply_chat_template(
            messages_pos, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", padding=True,
        ).to(device)
        inputs_neg = self._processor.apply_chat_template(
            messages_neg, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", padding=True,
        ).to(device)

        attn_pos = inputs_pos["attention_mask"]
        attn_neg = inputs_neg["attention_mask"]

        generated_tokens: list[int] = []
        past_pos = None
        past_neg = None
        next_token_id = None

        for step in range(max_new_tokens):
            with torch.no_grad():
                if step == 0:
                    out_pos = self._model(**inputs_pos, use_cache=True, return_dict=True)
                    out_neg = self._model(**inputs_neg, use_cache=True, return_dict=True)
                else:
                    next_in = next_token_id.view(1, 1)
                    out_pos = self._model(
                        input_ids=next_in, attention_mask=attn_pos,
                        past_key_values=past_pos, use_cache=True, return_dict=True,
                    )
                    out_neg = self._model(
                        input_ids=next_in, attention_mask=attn_neg,
                        past_key_values=past_neg, use_cache=True, return_dict=True,
                    )

                logits_pos = out_pos.logits[0, -1, :]
                logits_neg = out_neg.logits[0, -1, :]
                past_pos = out_pos.past_key_values
                past_neg = out_neg.past_key_values

                logits_cd = (1 + alpha) * logits_pos - alpha * logits_neg

                if use_constrained_decoding:
                    valid_next_tokens = set()
                    can_eos = False
                    
                    for seq in allowed_seqs:
                        if len(seq) > step:
                            if seq[:step] == generated_tokens:
                                valid_next_tokens.add(seq[step])
                        elif len(seq) == step:
                            if seq == generated_tokens:
                                can_eos = True

                    mask = torch.full_like(logits_cd, -float("inf"))
                    if valid_next_tokens:
                        for t_id in valid_next_tokens:
                            mask[t_id] = logits_cd[t_id]
                    
                    if can_eos and eos_id is not None:
                        mask[eos_id] = logits_cd[eos_id]

                    if not valid_next_tokens and not can_eos and eos_id is not None:
                         mask[eos_id] = logits_cd[eos_id]

                    logits_cd = mask
                else:
                    if step < min_new_tokens and eos_id is not None:
                        logits_cd = logits_cd.clone()
                        logits_cd[eos_id] = -float("inf")

                next_token_id = torch.argmax(logits_cd, dim=-1)
                tok_id = int(next_token_id.item())
                generated_tokens.append(tok_id)
                
                if eos_id is not None and tok_id == eos_id:
                    break

                ones = torch.ones((1, 1), dtype=attn_pos.dtype, device=device)
                attn_pos = torch.cat([attn_pos, ones], dim=1)
                attn_neg = torch.cat([attn_neg, ones], dim=1)

        raw = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return postprocess_text(raw, task)

    @staticmethod
    def simple_messages(audio: np.ndarray, sr: int, instruction: str) -> list[dict]:
        from ..prompt.instructions import system_prompt

        return [
            {"role": "system", "content": [{"type": "text", "text": system_prompt()}]},
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": audio, "sampling_rate": sr},
                    {"type": "text", "text": instruction},
                ],
            },
        ]
        