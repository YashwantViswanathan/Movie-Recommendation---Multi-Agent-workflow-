# llm_adapter.py
import os
import torch
from transformers import pipeline
from transformers import AutoTokenizer

class LLMAdapter:
    """
    Lightweight HF pipeline adapter that:
      - uses max_new_tokens (not max_length)
      - truncates long prompts to fit model context if needed
      - adjusts max_new_tokens so input_len + max_new_tokens <= model_max_length
    """

    def __init__(self, mode="hf", model_name="gpt2"):
        self.mode = mode
        self.model_name = model_name
        if mode != "hf":
            raise NotImplementedError("Only 'hf' mode is implemented in this adapter.")
        # choose device
        if torch.cuda.is_available():
            device = 0
        elif torch.backends.mps.is_available():
            # allow transformers to use MPS if available; passing -1 uses CPU but MPS often autodetected
            device = -1
        else:
            device = -1

        # create pipeline and tokenizer
        # note: we avoid passing generation kwargs at pipeline creation time; pass them during call
        self.pipe = pipeline("text-generation", model=model_name, device=device)
        self.tokenizer = self.pipe.tokenizer
        # model_max_length can be very large for some tokenizers; keep it as int
        try:
            self.model_max_length = int(self.tokenizer.model_max_length)
        except Exception:
            self.model_max_length = 1024

    def __call__(self, prompt: str, max_new_tokens: int = 128):
        """
        Generate text for `prompt`. Use max_new_tokens (recommended) rather than max_length.
        Returns generated text (string) or an error string if generation failed.
        """
        try:
            # tokenize *without truncation* to measure length
            tokenized = self.tokenizer(prompt, return_tensors="pt", truncation=False)
            input_len = tokenized.input_ids.shape[1]
        except Exception:
            # tokenizer could fail on strange inputs; fallback to naive length
            input_len = 0

        # If input itself is too long for model context, truncate the prompt to the tail portion
        if input_len >= self.model_max_length:
            # keep last (model_max_length - 1) tokens to leave room for at least 1 new token
            keep = max(1, self.model_max_length - 1)
            decoded = self.tokenizer.decode(tokenized.input_ids[0, -keep:], skip_special_tokens=True)
            prompt = decoded
            input_len = keep

        # ensure max_new_tokens does not exceed capacity
        max_new = int(max_new_tokens)
        if input_len + max_new >= self.model_max_length:
            max_new = max(1, self.model_max_length - input_len - 1)

        # call pipeline using max_new_tokens (avoid max_length)
        # return_full_text=False to return only the continuation (most pipelines return combined text,
        # but return_full_text=False ensures generated_text is the new text or combined depending on HF version)
        out = self.pipe(prompt, max_new_tokens=max_new, do_sample=False, return_full_text=False)
        # HF pipeline returns a list of dicts with 'generated_text'
        if isinstance(out, list) and len(out) > 0 and 'generated_text' in out[0]:
            generated = out[0]['generated_text']
            # sometimes HF returns the full text (prompt + new). We keep whatever is returned.
            return generated
        # fallback: strification
        return str(out)

