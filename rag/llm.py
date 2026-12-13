"""Answer generation with a local Hugging Face chat model."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag.config import LLM_MODEL, MAX_NEW_TOKENS


class LocalLLM:
    """A chat model running on this machine; no API key or network calls.

    Loading takes a while and gigabytes of memory, so create one and share it.
    """

    def __init__(self, model_name: str = LLM_MODEL):
        # Half precision is fast on a GPU. Many CPUs emulate it slowly, so use
        # full precision there.
        if torch.cuda.is_available():
            self.device, dtype = "cuda", torch.float16
        else:
            self.device, dtype = "cpu", torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        self._model.to(self.device).eval()

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = MAX_NEW_TOKENS) -> str:
        """Reply to a list of ``{"role": ..., "content": ...}`` messages."""
        inputs = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                # Always take the likeliest token: repeatable, less invention.
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
