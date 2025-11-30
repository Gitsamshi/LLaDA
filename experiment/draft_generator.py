"""
Draft generator using small autoregressive models (LLaMA-1B, Qwen-0.5B, etc.)
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict


class DraftGenerator:
    def __init__(self, model_name: str, device: str = "cuda", dtype: str = "bfloat16"):
        """
        Initialize the draft generator with a small AR model.

        Args:
            model_name: HuggingFace model name (e.g., "meta-llama/Llama-3.2-1B-Instruct")
            device: Device to run on ("cuda" or "cpu")
            dtype: Data type for model weights
        """
        self.device = device
        self.dtype = getattr(torch, dtype)

        print(f"Loading draft model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=self.dtype,
            device_map=device
        ).eval()

        # Set padding side to left for batch generation
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        print(f"Draft model loaded on {device}")

    @torch.no_grad()
    def generate_drafts(
        self,
        prompts: List[str],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        batch_size: int = 8
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Generate draft completions for a list of prompts.

        Args:
            prompts: List of input prompts
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature (0.0 = greedy)
            top_p: Nucleus sampling parameter
            batch_size: Batch size for generation

        Returns:
            List of dicts containing:
                - prompt_ids: Input prompt token IDs
                - draft_ids: Generated draft token IDs (only the new tokens)
                - full_ids: Complete sequence (prompt + draft)
        """
        results = []

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i+batch_size]

            # Tokenize prompts
            encoded = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)

            # Generate
            do_sample = temperature > 0
            outputs = self.model.generate(
                input_ids=encoded.input_ids,
                attention_mask=encoded.attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else 1.0,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

            # Extract results
            for j, output in enumerate(outputs):
                prompt_len = encoded.input_ids[j].ne(self.tokenizer.pad_token_id).sum().item()
                prompt_ids = encoded.input_ids[j][-prompt_len:]

                # Get the generated tokens (excluding prompt)
                draft_ids = output[prompt_len:prompt_len + max_new_tokens]

                results.append({
                    "prompt_ids": prompt_ids,
                    "draft_ids": draft_ids,
                    "full_ids": torch.cat([prompt_ids, draft_ids], dim=0)
                })

        return results

    def decode(self, token_ids: torch.Tensor) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)


if __name__ == "__main__":
    # Test the draft generator
    generator = DraftGenerator("meta-llama/Llama-3.2-1B-Instruct")

    test_prompts = [
        "The capital of France is",
        "In 1492, Christopher Columbus",
        "The theory of relativity states that"
    ]

    drafts = generator.generate_drafts(test_prompts, max_new_tokens=32)

    for i, (prompt, draft) in enumerate(zip(test_prompts, drafts)):
        print(f"\n--- Example {i+1} ---")
        print(f"Prompt: {prompt}")
        print(f"Draft: {generator.decode(draft['draft_ids'])}")
        print(f"Draft tokens: {draft['draft_ids'].tolist()}")
