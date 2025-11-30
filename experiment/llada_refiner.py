"""
LLaDA refiner that takes AR draft as starting point for denoising.
"""
import torch
import numpy as np
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from typing import List, Dict, Optional
import sys
import os

# Add parent directory to path to import from generate.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from generate import add_gumbel_noise, get_num_transfer_tokens


class LLaDARefiner:
    def __init__(self, model_name: str, device: str = "cuda", dtype: str = "bfloat16"):
        """
        Initialize LLaDA refiner.

        Args:
            model_name: HuggingFace model name for LLaDA
            device: Device to run on
            dtype: Data type for model weights
        """
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.mask_id = 126336  # LLaDA's [MASK] token ID

        print(f"Loading LLaDA model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=self.dtype
        ).to(device).eval()

        # Set padding to left
        if self.tokenizer.padding_side != 'left':
            self.tokenizer.padding_side = 'left'

        assert self.tokenizer.pad_token_id != self.mask_id, "Pad token cannot equal mask token"

        print(f"LLaDA model loaded on {device}")

    @torch.no_grad()
    def refine_from_scratch(
        self,
        prompt_ids: torch.Tensor,
        gen_length: int,
        steps: int = 32,
        temperature: float = 0.0,
        cfg_scale: float = 0.0,
        remasking: str = "low_confidence",
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Standard LLaDA generation from full [MASK] (baseline).

        Args:
            prompt_ids: Prompt token IDs, shape (batch_size, prompt_len)
            gen_length: Number of tokens to generate
            steps: Number of denoising steps
            temperature: Sampling temperature
            cfg_scale: Classifier-free guidance scale
            remasking: Remasking strategy
            attention_mask: Attention mask for prompt

        Returns:
            Generated token IDs (full sequence including prompt)
        """
        # Initialize with all masks
        x = torch.full(
            (prompt_ids.shape[0], prompt_ids.shape[1] + gen_length),
            self.mask_id,
            dtype=torch.long
        ).to(self.device)
        x[:, :prompt_ids.shape[1]] = prompt_ids.clone()

        if attention_mask is not None:
            attention_mask = torch.cat([
                attention_mask,
                torch.ones((prompt_ids.shape[0], gen_length), dtype=attention_mask.dtype, device=self.device)
            ], dim=-1)

        prompt_index = (x != self.mask_id)

        # Run denoising
        block_mask_index = (x[:, prompt_ids.shape[1]:] == self.mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        for i in range(steps):
            mask_index = (x == self.mask_id)

            # Get logits
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = self.mask_id
                x_ = torch.cat([x, un_x], dim=0)
                if attention_mask is not None:
                    attention_mask_ = torch.cat([attention_mask, attention_mask], dim=0)
                logits = self.model(x_, attention_mask=attention_mask_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = self.model(x, attention_mask=attention_mask).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

        return x

    @torch.no_grad()
    def refine_from_draft(
        self,
        prompt_ids: torch.Tensor,
        draft_ids: torch.Tensor,
        steps: int = 5,
        partial_mask_ratio: float = 0.0,
        temperature: float = 0.0,
        cfg_scale: float = 0.0,
        remasking: str = "low_confidence",
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Refine a draft generated by AR model using LLaDA.

        Args:
            prompt_ids: Prompt token IDs, shape (batch_size, prompt_len)
            draft_ids: Draft token IDs from AR model, shape (batch_size, draft_len)
            steps: Number of refinement steps
            partial_mask_ratio: Ratio of draft tokens to randomly mask (0.0 = no masking, 0.5 = mask 50%)
            temperature: Sampling temperature
            cfg_scale: Classifier-free guidance scale
            remasking: Remasking strategy
            attention_mask: Attention mask for prompt

        Returns:
            Refined token IDs (full sequence including prompt)
        """
        gen_length = draft_ids.shape[1]

        # Initialize with draft (Approach A: direct substitution)
        x = torch.cat([prompt_ids, draft_ids], dim=1).to(self.device)

        # Approach B: Partial masking of draft
        if partial_mask_ratio > 0:
            # Randomly mask a percentage of draft tokens
            draft_mask = torch.rand(draft_ids.shape, device=self.device) < partial_mask_ratio
            x[:, prompt_ids.shape[1]:][draft_mask] = self.mask_id

        if attention_mask is not None:
            attention_mask = torch.cat([
                attention_mask,
                torch.ones((prompt_ids.shape[0], gen_length), dtype=attention_mask.dtype, device=self.device)
            ], dim=-1)

        prompt_index = torch.arange(x.shape[1], device=self.device) < prompt_ids.shape[1]
        prompt_index = prompt_index.unsqueeze(0).repeat(x.shape[0], 1)

        # Count how many tokens need to be refined
        block_mask_index = (x[:, prompt_ids.shape[1]:] == self.mask_id)
        num_masked = block_mask_index.sum().item()

        # If no tokens are masked (direct substitution), we still run refinement steps
        # but the model will gradually replace draft tokens with its own predictions
        if num_masked == 0:
            # For direct substitution, we treat ALL draft tokens as candidates for replacement
            # This allows LLaDA to gradually refine the draft
            block_mask_index = torch.ones_like(block_mask_index, dtype=torch.bool)

        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        for i in range(steps):
            # For direct substitution, we consider all draft positions as "refinable"
            if partial_mask_ratio == 0:
                # All positions in the generation region can be updated
                mask_index = torch.zeros_like(x, dtype=torch.bool)
                mask_index[:, prompt_ids.shape[1]:] = True
            else:
                # Only actual [MASK] tokens can be updated
                mask_index = (x == self.mask_id)

            # Get logits
            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = self.mask_id
                x_ = torch.cat([x, un_x], dim=0)
                if attention_mask is not None:
                    attention_mask_ = torch.cat([attention_mask, attention_mask], dim=0)
                logits = self.model(x_, attention_mask=attention_mask_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = self.model(x, attention_mask=attention_mask).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            # Only update positions that are "refinable"
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            # Don't update prompt positions
            confidence[:, :prompt_ids.shape[1]] = -np.inf

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

        return x

    def decode(self, token_ids: torch.Tensor) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)


if __name__ == "__main__":
    # Test the refiner
    refiner = LLaDARefiner("inclusionAI/LLaDA-MoE-7B-A1B-Instruct")

    # Simple test
    test_prompt = "The capital of France is"
    prompt_ids = torch.tensor(refiner.tokenizer(test_prompt)['input_ids']).unsqueeze(0).to(refiner.device)

    # Dummy draft (random tokens for testing)
    draft_ids = torch.randint(1000, 2000, (1, 32)).to(refiner.device)

    print("Testing direct substitution (Approach A)...")
    refined_a = refiner.refine_from_draft(prompt_ids, draft_ids, steps=3, partial_mask_ratio=0.0)
    print(f"Result: {refiner.decode(refined_a[0])}")

    print("\nTesting partial masking (Approach B, 50%)...")
    refined_b = refiner.refine_from_draft(prompt_ids, draft_ids, steps=3, partial_mask_ratio=0.5)
    print(f"Result: {refiner.decode(refined_b[0])}")

    print("\nTesting from scratch (baseline)...")
    scratch = refiner.refine_from_scratch(prompt_ids, gen_length=32, steps=3)
    print(f"Result: {refiner.decode(scratch[0])}")
