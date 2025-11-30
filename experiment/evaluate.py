"""
Evaluation utilities for computing perplexity using a reference model.
"""
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict
import numpy as np


class PerplexityEvaluator:
    def __init__(self, model_name: str, device: str = "cuda", dtype: str = "bfloat16"):
        """
        Initialize perplexity evaluator with a reference AR model.

        Args:
            model_name: HuggingFace model name for reference model
            device: Device to run on
            dtype: Data type for model weights
        """
        self.device = device
        self.dtype = getattr(torch, dtype)

        print(f"Loading evaluation model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=self.dtype,
            device_map=device
        ).eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Evaluation model loaded on {device}")

    @torch.no_grad()
    def compute_perplexity(
        self,
        prompt_ids: torch.Tensor,
        generation_ids: torch.Tensor,
        batch_size: int = 8
    ) -> float:
        """
        Compute perplexity of generated tokens under the reference model.

        Args:
            prompt_ids: Prompt token IDs, shape (prompt_len,)
            generation_ids: Generated token IDs, shape (gen_len,)
            batch_size: Batch size for processing

        Returns:
            Perplexity score
        """
        # Combine prompt and generation
        full_seq = torch.cat([prompt_ids, generation_ids], dim=0).unsqueeze(0).to(self.device)

        # Get logits from reference model
        outputs = self.model(full_seq)
        logits = outputs.logits

        # Compute loss only on generated tokens
        # Shift so that tokens < n predict n
        shift_logits = logits[:, prompt_ids.shape[0]-1:-1, :].contiguous()
        shift_labels = generation_ids.unsqueeze(0).contiguous()

        # Compute cross entropy loss
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction='mean'
        )

        # Perplexity is exp(loss)
        ppl = torch.exp(loss).item()

        return ppl

    @torch.no_grad()
    def compute_batch_perplexity(
        self,
        results: List[Dict],
        max_batch_size: int = 8
    ) -> List[float]:
        """
        Compute perplexity for a batch of results.

        Args:
            results: List of dicts with 'prompt_ids' and 'generation_ids' keys
            max_batch_size: Maximum batch size for processing

        Returns:
            List of perplexity scores
        """
        perplexities = []

        for i in range(0, len(results), max_batch_size):
            batch = results[i:i+max_batch_size]

            for result in batch:
                ppl = self.compute_perplexity(
                    result['prompt_ids'],
                    result['generation_ids']
                )
                perplexities.append(ppl)

        return perplexities

    @staticmethod
    def aggregate_metrics(perplexities: List[float]) -> Dict[str, float]:
        """
        Aggregate perplexity metrics.

        Args:
            perplexities: List of perplexity scores

        Returns:
            Dictionary with mean, median, std, min, max
        """
        perplexities = np.array(perplexities)

        # Remove inf and nan values
        valid_ppls = perplexities[np.isfinite(perplexities)]

        if len(valid_ppls) == 0:
            return {
                'mean': float('inf'),
                'median': float('inf'),
                'std': 0.0,
                'min': float('inf'),
                'max': float('inf'),
                'num_valid': 0,
                'num_total': len(perplexities)
            }

        return {
            'mean': float(np.mean(valid_ppls)),
            'median': float(np.median(valid_ppls)),
            'std': float(np.std(valid_ppls)),
            'min': float(np.min(valid_ppls)),
            'max': float(np.max(valid_ppls)),
            'num_valid': len(valid_ppls),
            'num_total': len(perplexities)
        }


class TokenAccuracyEvaluator:
    """
    Evaluates token-level accuracy between draft and refined outputs.
    """

    @staticmethod
    def compute_token_accuracy(
        draft_ids: torch.Tensor,
        refined_ids: torch.Tensor
    ) -> float:
        """
        Compute token-level accuracy (what % of tokens were changed).

        Args:
            draft_ids: Draft token IDs
            refined_ids: Refined token IDs

        Returns:
            Fraction of tokens that match (0.0 to 1.0)
        """
        assert draft_ids.shape == refined_ids.shape, "Token sequences must have same length"

        matches = (draft_ids == refined_ids).sum().item()
        total = draft_ids.numel()

        return matches / total if total > 0 else 0.0

    @staticmethod
    def compute_batch_token_accuracy(
        draft_list: List[torch.Tensor],
        refined_list: List[torch.Tensor]
    ) -> List[float]:
        """
        Compute token accuracy for a batch.

        Args:
            draft_list: List of draft token tensors
            refined_list: List of refined token tensors

        Returns:
            List of accuracy scores
        """
        accuracies = []
        for draft, refined in zip(draft_list, refined_list):
            acc = TokenAccuracyEvaluator.compute_token_accuracy(draft, refined)
            accuracies.append(acc)

        return accuracies


if __name__ == "__main__":
    # Test the evaluator
    evaluator = PerplexityEvaluator("meta-llama/Llama-3.2-3B-Instruct")

    # Simple test
    test_text = "The capital of France is Paris. It is a beautiful city."
    tokens = evaluator.tokenizer(test_text)['input_ids']

    # Split into prompt and generation
    prompt_ids = torch.tensor(tokens[:5])
    generation_ids = torch.tensor(tokens[5:])

    ppl = evaluator.compute_perplexity(prompt_ids, generation_ids)
    print(f"Test perplexity: {ppl:.2f}")

    # Test token accuracy
    draft = torch.tensor([1, 2, 3, 4, 5])
    refined = torch.tensor([1, 2, 99, 4, 5])
    acc = TokenAccuracyEvaluator.compute_token_accuracy(draft, refined)
    print(f"Token accuracy (80% match expected): {acc:.2%}")
