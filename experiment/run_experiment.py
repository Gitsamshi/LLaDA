"""
Main experiment script to test LLaDA refinement of AR drafts.

This script compares:
1. Baseline A: AR draft directly (no refinement)
2. Baseline B: LLaDA from scratch (full [MASK])
3. Ours: LLaDA refining AR draft (Approach A: direct substitution)
4. Ours: LLaDA refining AR draft (Approach B: partial masking)
"""
import torch
import yaml
import json
import os
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List
from datasets import load_dataset
from tqdm import tqdm

from draft_generator import DraftGenerator
from llada_refiner import LLaDARefiner
from evaluate import PerplexityEvaluator, TokenAccuracyEvaluator


def load_config(config_path: str = "experiment/config.yaml") -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def prepare_dataset(config: Dict) -> List[str]:
    """
    Load and prepare dataset for the experiment.

    Returns:
        List of text prompts
    """
    print(f"Loading dataset: {config['dataset_name']}")

    dataset = load_dataset(
        config['dataset_name'],
        config.get('dataset_config'),
        split=config['dataset_split']
    )

    # Extract text and create prompts
    prompts = []
    for item in dataset:
        text = item['text'].strip()
        if not text:
            continue

        # Tokenize to get prompt of desired length
        # We'll use the LLaDA tokenizer for consistency
        words = text.split()
        if len(words) < config['min_prompt_length']:
            continue

        # Take first N words as prompt
        prompt_words = words[:config['max_prompt_length']]
        prompt = ' '.join(prompt_words)
        prompts.append(prompt)

        if len(prompts) >= config['num_samples']:
            break

    print(f"Prepared {len(prompts)} prompts")
    return prompts


def run_baseline_ar(
    draft_gen: DraftGenerator,
    evaluator: PerplexityEvaluator,
    prompts: List[str],
    config: Dict
) -> Dict:
    """Run baseline: AR draft without refinement."""
    print("\n" + "="*80)
    print("BASELINE A: AR Draft (No Refinement)")
    print("="*80)

    results = []
    total_time = 0
    total_tokens = 0

    for i in tqdm(range(0, len(prompts), 8), desc="Generating AR drafts"):
        batch_prompts = prompts[i:i+8]

        # Generate drafts
        start_time = time.time()
        drafts = draft_gen.generate_drafts(
            batch_prompts,
            max_new_tokens=config['draft_length'],
            temperature=config['draft_temperature']
        )
        end_time = time.time()

        batch_time = end_time - start_time
        total_time += batch_time
        total_tokens += len(drafts) * config['draft_length']

        # Store results
        for draft in drafts:
            results.append({
                'prompt_ids': draft['prompt_ids'].cpu(),
                'generation_ids': draft['draft_ids'].cpu()
            })

    # Compute perplexities
    print("Computing perplexities...")
    perplexities = evaluator.compute_batch_perplexity(results)

    metrics = PerplexityEvaluator.aggregate_metrics(perplexities)
    metrics['total_time'] = total_time
    metrics['tokens_per_second'] = total_tokens / total_time if total_time > 0 else 0
    metrics['wall_clock_time'] = total_time

    print(f"\nResults:")
    print(f"  Mean PPL: {metrics['mean']:.2f}")
    print(f"  Median PPL: {metrics['median']:.2f}")
    print(f"  Tokens/sec: {metrics['tokens_per_second']:.2f}")
    print(f"  Total time: {metrics['total_time']:.2f}s")

    return {
        'method': 'baseline_ar_draft',
        'metrics': metrics,
        'perplexities': perplexities,
        'results': results
    }


def run_baseline_llada(
    refiner: LLaDARefiner,
    evaluator: PerplexityEvaluator,
    prompts: List[str],
    config: Dict
) -> Dict:
    """Run baseline: LLaDA from scratch (full [MASK])."""
    print("\n" + "="*80)
    print("BASELINE B: LLaDA from Scratch (Full [MASK])")
    print("="*80)

    # Use same number of steps as max refinement steps for fair comparison
    steps = max(config['llada_steps'])

    results = []
    total_time = 0
    total_tokens = 0

    # Tokenize prompts
    encoded = refiner.tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )

    for i in tqdm(range(0, len(prompts), 1), desc="Generating from scratch"):
        # Process one at a time to avoid OOM
        prompt_ids = encoded.input_ids[i:i+1].to(refiner.device)
        attention_mask = encoded.attention_mask[i:i+1].to(refiner.device)

        # Generate from scratch
        start_time = time.time()
        output = refiner.refine_from_scratch(
            prompt_ids,
            gen_length=config['draft_length'],
            steps=steps,
            temperature=config['llada_temperature'],
            cfg_scale=config['llada_cfg_scale'],
            remasking=config['llada_remasking'],
            attention_mask=attention_mask
        )
        end_time = time.time()

        batch_time = end_time - start_time
        total_time += batch_time
        total_tokens += config['draft_length']

        # Extract generated tokens
        prompt_len = attention_mask[0].sum().item()
        gen_ids = output[0, prompt_len:prompt_len + config['draft_length']]

        results.append({
            'prompt_ids': prompt_ids[0, -prompt_len:].cpu(),
            'generation_ids': gen_ids.cpu()
        })

    # Compute perplexities
    print("Computing perplexities...")
    perplexities = evaluator.compute_batch_perplexity(results)

    metrics = PerplexityEvaluator.aggregate_metrics(perplexities)
    metrics['total_time'] = total_time
    metrics['tokens_per_second'] = total_tokens / total_time if total_time > 0 else 0
    metrics['wall_clock_time'] = total_time
    metrics['steps'] = steps

    print(f"\nResults:")
    print(f"  Mean PPL: {metrics['mean']:.2f}")
    print(f"  Median PPL: {metrics['median']:.2f}")
    print(f"  Tokens/sec: {metrics['tokens_per_second']:.2f}")
    print(f"  Total time: {metrics['total_time']:.2f}s")

    return {
        'method': 'baseline_llada_scratch',
        'metrics': metrics,
        'perplexities': perplexities,
        'results': results
    }


def run_llada_refinement(
    draft_gen: DraftGenerator,
    refiner: LLaDARefiner,
    evaluator: PerplexityEvaluator,
    prompts: List[str],
    config: Dict
) -> List[Dict]:
    """Run LLaDA refinement experiments with different configurations."""
    print("\n" + "="*80)
    print("OURS: LLaDA Refining AR Drafts")
    print("="*80)

    all_results = []

    # First, generate all drafts
    print("\nGenerating AR drafts...")
    all_drafts = []
    for i in tqdm(range(0, len(prompts), 8), desc="Draft generation"):
        batch_prompts = prompts[i:i+8]
        drafts = draft_gen.generate_drafts(
            batch_prompts,
            max_new_tokens=config['draft_length'],
            temperature=config['draft_temperature']
        )
        all_drafts.extend(drafts)

    # Tokenize prompts for LLaDA
    encoded = refiner.tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )

    # Try different configurations
    for steps in config['llada_steps']:
        for mask_ratio in config['partial_mask_ratios']:
            approach = "direct_substitution" if mask_ratio == 0.0 else f"partial_mask_{int(mask_ratio*100)}pct"
            print(f"\n--- Steps: {steps}, Mask Ratio: {mask_ratio} ({approach}) ---")

            results = []
            total_time = 0
            total_tokens = 0
            token_changes = []

            for i in tqdm(range(len(prompts)), desc=f"Refining (steps={steps}, mask={mask_ratio})"):
                # Get draft
                draft = all_drafts[i]

                # Prepare prompt for LLaDA (handle tokenization differences)
                # We need to retokenize with LLaDA's tokenizer
                prompt_text = draft_gen.decode(draft['prompt_ids'])
                llada_prompt = refiner.tokenizer(prompt_text, return_tensors="pt")
                prompt_ids = llada_prompt.input_ids[0:1].to(refiner.device)
                attention_mask = llada_prompt.attention_mask[0:1].to(refiner.device)

                # For the draft, we'll use the tokens as-is (assume similar tokenization)
                # In practice, you might need to decode and re-encode
                draft_ids = draft['draft_ids'].unsqueeze(0).to(refiner.device)

                # Refine
                start_time = time.time()
                output = refiner.refine_from_draft(
                    prompt_ids,
                    draft_ids,
                    steps=steps,
                    partial_mask_ratio=mask_ratio,
                    temperature=config['llada_temperature'],
                    cfg_scale=config['llada_cfg_scale'],
                    remasking=config['llada_remasking'],
                    attention_mask=attention_mask
                )
                end_time = time.time()

                batch_time = end_time - start_time
                total_time += batch_time
                total_tokens += config['draft_length']

                # Extract refined tokens
                gen_ids = output[0, prompt_ids.shape[1]:prompt_ids.shape[1] + config['draft_length']]

                # Compute token-level changes
                token_acc = TokenAccuracyEvaluator.compute_token_accuracy(
                    draft_ids[0],
                    gen_ids
                )
                token_changes.append(1.0 - token_acc)  # Fraction changed

                results.append({
                    'prompt_ids': prompt_ids[0].cpu(),
                    'generation_ids': gen_ids.cpu()
                })

            # Compute perplexities
            print("Computing perplexities...")
            perplexities = evaluator.compute_batch_perplexity(results)

            metrics = PerplexityEvaluator.aggregate_metrics(perplexities)
            metrics['total_time'] = total_time
            metrics['tokens_per_second'] = total_tokens / total_time if total_time > 0 else 0
            metrics['wall_clock_time'] = total_time
            metrics['steps'] = steps
            metrics['mask_ratio'] = mask_ratio
            metrics['mean_token_change_rate'] = sum(token_changes) / len(token_changes)

            print(f"\nResults:")
            print(f"  Mean PPL: {metrics['mean']:.2f}")
            print(f"  Median PPL: {metrics['median']:.2f}")
            print(f"  Tokens/sec: {metrics['tokens_per_second']:.2f}")
            print(f"  Token change rate: {metrics['mean_token_change_rate']:.2%}")
            print(f"  Total time: {metrics['total_time']:.2f}s")

            all_results.append({
                'method': f'llada_refinement_steps{steps}_mask{int(mask_ratio*100)}',
                'approach': approach,
                'metrics': metrics,
                'perplexities': perplexities,
                'results': results
            })

    return all_results


def save_results(all_results: List[Dict], config: Dict):
    """Save experiment results to disk."""
    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"results_{timestamp}.json"

    # Prepare summary
    summary = {
        'config': config,
        'timestamp': timestamp,
        'experiments': []
    }

    for result in all_results:
        summary['experiments'].append({
            'method': result['method'],
            'approach': result.get('approach', 'N/A'),
            'metrics': result['metrics']
        })

    # Save summary
    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*80}")
    print(f"Results saved to: {output_file}")
    print(f"{'='*80}")

    # Print comparison table
    print("\n" + "="*80)
    print("SUMMARY COMPARISON")
    print("="*80)
    print(f"{'Method':<40} {'Mean PPL':>12} {'Tokens/s':>12} {'Time(s)':>12}")
    print("-"*80)

    for result in all_results:
        metrics = result['metrics']
        print(f"{result['method']:<40} {metrics['mean']:>12.2f} {metrics['tokens_per_second']:>12.2f} {metrics['total_time']:>12.2f}")

    print("="*80)


def main():
    # Load config
    config = load_config()

    print("="*80)
    print("LLaDA AR Draft Refinement Experiment")
    print("="*80)
    print(f"Draft model: {config['draft_model']}")
    print(f"LLaDA model: {config['llada_model']}")
    print(f"Eval model: {config['eval_model']}")
    print(f"Dataset: {config['dataset_name']}")
    print(f"Samples: {config['num_samples']}")
    print("="*80)

    # Prepare dataset
    prompts = prepare_dataset(config)

    # Initialize models
    print("\nInitializing models...")
    draft_gen = DraftGenerator(
        config['draft_model'],
        device=config['device'],
        dtype=config['dtype']
    )

    refiner = LLaDARefiner(
        config['llada_model'],
        device=config['device'],
        dtype=config['dtype']
    )

    evaluator = PerplexityEvaluator(
        config['eval_model'],
        device=config['device'],
        dtype=config['dtype']
    )

    # Run experiments
    all_results = []

    # Baseline A: AR draft
    result_ar = run_baseline_ar(draft_gen, evaluator, prompts, config)
    all_results.append(result_ar)

    # Baseline B: LLaDA from scratch
    result_scratch = run_baseline_llada(refiner, evaluator, prompts, config)
    all_results.append(result_scratch)

    # Ours: LLaDA refinement
    results_refinement = run_llada_refinement(draft_gen, refiner, evaluator, prompts, config)
    all_results.extend(results_refinement)

    # Save results
    save_results(all_results, config)


if __name__ == "__main__":
    main()
