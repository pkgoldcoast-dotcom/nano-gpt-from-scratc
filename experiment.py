"""Run a controlled temperature sampling experiment and save raw results."""

import argparse
import json
import os
from datetime import datetime

import tiktoken
import torch

from model import GPT


def repetition_rate(tokens, n):
    """Return the fraction of repeated n-grams in a token sequence."""
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 0.0
    return 1.0 - len(set(ngrams)) / len(ngrams)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--prompts", nargs="+", default=None)
    parser.add_argument("--max_tokens", type=int, default=200)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_ks", type=int, nargs="+", default=None)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.5, 0.8, 1.2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = GPT(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    enc = tiktoken.get_encoding("gpt2")
    prompts = args.prompts if args.prompts is not None else [args.prompt]

    top_ks = args.top_ks if args.top_ks is not None else [args.top_k]

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    result_dir = os.path.join("runs", f"sampling_experiment_{timestamp}")
    os.makedirs(result_dir, exist_ok=False)

    config = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "prompts": prompts,
        "max_tokens": args.max_tokens,
        "top_ks": top_ks,
        "temperatures": args.temperatures,
        "seeds": args.seeds,
        "device": str(device),
    }
    with open(os.path.join(result_dir, "experiment_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    records = []
    for prompt in prompts:
        prompt_ids = enc.encode(prompt)
        idx = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
        for temperature in args.temperatures:
            for top_k in top_ks:
                for seed in args.seeds:
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)

                    output_ids = model.generate(
                        idx.clone(),
                        args.max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                    )
                    generated_ids = output_ids[0, len(prompt_ids) :].tolist()
                    record = {
                        "prompt": prompt,
                        "temperature": temperature,
                        "top_k": top_k,
                        "seed": seed,
                        "text": enc.decode(output_ids[0].tolist()),
                        "generated_token_count": len(generated_ids),
                        "unique_token_ratio": len(set(generated_ids)) / len(generated_ids),
                        "repeated_bigram_rate": repetition_rate(generated_ids, 2),
                        "repeated_trigram_rate": repetition_rate(generated_ids, 3),
                    }
                    records.append(record)
                    print(
                        f"prompt={prompt!r} temperature={temperature} "
                        f"top_k={top_k} seed={seed} complete"
                    )

    with open(os.path.join(result_dir, "samples.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    with open(os.path.join(result_dir, "samples.txt"), "w", encoding="utf-8") as f:
        for record in records:
            f.write("=" * 72 + "\n")
            f.write(
                f"prompt={record['prompt']!r} temperature={record['temperature']} "
                f"seed={record['seed']} top_k={record['top_k']}\n"
            )
            f.write("=" * 72 + "\n")
            f.write(record["text"] + "\n\n")

    print(f"RESULT_DIR={result_dir}")


if __name__ == "__main__":
    main()
