"""チェックポイントの学習前/単体評価 (固定 val_tokens での val loss + JCommonsenseQA)。

train.py と同じ評価処理 (bf16 autocast、固定先頭 val_tokens トークン、
JCommonsenseQA validation 1,119 問の acc_norm / acc_sum) を学習ループなしで 1 回だけ実行する。

使い方:
  uv run python scripts/eval_checkpoint.py --ckpt dus880m_init.pt --val_shard data/ktlm10b_val_000000.npy
"""
import argparse
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kototokgpt.jcommonsenseqa import iterate_examples, render_example  # noqa: E402
from kototokgpt.model import GPT, GPTConfig  # noqa: E402


def load_val_tokens(val_shard, T, num_tokens):
    assert num_tokens > 0 and num_tokens % T == 0
    tokens = torch.from_numpy(np.load(val_shard)[: num_tokens + 1].astype(np.int64))
    assert len(tokens) == num_tokens + 1, f"val shard has only {len(tokens) - 1:,} tokens (< {num_tokens:,})"
    return tokens[:-1].view(-1, T), tokens[1:].view(-1, T)


def predict_choices(tokens, mask, logits):
    shift_logits = logits[..., :-1, :].contiguous().float()
    shift_tokens = tokens[..., 1:].contiguous()
    shift_losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)), shift_tokens.view(-1), reduction="none"
    )
    shift_losses = shift_losses.view(tokens.size(0), -1)
    shift_mask = mask[..., 1:].contiguous()
    sum_loss = (shift_losses * shift_mask).sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    return avg_loss.argmin().item(), sum_loss.argmin().item()


def evaluate(ckpt_path, val_shard, val_tokens=163840, batch_size=1, device="cuda"):
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    torch.set_float32_matmul_precision("high")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**ckpt["config"])
    sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}

    model = GPT(cfg)
    model.load_state_dict(sd, strict=True)
    assert model.lm_head.weight is model.transformer.wte.weight
    del ckpt, sd
    model.to(device)
    model.eval()

    val_x, val_y = load_val_tokens(val_shard, cfg.block_size, val_tokens)
    t0 = time.time()
    with torch.no_grad():
        val_loss_sum = torch.zeros((), device=device)
        for i in range(0, val_x.size(0), batch_size):
            x = val_x[i : i + batch_size].to(device)
            y = val_y[i : i + batch_size].to(device)
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                _, loss = model(x, y)
            val_loss_sum += loss.detach() * y.numel()
        val_loss = val_loss_sum.item() / val_tokens
        t_val = time.time() - t0

        t1 = time.time()
        num_correct_norm, num_correct_sum, num_total = 0, 0, 0
        for example in iterate_examples("validation"):
            _, tokens, mask, label = render_example(example)
            tokens, mask = tokens.to(device), mask.to(device)
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                logits, _ = model(tokens)
            pred_norm, pred_sum = predict_choices(tokens, mask, logits)
            num_correct_norm += int(pred_norm == label)
            num_correct_sum += int(pred_sum == label)
            num_total += 1
        t_jcqa = time.time() - t1

    acc_norm = num_correct_norm / num_total
    acc_sum = num_correct_sum / num_total
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3) if device_type == "cuda" else 0.0
    print(f"checkpoint: {ckpt_path} (n_layer={cfg.n_layer}, T={cfg.block_size})")
    print(f"validation loss ({val_tokens:,} tokens): {val_loss:.4f} ({t_val:.1f}s)")
    print(
        f"JCommonsenseQA: acc_norm={num_correct_norm}/{num_total}={acc_norm:.4f} | "
        f"acc_sum={num_correct_sum}/{num_total}={acc_sum:.4f} ({t_jcqa:.1f}s)"
    )
    if device_type == "cuda":
        print(f"peak eval VRAM: {peak_gib:.2f} GiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="評価するチェックポイント (.pt)")
    parser.add_argument("--val_shard", required=True, help="検証シャード (.npy、例: ktlm10b_val_000000.npy)")
    parser.add_argument("--val_tokens", type=int, default=163840, help="検証損失に使う先頭トークン数 (既定 163840)")
    parser.add_argument("--batch_size", type=int, default=1, help="検証時の micro batch size")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    evaluate(args.ckpt, args.val_shard, val_tokens=args.val_tokens, batch_size=args.batch_size, device=args.device)


if __name__ == "__main__":
    main()
