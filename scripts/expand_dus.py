"""KototokLM のチェックポイントを Depth Up-Scaling (DUS) で縦に広げる。

元の L 層モデル (例: 580M の 24 層) の重みだけを取り出し、m=0 (既定) なら
  新しい層 0..L-1   = 元の層 0..L-1
  新しい層 L..2L-1  = 元の層 0..L-1 のコピー
として 2L 層 (48 層・約 891.0M) の初期チェックポイントを作る。
optimizer / step / train_loader / rng は引き継がず、重みのスケーリングもしない。
埋め込み (transformer.wte.weight と lm_head.weight の重み共有) と ln_f はそのままコピーする。

使い方:
  uv run python scripts/expand_dus.py --input ckpt_step17750.pt --output dus880m_init.pt
"""
import argparse
import hashlib
import os
import sys
from dataclasses import asdict

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from kototokgpt.model import GPT, GPTConfig  # noqa: E402

BLOCK_TENSOR_SUFFIXES = (
    "ln_1.weight",
    "ln_2.weight",
    "attn.c_attn.weight",
    "attn.c_proj.weight",
    "attn.q_norm.weight",
    "attn.k_norm.weight",
    "mlp.c_fc.weight",
    "mlp.c_proj.weight",
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def expand_dus_checkpoint(input_path, output_path, drop=0):
    assert drop >= 0, f"--drop must be >= 0, got {drop}"
    src_sha256 = sha256_file(input_path)
    src_ckpt = torch.load(input_path, map_location="cpu", weights_only=True)
    assert "model" in src_ckpt and "config" in src_ckpt, (
        f"input checkpoint must contain 'model' and 'config', found keys: {sorted(src_ckpt.keys())}"
    )

    src_cfg = GPTConfig(**src_ckpt["config"])
    src_n_layer = src_cfg.n_layer
    assert drop < src_n_layer, f"--drop ({drop}) must be < source n_layer ({src_n_layer})"

    # _orig_mod. が付いていても剥がして扱う
    src_sd = {k.removeprefix("_orig_mod."): v for k, v in src_ckpt["model"].items()}

    # 入力チェックポイントのキーが過不足なく揃っているか確認する
    expected_src_keys = {"transformer.wte.weight", "transformer.ln_f.weight", "lm_head.weight"}
    expected_src_keys |= {
        f"transformer.h.{i}.{suffix}"
        for i in range(src_n_layer)
        for suffix in BLOCK_TENSOR_SUFFIXES
    }
    missing_src = expected_src_keys - set(src_sd.keys())
    extra_src = set(src_sd.keys()) - expected_src_keys
    assert not missing_src and not extra_src, (
        f"source state_dict key mismatch: missing={sorted(missing_src)}, extra={sorted(extra_src)}"
    )
    assert torch.equal(src_sd["lm_head.weight"], src_sd["transformer.wte.weight"]), (
        "source checkpoint does not have tied lm_head.weight and transformer.wte.weight"
    )

    # 層の連結マップ: m=0 なら [0..L-1, 0..L-1]
    layer_map = list(range(0, src_n_layer - drop)) + list(range(drop, src_n_layer))
    dst_n_layer = len(layer_map)

    dst_cfg_dict = asdict(src_cfg)
    dst_cfg_dict["n_layer"] = dst_n_layer
    dst_cfg = GPTConfig(**dst_cfg_dict)

    # 展開先の state_dict を構築する (重みは一切スケーリングせず clone で独立コピー)
    wte = src_sd["transformer.wte.weight"].clone()
    new_sd = {
        "transformer.wte.weight": wte,
        "lm_head.weight": wte,  # wte と共有
        "transformer.ln_f.weight": src_sd["transformer.ln_f.weight"].clone(),
    }
    for dst_i, src_i in enumerate(layer_map):
        for suffix in BLOCK_TENSOR_SUFFIXES:
            new_sd[f"transformer.h.{dst_i}.{suffix}"] = src_sd[f"transformer.h.{src_i}.{suffix}"].clone()

    # 実モデルに厳密にロードしてキーの過不足・形状・重み共有を検証する
    dst_model = GPT(dst_cfg)
    expected_dst_keys = set(dst_model.state_dict().keys())
    missing_dst = expected_dst_keys - set(new_sd.keys())
    extra_dst = set(new_sd.keys()) - expected_dst_keys
    assert not missing_dst and not extra_dst, (
        f"destination state_dict key mismatch: missing={sorted(missing_dst)}, extra={sorted(extra_dst)}"
    )
    incompat = dst_model.load_state_dict(new_sd, strict=True)
    assert not incompat.missing_keys and not incompat.unexpected_keys

    # 重み共有の検証 (in-memory)
    assert dst_model.lm_head.weight is dst_model.transformer.wte.weight, (
        "weight tying broken: lm_head.weight is not transformer.wte.weight"
    )
    assert dst_model.lm_head.weight.data_ptr() == dst_model.transformer.wte.weight.data_ptr()
    assert torch.equal(dst_model.transformer.wte.weight, src_sd["transformer.wte.weight"])
    assert torch.equal(dst_model.transformer.ln_f.weight, src_sd["transformer.ln_f.weight"])

    # 各層の一致と独立性 (storage を共有していないこと) を検証する
    dst_sd = dst_model.state_dict()
    for dst_i, src_i in enumerate(layer_map):
        for suffix in BLOCK_TENSOR_SUFFIXES:
            dst_t = dst_sd[f"transformer.h.{dst_i}.{suffix}"]
            src_t = src_sd[f"transformer.h.{src_i}.{suffix}"]
            assert torch.equal(dst_t, src_t), f"layer {dst_i}.{suffix} != source layer {src_i}.{suffix}"
    if drop == 0:
        for i in range(src_n_layer):
            for suffix in BLOCK_TENSOR_SUFFIXES:
                t_lo = dst_sd[f"transformer.h.{i}.{suffix}"]
                t_hi = dst_sd[f"transformer.h.{src_n_layer + i}.{suffix}"]
                assert torch.equal(t_lo, t_hi), f"layer {src_n_layer + i}.{suffix} != layer {i}.{suffix}"
                assert t_lo.data_ptr() != t_hi.data_ptr(), (
                    f"layer {src_n_layer + i}.{suffix} aliases storage of layer {i}.{suffix}"
                )

    tokenizer_info = src_ckpt.get("tokenizer", {
        "name": "kototok_global_264k",
        "eot": 267817,
        "n_vocab": 267818,
    })
    out_ckpt = {
        "model": dst_sd,
        "config": asdict(dst_cfg),
        "tokenizer": tokenizer_info,
        "step": 0,
        "source": {
            "checkpoint": os.path.basename(input_path),
            "sha256": src_sha256,
            "source_step": src_ckpt.get("step"),
            "source_n_layer": src_n_layer,
            "method": f"DUS (m={drop})",
            "layer_map": layer_map,
        },
    }

    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)
    tmp_path = output_path + ".tmp"
    torch.save(out_ckpt, tmp_path)
    os.replace(tmp_path, output_path)

    # 保存したファイルを weights_only=True で読み直して整合性を確認する
    reloaded = torch.load(output_path, map_location="cpu", weights_only=True)
    assert reloaded["config"] == asdict(dst_cfg)
    assert reloaded["step"] == 0
    assert set(reloaded["model"].keys()) == expected_dst_keys
    assert reloaded["model"]["lm_head.weight"].data_ptr() == reloaded["model"]["transformer.wte.weight"].data_ptr()
    assert torch.equal(reloaded["model"]["lm_head.weight"], reloaded["model"]["transformer.wte.weight"])
    if drop == 0:
        for i in range(src_n_layer):
            for suffix in BLOCK_TENSOR_SUFFIXES:
                t_lo = reloaded["model"][f"transformer.h.{i}.{suffix}"]
                t_hi = reloaded["model"][f"transformer.h.{src_n_layer + i}.{suffix}"]
                assert torch.equal(t_lo, t_hi)
                assert t_lo.data_ptr() != t_hi.data_ptr()

    out_sha256 = sha256_file(output_path)

    total_params = sum(p.numel() for p in dst_model.parameters())
    emb_params = dst_model.transformer.wte.weight.numel()
    body_params = total_params - emb_params
    flops_per_token = dst_model.estimate_flops_per_token(dst_cfg.block_size)

    print(f"source: {input_path} (step={src_ckpt.get('step')}, n_layer={src_n_layer}, sha256={src_sha256})")
    print(f"output: {output_path} (step=0, n_layer={dst_n_layer}, drop={drop}, sha256={out_sha256})")
    print(
        f"parameters: total={total_params:,} ({total_params/1e6:.2f}M) | "
        f"body={body_params:,} ({body_params/1e6:.2f}M) | "
        f"emb={emb_params:,} ({emb_params/1e6:.2f}M)"
    )
    print(f"estimated FLOPs/token (T={dst_cfg.block_size}): {flops_per_token/1e9:.3f}G ({flops_per_token:,})")
    print(f"state_dict keys verified: {len(expected_dst_keys)} keys (0 missing, 0 extra)")
    if drop == 0:
        print(
            f"layer copy verified: layers {src_n_layer}..{dst_n_layer - 1} match layers 0..{src_n_layer - 1} "
            f"exactly with independent storage"
        )
    else:
        print(f"layer copy verified: {dst_n_layer} layers mapped via {layer_map}")
    print("weight tying verified: lm_head.weight shares tensor/storage with transformer.wte.weight")
    print("reload verified: torch.load(..., weights_only=True) OK")
    return {
        "total_params": total_params,
        "body_params": body_params,
        "emb_params": emb_params,
        "flops_per_token": flops_per_token,
        "output_sha256": out_sha256,
        "source_sha256": src_sha256,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", "-i", required=True, help="元のチェックポイント (例: ckpt_step17750.pt)")
    parser.add_argument("--output", "-o", required=True, help="出力する DUS 初期チェックポイント (例: dus880m_init.pt)")
    parser.add_argument("--drop", "-m", type=int, default=0,
                        help="連結境界で削る層数 m (既定 0: [0..L-1, 0..L-1] で 2L 層。m=1 なら 2L-2 層)")
    args = parser.parse_args()
    expand_dus_checkpoint(args.input, args.output, drop=args.drop)


if __name__ == "__main__":
    main()
