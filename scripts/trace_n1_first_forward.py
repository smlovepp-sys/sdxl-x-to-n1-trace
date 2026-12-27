#!/usr/bin/env python3
"""Compare prompt-conditioned and empty-prompt N1 states on the first UNet call.

Here N1 means the spatial self-attention module named ``attn1`` by Diffusers.
No ``attn2`` module is hooked or evaluated by this script.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionXLPipeline


DEFAULT_PROMPT = (
    "masterpiece best quality two girls "
    "a girl wearing a red dress "
    "a girl wearing a blue dress "
    "standing side by side simple background"
)
DEFAULT_TARGET = "down_blocks.1.attentions.0.transformer_blocks.0"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="Local SDXL checkpoint path; only read locally, never uploaded.",
    )
    parser.add_argument("--output-dir", default="N1_FIRST_FORWARD_TRACE")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--target-block", default=DEFAULT_TARGET)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timestep", type=int, default=500)
    parser.add_argument("--latent-size", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--query-chunk-size", type=int, default=128)
    parser.add_argument(
        "--query-points",
        nargs="*",
        type=int,
        default=[32 * 64 + 32, 16 * 64 + 16, 16 * 64 + 48, 48 * 64 + 16, 48 * 64 + 48],
        help="Flattened row-major spatial indices for sparse N1 QK maps.",
    )
    return parser.parse_args()


def relative_change(reference, comparison):
    reference = reference.float()
    comparison = comparison.float()
    return (
        torch.linalg.vector_norm(comparison - reference)
        / (torch.linalg.vector_norm(reference) + 1e-12)
    ).item()


def tensor_stats(reference, comparison):
    ref = reference.float()
    cmp = comparison.float()
    delta = cmp - ref
    return {
        "relative_change": relative_change(ref, cmp),
        "mean_abs_change": delta.abs().mean().item(),
        "max_abs_change": delta.abs().max().item(),
    }


def split_heads(tensor, heads):
    batch, seq_len, width = tensor.shape
    if width % heads:
        raise ValueError(f"Projection width {width} is not divisible by {heads} heads")
    return tensor.reshape(batch, seq_len, heads, width // heads).permute(0, 2, 1, 3)


def capture_one_forward(unet, model_input, timestep, prompt_embeds, added_cond_kwargs,
                        grid_module, target, attention):
    captured = {}
    active = {"enabled": True}

    def store(name, value):
        if active["enabled"] and torch.is_tensor(value):
            captured[name] = value.detach().clone()

    def grid_hook(module, inputs):
        feature_map = inputs[0]
        if torch.is_tensor(feature_map) and feature_map.ndim == 4:
            captured["grid_hw"] = tuple(int(v) for v in feature_map.shape[-2:])

    def block_hook(module, inputs):
        store("X", inputs[0])

    def attn_input_hook(module, inputs):
        store("attn1_input", inputs[0])

    def q_hook(module, inputs, output):
        store("Q_projected", output)

    def k_hook(module, inputs, output):
        store("K_projected", output)

    def v_hook(module, inputs, output):
        store("V_projected", output)

    handles = [
        grid_module.register_forward_pre_hook(grid_hook),
        target.register_forward_pre_hook(block_hook),
        attention.register_forward_pre_hook(attn_input_hook),
        attention.to_q.register_forward_hook(q_hook),
        attention.to_k.register_forward_hook(k_hook),
        attention.to_v.register_forward_hook(v_hook),
    ]

    q_norm = getattr(attention, "norm_q", None)
    k_norm = getattr(attention, "norm_k", None)
    if q_norm is not None:
        handles.append(q_norm.register_forward_hook(
            lambda module, inputs, output: store("Q_used", output)
        ))
    if k_norm is not None:
        handles.append(k_norm.register_forward_hook(
            lambda module, inputs, output: store("K_used", output)
        ))

    try:
        with torch.inference_mode():
            unet(
                sample=model_input,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )
    finally:
        active["enabled"] = False
        for handle in handles:
            handle.remove()

    required = ["grid_hw", "X", "attn1_input", "Q_projected", "K_projected", "V_projected"]
    missing = [key for key in required if key not in captured]
    if missing:
        raise RuntimeError(f"Missing N1 captures: {missing}")

    captured["Q"] = captured.get("Q_used", captured["Q_projected"])
    captured["K"] = captured.get("K_used", captured["K_projected"])
    captured["V"] = captured["V_projected"]
    return captured


def sparse_self_attention(q_heads, k_heads, query_points, scale):
    seq_len = q_heads.shape[2]
    points = torch.tensor(query_points, device=q_heads.device, dtype=torch.long)
    if points.numel() == 0:
        return torch.empty(
            (q_heads.shape[0], q_heads.shape[1], 0, seq_len),
            device=q_heads.device,
        )
    if points.min().item() < 0 or points.max().item() >= seq_len:
        raise ValueError(f"Query points must be in [0, {seq_len - 1}]")
    selected_q = q_heads.index_select(2, points)
    logits = torch.matmul(selected_q, k_heads.transpose(-1, -2)) * scale
    return torch.softmax(logits, dim=-1)


@torch.inference_mode()
def topk_spatial_attention(q_heads, k_heads, top_k, chunk_size, scale):
    batch, heads, seq_len, _ = q_heads.shape
    if not 1 <= top_k <= seq_len:
        raise ValueError(f"top-k must be between 1 and {seq_len}")
    if chunk_size < 1:
        raise ValueError("query-chunk-size must be positive")

    top_indices = torch.empty(
        (batch, heads, seq_len, top_k), device=q_heads.device, dtype=torch.int32
    )
    top_weights = torch.empty(
        (batch, heads, seq_len, top_k), device=q_heads.device, dtype=torch.float32
    )
    self_weights = torch.empty(
        (batch, heads, seq_len), device=q_heads.device, dtype=torch.float32
    )
    received_weights = torch.zeros(
        (batch, heads, seq_len), device=q_heads.device, dtype=torch.float32
    )
    entropy_sum = torch.zeros((batch, heads), device=q_heads.device)
    max_weight_sum = torch.zeros((batch, heads), device=q_heads.device)
    key_transposed = k_heads.transpose(-1, -2)

    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        logits = torch.matmul(q_heads[:, :, start:end], key_transposed) * scale
        weights = torch.softmax(logits, dim=-1)
        values, indices = torch.topk(weights, k=top_k, dim=-1)

        top_indices[:, :, start:end] = indices.to(torch.int32)
        top_weights[:, :, start:end] = values
        received_weights += weights.sum(dim=2)

        own_indices = torch.arange(start, end, device=q_heads.device)
        self_weights[:, :, start:end] = weights.gather(
            -1,
            own_indices.view(1, 1, -1, 1).expand(batch, heads, -1, 1),
        ).squeeze(-1)
        entropy_sum += -(
            weights.clamp_min(1e-12) * weights.clamp_min(1e-12).log()
        ).sum(dim=-1).sum(dim=-1)
        max_weight_sum += values[..., 0].sum(dim=-1)

    return {
        "top_key_indices": top_indices,
        "top_attention_weights": top_weights,
        "self_attention_weights": self_weights,
        "mean_attention_received_by_key": received_weights / seq_len,
        "mean_query_entropy_by_head": (entropy_sum / seq_len).squeeze(0),
        "mean_top1_weight_by_head": (max_weight_sum / seq_len).squeeze(0),
    }


def main():
    args = parse_args()
    model_path = Path(args.model).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading local SDXL checkpoint on {device} ({dtype})")

    pipe = StableDiffusionXLPipeline.from_single_file(
        str(model_path),
        torch_dtype=dtype,
        use_safetensors=True,
        local_files_only=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    unet = pipe.unet.eval()
    target = unet.get_submodule(args.target_block)
    attention = target.attn1
    grid_module_path = args.target_block.rsplit(".transformer_blocks.", 1)[0]
    grid_module = unet.get_submodule(grid_module_path)
    heads = attention.heads

    with torch.inference_mode():
        encoded = pipe.encode_prompt(
            prompt=args.prompt,
            prompt_2=args.prompt,
            negative_prompt="",
            negative_prompt_2="",
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
        )
    positive_embeds, empty_embeds, positive_pooled, empty_pooled = encoded

    generator = torch.Generator(device=device).manual_seed(args.seed)
    latents = torch.randn(
        (1, unet.config.in_channels, args.latent_size, args.latent_size),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    # Match the supplied single-forward experiment: raw seeded noise, before any scheduler update.
    model_input = latents
    timestep = torch.tensor([args.timestep], device=device, dtype=torch.long)

    time_ids = torch.tensor(
        [[1024, 1024, 0, 0, 1024, 1024]],
        device=device,
        dtype=dtype,
    )
    positive_added = {"text_embeds": positive_pooled, "time_ids": time_ids}
    empty_added = {"text_embeds": empty_pooled, "time_ids": time_ids}

    print(f"UNet timestep (single pre-update forward): {args.timestep}")
    print("Running conditional and empty-prompt UNet forwards on identical input...")
    positive = capture_one_forward(
        unet, model_input, timestep, positive_embeds, positive_added,
        grid_module, target, attention,
    )
    empty = capture_one_forward(
        unet, model_input, timestep, empty_embeds, empty_added,
        grid_module, target, attention,
    )

    grid_h, grid_w = positive["grid_hw"]
    if empty["grid_hw"] != (grid_h, grid_w):
        raise RuntimeError("Conditional and empty-prompt spatial grids do not match")
    batch, seq_len, width = positive["Q"].shape
    if seq_len != grid_h * grid_w:
        raise RuntimeError(f"Q sequence {seq_len} != grid {grid_h}x{grid_w}")
    if len(args.query_points) and max(args.query_points) >= seq_len:
        raise ValueError(f"query-points must be below {seq_len}")
    if args.top_k > seq_len:
        raise ValueError(f"top-k must be at most {seq_len}")

    q_pos = split_heads(positive["Q"], heads).float()
    q_emp = split_heads(empty["Q"], heads).float()
    k_pos = split_heads(positive["K"], heads).float()
    k_emp = split_heads(empty["K"], heads).float()
    v_pos = split_heads(positive["V"], heads).float()
    v_emp = split_heads(empty["V"], heads).float()

    head_dim = q_pos.shape[-1]
    scale = float(getattr(attention, "scale", head_dim ** -0.5))
    sparse_pos = sparse_self_attention(q_pos, k_pos, args.query_points, scale)
    sparse_emp = sparse_self_attention(q_emp, k_emp, args.query_points, scale)
    spatial_pos = topk_spatial_attention(
        q_pos, k_pos, args.top_k, args.query_chunk_size, scale
    )
    spatial_emp = topk_spatial_attention(
        q_emp, k_emp, args.top_k, args.query_chunk_size, scale
    )

    q_cosine = F.cosine_similarity(q_pos, q_emp, dim=-1)
    per_position = {
        "X_delta_norm": (positive["X"].float() - empty["X"].float())
            .norm(dim=-1).reshape(batch, grid_h, grid_w),
        "Q_delta_norm_by_head": (q_pos - q_emp).norm(dim=-1)
            .reshape(batch, heads, grid_h, grid_w),
        "Q_cosine_by_head": q_cosine.reshape(batch, heads, grid_h, grid_w),
        "K_delta_norm_by_head": (k_pos - k_emp).norm(dim=-1)
            .reshape(batch, heads, grid_h, grid_w),
        "V_delta_norm_by_head": (v_pos - v_emp).norm(dim=-1)
            .reshape(batch, heads, grid_h, grid_w),
    }

    with torch.inference_mode():
        q1_manual = F.linear(
            positive["attn1_input"],
            attention.to_q.weight,
            attention.to_q.bias,
        )
        q_projection_check = (
            q1_manual.float() - positive["Q_projected"].float()
        ).abs().max().item()

    summary = {
        "target_block": args.target_block,
        "attention_module": args.target_block + ".attn1",
        "tested_stage": "single UNet forward before any scheduler latent update",
        "comparison": (
            "same initial latent and timestep; positive prompt vs empty negative prompt"
        ),
        "seed": args.seed,
        "timestep": args.timestep,
        "spatial_grid": [grid_h, grid_w],
        "heads": heads,
        "head_dim": head_dim,
        "X_shape": list(positive["X"].shape),
        "attn1_input_shape": list(positive["attn1_input"].shape),
        "Q_shape": list(positive["Q"].shape),
        "Q_heads_shape": list(q_pos.shape),
        "N1_only_no_attn2_hooks": True,
        "positive_vs_empty": {
            "X": tensor_stats(empty["X"], positive["X"]),
            "attn1_input": tensor_stats(empty["attn1_input"], positive["attn1_input"]),
            "Q": tensor_stats(q_emp, q_pos),
            "Q_mean_cosine_per_head": q_cosine.mean(dim=(0, 2)).cpu().tolist(),
            "K": tensor_stats(k_emp, k_pos),
            "V": tensor_stats(v_emp, v_pos),
        },
        "Q_projection_check_max_abs": q_projection_check,
        "sparse_QK_attention_query_indices": args.query_points,
        "sparse_QK_attention_query_yx": [
            [int(index // grid_w), int(index % grid_w)]
            for index in args.query_points
        ],
        "sparse_QK_attention_shape": list(sparse_pos.shape),
        "full_spatial_query_count": seq_len,
        "spatial_top_k": args.top_k,
        "query_chunk_size": args.query_chunk_size,
        "N1_spatial_attention_summary": {
            "prompt_mean_query_entropy_by_head":
                spatial_pos["mean_query_entropy_by_head"].cpu().tolist(),
            "empty_mean_query_entropy_by_head":
                spatial_emp["mean_query_entropy_by_head"].cpu().tolist(),
            "prompt_mean_top1_weight_by_head":
                spatial_pos["mean_top1_weight_by_head"].cpu().tolist(),
            "empty_mean_top1_weight_by_head":
                spatial_emp["mean_top1_weight_by_head"].cpu().tolist(),
        },
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "N1_first_forward_prompt_vs_empty.npz"
    arrays = {
        "X_prompt": positive["X"].float().cpu().numpy(),
        "X_empty": empty["X"].float().cpu().numpy(),
        "attn1_input_prompt": positive["attn1_input"].float().cpu().numpy(),
        "attn1_input_empty": empty["attn1_input"].float().cpu().numpy(),
        "Q_prompt_heads": q_pos.cpu().numpy(),
        "Q_empty_heads": q_emp.cpu().numpy(),
        "K_prompt_heads": k_pos.cpu().numpy(),
        "K_empty_heads": k_emp.cpu().numpy(),
        "V_prompt_heads": v_pos.cpu().numpy(),
        "V_empty_heads": v_emp.cpu().numpy(),
        "sparse_QK_attention_prompt": sparse_pos.cpu().numpy(),
        "sparse_QK_attention_empty": sparse_emp.cpu().numpy(),
        "top_spatial_key_indices_prompt":
            spatial_pos["top_key_indices"].cpu().numpy(),
        "top_spatial_key_indices_empty":
            spatial_emp["top_key_indices"].cpu().numpy(),
        "top_spatial_attention_weights_prompt":
            spatial_pos["top_attention_weights"].cpu().numpy(),
        "top_spatial_attention_weights_empty":
            spatial_emp["top_attention_weights"].cpu().numpy(),
        "self_attention_weights_prompt":
            spatial_pos["self_attention_weights"].cpu().numpy(),
        "self_attention_weights_empty":
            spatial_emp["self_attention_weights"].cpu().numpy(),
        "mean_attention_received_by_key_prompt":
            spatial_pos["mean_attention_received_by_key"].cpu().numpy(),
        "mean_attention_received_by_key_empty":
            spatial_emp["mean_attention_received_by_key"].cpu().numpy(),
    }
    arrays.update({name: value.cpu().numpy() for name, value in per_position.items()})
    np.savez_compressed(npz_path, **arrays)

    json_path = output_dir / "summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for name in ("X", "attn1_input", "Q", "K", "V"):
        print(f"{name} prompt-vs-empty:", summary["positive_vs_empty"][name])
    print("Q projection check max abs:", q_projection_check)
    print("Saved:", npz_path)
    print("Saved:", json_path)


if __name__ == "__main__":
    main()
