#!/usr/bin/env python3
"""Trace N1's spatial update into the following text-token attention in the same block."""

import argparse
import json
import re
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
    parser.add_argument("--model", required=True, help="Local SDXL checkpoint path")
    parser.add_argument("--output-dir", default="N1_TO_TOKEN_TRACE")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--target-block", default=DEFAULT_TARGET)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timestep", type=int, default=500)
    parser.add_argument("--latent-size", type=int, default=128)
    parser.add_argument("--query-chunk-size", type=int, default=256)
    return parser.parse_args()


def split_heads(tensor, heads):
    batch, seq_len, width = tensor.shape
    if width % heads:
        raise ValueError(f"Projection width {width} is not divisible by {heads} heads")
    return tensor.reshape(batch, seq_len, heads, width // heads).permute(0, 2, 1, 3)


def lexical_tokens(tokenizer, prompt):
    encoded = tokenizer(
        prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    special_ids = set(tokenizer.all_special_ids)
    tokens = []
    for position, token_id in enumerate(encoded.input_ids[0].tolist()):
        if token_id in special_ids:
            continue
        text = tokenizer.decode(
            [token_id],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        if text and re.search(r"[\w]", text, flags=re.UNICODE):
            tokens.append(
                {"position": position, "token_id": int(token_id), "token": text}
            )
    return tokens


def normalize_for_attn2_input(block, hidden_states, timestep):
    norm_type = block.norm_type
    if norm_type == "ada_norm":
        normalized = block.norm2(hidden_states, timestep)
    elif norm_type in ("ada_norm_zero", "layer_norm", "layer_norm_i2vgen"):
        normalized = block.norm2(hidden_states)
    elif norm_type == "ada_norm_single":
        normalized = hidden_states
    else:
        normalized = block.norm2(hidden_states)

    if block.pos_embed is not None and norm_type != "ada_norm_single":
        normalized = block.pos_embed(normalized)
    return normalized


@torch.inference_mode()
def lexical_attention_maps(q_heads, k_heads, token_positions, scale, chunk_size):
    batch, heads, spatial_positions, _ = q_heads.shape
    if chunk_size < 1:
        raise ValueError("query-chunk-size must be positive")

    token_positions = torch.as_tensor(
        token_positions, device=q_heads.device, dtype=torch.long
    )
    token_count = token_positions.numel()
    native_lexical = torch.empty(
        (batch, heads, spatial_positions, token_count),
        device=q_heads.device,
        dtype=torch.float32,
    )
    lexical_renormalized = torch.empty_like(native_lexical)
    lexical_mass = torch.empty(
        (batch, heads, spatial_positions), device=q_heads.device, dtype=torch.float32
    )
    k_transposed = k_heads.transpose(-1, -2)

    for start in range(0, spatial_positions, chunk_size):
        end = min(start + chunk_size, spatial_positions)
        logits = torch.matmul(q_heads[:, :, start:end], k_transposed) * scale
        full_weights = torch.softmax(logits, dim=-1)
        selected = full_weights.index_select(-1, token_positions)
        mass = selected.sum(dim=-1, keepdim=True)

        native_lexical[:, :, start:end] = selected
        lexical_mass[:, :, start:end] = mass.squeeze(-1)
        lexical_renormalized[:, :, start:end] = selected / mass.clamp_min(1e-12)

    return native_lexical, lexical_renormalized, lexical_mass


def rel_change(reference, comparison):
    reference = reference.float()
    comparison = comparison.float()
    return (
        torch.linalg.vector_norm(comparison - reference)
        / (torch.linalg.vector_norm(reference) + 1e-12)
    ).item()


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
    block = unet.get_submodule(args.target_block)
    attn1 = block.attn1
    attn2 = block.attn2
    heads = attn2.heads

    with torch.inference_mode():
        encoded = pipe.encode_prompt(
            prompt=args.prompt,
            prompt_2=args.prompt,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )
        prompt_embeds, pooled_embeds = encoded[0], encoded[2]

    tokens1 = lexical_tokens(pipe.tokenizer, args.prompt)
    tokens2 = lexical_tokens(pipe.tokenizer_2, args.prompt)
    positions1 = [item["position"] for item in tokens1]
    positions2 = [item["position"] for item in tokens2]
    if positions1 != positions2:
        raise RuntimeError(
            "The two SDXL tokenizers do not align on lexical positions for this prompt; "
            "refusing to assign incorrect token labels."
        )
    tokens = tokens2
    token_positions = positions2
    if not token_positions:
        raise ValueError("No lexical prompt tokens remain after filtering.")

    time_ids = torch.tensor(
        [[1024, 1024, 0, 0, 1024, 1024]], device=device, dtype=dtype
    )
    added_cond_kwargs = {"text_embeds": pooled_embeds, "time_ids": time_ids}
    timestep = torch.tensor([args.timestep], device=device, dtype=torch.long)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    latent = torch.randn(
        (1, unet.config.in_channels, args.latent_size, args.latent_size),
        generator=generator,
        device=device,
        dtype=dtype,
    )

    captured = {}
    recording = {"enabled": True}

    def store(name, value):
        if recording["enabled"] and torch.is_tensor(value):
            captured[name] = value.detach().clone()

    def grid_hook(module, inputs):
        feature_map = inputs[0]
        if torch.is_tensor(feature_map) and feature_map.ndim == 4:
            captured["grid_hw"] = tuple(int(v) for v in feature_map.shape[-2:])

    def x0_hook(module, inputs):
        store("X0", inputs[0])

    def x1_hook(module, inputs):
        store("X1", inputs[0])

    def q_input_hook(module, inputs):
        store("N2_Q_input", inputs[0])

    def q_hook(module, inputs, output):
        store("Q2_projected", output)

    def k_hook(module, inputs, output):
        store("K2_projected", output)

    handles = [
        unet.get_submodule(args.target_block.rsplit(".transformer_blocks.", 1)[0])
            .register_forward_pre_hook(grid_hook),
        block.register_forward_pre_hook(x0_hook),
        block.norm2.register_forward_pre_hook(x1_hook),
        attn2.register_forward_pre_hook(q_input_hook),
        attn2.to_q.register_forward_hook(q_hook),
        attn2.to_k.register_forward_hook(k_hook),
    ]
    q_norm = getattr(attn2, "norm_q", None)
    k_norm = getattr(attn2, "norm_k", None)
    if q_norm is not None:
        handles.append(
            q_norm.register_forward_hook(
                lambda module, inputs, output: store("Q2_used", output)
            )
        )
    if k_norm is not None:
        handles.append(
            k_norm.register_forward_hook(
                lambda module, inputs, output: store("K2_used", output)
            )
        )

    try:
        with torch.inference_mode():
            unet(
                sample=latent,
                timestep=timestep,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )
    finally:
        recording["enabled"] = False
        for handle in handles:
            handle.remove()

    required = ["grid_hw", "X0", "X1", "N2_Q_input", "Q2_projected", "K2_projected"]
    missing = [key for key in required if key not in captured]
    if missing:
        raise RuntimeError(f"Missing captures: {missing}")

    x0 = captured["X0"].detach().clone()
    x1 = captured["X1"].detach().clone()
    n2_q_input = captured["N2_Q_input"].detach().clone()
    q1_raw = captured["Q2_projected"].detach().clone()
    k_raw = captured["K2_projected"].detach().clone()

    # Freeze native captures before computing the pre-N1 counterfactual query.
    with torch.inference_mode():
        n2_q_input_before_n1 = normalize_for_attn2_input(block, x0, timestep)
        q0_raw = attn2.to_q(n2_q_input_before_n1)
        q1_projection_check = attn2.to_q(n2_q_input)

        q_norm = getattr(attn2, "norm_q", None)
        k_norm = getattr(attn2, "norm_k", None)
        q0 = q_norm(q0_raw) if q_norm is not None else q0_raw
        q1 = q_norm(q1_raw) if q_norm is not None else q1_raw
        k = k_norm(k_raw) if k_norm is not None else k_raw

        q0_heads = split_heads(q0, heads).float()
        q1_heads = split_heads(q1, heads).float()
        k_heads = split_heads(k, heads).float()
        scale = float(getattr(attn2, "scale", q1_heads.shape[-1] ** -0.5))

        q0_native, q0_lexical, q0_mass = lexical_attention_maps(
            q0_heads, k_heads, token_positions, scale, args.query_chunk_size
        )
        q1_native, q1_lexical, q1_mass = lexical_attention_maps(
            q1_heads, k_heads, token_positions, scale, args.query_chunk_size
        )

        q1_projection_error = (
            q1_projection_check.float() - q1_raw.float()
        ).abs().max().item()
        q_cosine_by_position = F.cosine_similarity(q0_heads, q1_heads, dim=-1)

        # JS divergence between lexical-only distributions, per head and spatial query.
        p = q0_lexical.clamp_min(1e-12)
        q = q1_lexical.clamp_min(1e-12)
        midpoint = (0.5 * (p + q)).clamp_min(1e-12)
        js = 0.5 * (
            (p * (p.log() - midpoint.log())).sum(dim=-1)
            + (q * (q.log() - midpoint.log())).sum(dim=-1)
        )

    grid_h, grid_w = captured["grid_hw"]
    spatial_positions = q1.shape[1]
    if spatial_positions != grid_h * grid_w:
        raise RuntimeError(
            f"N2 Q has {spatial_positions} spatial positions but grid is {grid_h}x{grid_w}"
        )

    q0_native = q0_native[0].cpu()
    q1_native = q1_native[0].cpu()
    q0_lexical = q0_lexical[0].cpu()
    q1_lexical = q1_lexical[0].cpu()
    q0_mass = q0_mass[0].cpu()
    q1_mass = q1_mass[0].cpu()
    js = js[0].cpu()
    q_cosine_by_position = q_cosine_by_position[0].cpu()

    token_summary = []
    for index, token in enumerate(tokens):
        token_summary.append(
            {
                **token,
                "native_weight_mean_by_head_before_n1":
                    q0_native[:, :, index].mean(dim=1).tolist(),
                "native_weight_mean_by_head_after_n1":
                    q1_native[:, :, index].mean(dim=1).tolist(),
                "lexical_share_mean_by_head_before_n1":
                    q0_lexical[:, :, index].mean(dim=1).tolist(),
                "lexical_share_mean_by_head_after_n1":
                    q1_lexical[:, :, index].mean(dim=1).tolist(),
            }
        )

    summary = {
        "target_block": args.target_block,
        "N1_module": args.target_block + ".attn1",
        "token_readout_module": args.target_block + ".attn2",
        "tested_stage": "single UNet forward before any scheduler latent update",
        "comparison": (
            "counterfactual N2 query from X before N1 vs native N2 query after N1; "
            "same prompt, latent, timestep, and text K"
        ),
        "seed": args.seed,
        "timestep": args.timestep,
        "spatial_grid": [grid_h, grid_w],
        "heads": heads,
        "head_dim": q1_heads.shape[-1],
        "X0_shape": list(x0.shape),
        "X1_shape": list(x1.shape),
        "N2_Q_shape": list(q1.shape),
        "N2_K_shape": list(k.shape),
        "valid_lexical_tokens": tokens,
        "excluded_special_or_punctuation_positions": sorted(
            set(range(77)) - set(token_positions)
        ),
        "N1_update_relative_change_X": rel_change(x0, x1),
        "N1_update_relative_change_N2_Q": rel_change(q0_heads, q1_heads),
        "N1_update_N2_Q_mean_cosine": q_cosine_by_position.mean(dim=1).tolist(),
        "N1_update_lexical_attention_JS_mean": js.mean().item(),
        "lexical_mass_mean_before_n1": q0_mass.mean().item(),
        "lexical_mass_mean_after_n1": q1_mass.mean().item(),
        "N2_Q_projection_check_max_abs": q1_projection_error,
        "attention_definition": {
            "native_weights": "softmax over all 77 text positions; saved lexical columns retain their original mass",
            "lexical_share": "native lexical columns renormalized across valid word/numeric tokens only",
            "excluded_tokens": "special tokens and punctuation-only tokenizer-2 pieces",
        },
        "token_summary": token_summary,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "N1_to_prompt_token_maps.npz"
    np.savez_compressed(
        npz_path,
        token_positions=np.asarray(token_positions, dtype=np.int64),
        lexical_attention_native_before_n1=q0_native.numpy(),
        lexical_attention_native_after_n1=q1_native.numpy(),
        lexical_share_before_n1=q0_lexical.numpy(),
        lexical_share_after_n1=q1_lexical.numpy(),
        lexical_mass_by_query_before_n1=q0_mass.numpy(),
        lexical_mass_by_query_after_n1=q1_mass.numpy(),
        lexical_attention_js_by_head_and_query=js.numpy(),
        n2_q_cosine_by_head_and_query=q_cosine_by_position.numpy(),
    )
    json_path = output_dir / "summary.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("N1 X0 -> X1 relative change:", summary["N1_update_relative_change_X"])
    print("Counterfactual -> native N2 Q relative change:",
          summary["N1_update_relative_change_N2_Q"])
    print("Mean lexical attention JS:", summary["N1_update_lexical_attention_JS_mean"])
    print("Mean prompt-token mass in native 77-way softmax before/after N1:",
          summary["lexical_mass_mean_before_n1"],
          summary["lexical_mass_mean_after_n1"])
    print("N2 Q projection check max abs:", q1_projection_error)
    print("Valid lexical token count:", len(tokens))
    print("Saved:", npz_path)
    print("Saved:", json_path)


if __name__ == "__main__":
    main()
