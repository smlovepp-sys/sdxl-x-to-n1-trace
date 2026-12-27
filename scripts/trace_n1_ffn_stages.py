#!/usr/bin/env python3
"""Capture native N1, attention-residual, FFN-branch, and block-output states."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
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
    parser.add_argument("--output-dir", default="N1_FFN_STAGE_TRACE")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--target-block", default=DEFAULT_TARGET)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timestep", type=int, default=500)
    parser.add_argument("--latent-size", type=int, default=128)
    return parser.parse_args()


def first_tensor(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item):
                return item
    raise TypeError(f"Expected tensor output, got {type(output).__name__}")


def state_stats(reference, value):
    ref = reference.float()
    current = value.float()
    delta = current - ref
    return {
        "relative_change_from_reference": (
            torch.linalg.vector_norm(delta)
            / (torch.linalg.vector_norm(ref) + 1e-12)
        ).item(),
        "mean_abs_delta": delta.abs().mean().item(),
        "max_abs_delta": delta.abs().max().item(),
        "state_rms": current.square().mean().sqrt().item(),
        "delta_rms": delta.square().mean().sqrt().item(),
    }


def spatial_frequency_profile(tensor, height, width):
    """Aggregate spatial spectral energy across batch/channels, excluding DC."""
    batch, seq_len, channels = tensor.shape
    if seq_len != height * width:
        raise ValueError(f"{seq_len=} does not match spatial grid {height}x{width}")
    feature_map = tensor.float().reshape(batch, height, width, channels)
    feature_map = feature_map.permute(0, 3, 1, 2)

    # Remove each channel's spatial mean so the DC component cannot dominate.
    feature_map = feature_map - feature_map.mean(dim=(-2, -1), keepdim=True)
    spectrum = torch.fft.rfft2(feature_map, norm="ortho")
    power = spectrum.abs().square().mean(dim=(0, 1))

    fy = torch.fft.fftfreq(height, device=tensor.device).abs()
    fx = torch.fft.rfftfreq(width, device=tensor.device)
    radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
    masks = {
        "low": radius <= 0.125,
        "mid": (radius > 0.125) & (radius <= 0.25),
        "high": radius > 0.25,
    }
    total = power.sum().clamp_min(1e-20)
    return {
        f"{name}_energy_fraction": (power[mask].sum() / total).item()
        for name, mask in masks.items()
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
    block = unet.get_submodule(args.target_block)
    attn1 = block.attn1
    attn2 = block.attn2
    grid_module_path = args.target_block.rsplit(".transformer_blocks.", 1)[0]
    grid_module = unet.get_submodule(grid_module_path)

    with torch.inference_mode():
        encoded = pipe.encode_prompt(
            prompt=args.prompt,
            prompt_2=args.prompt,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )
        prompt_embeds, pooled_embeds = encoded[0], encoded[2]

    time_ids = torch.tensor(
        [[1024, 1024, 0, 0, 1024, 1024]], device=device, dtype=dtype
    )
    added_cond_kwargs = {"text_embeds": pooled_embeds, "time_ids": time_ids}
    generator = torch.Generator(device=device).manual_seed(args.seed)
    latent = torch.randn(
        (1, unet.config.in_channels, args.latent_size, args.latent_size),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    timestep = torch.tensor([args.timestep], device=device, dtype=torch.long)

    captured = {}

    def store(name, value):
        if torch.is_tensor(value):
            captured[name] = value.detach().clone()

    def grid_hook(module, inputs):
        feature_map = inputs[0]
        if torch.is_tensor(feature_map) and feature_map.ndim == 4:
            captured["grid_hw"] = tuple(int(v) for v in feature_map.shape[-2:])

    def block_input_hook(module, inputs):
        store("X0_block_input", inputs[0])

    def attn1_input_hook(module, inputs):
        store("attn1_actual_input", inputs[0])

    def after_attn1_residual_hook(module, inputs):
        # norm2 receives hidden_states after attn1 output has been residual-added.
        store("X1_after_attn1_residual", inputs[0])

    def before_ffn_hook(module, inputs):
        # norm3 receives hidden_states after attn2 output has been residual-added.
        store("X2_before_ffn_after_attn2", inputs[0])

    def attn1_output_hook(module, inputs, output):
        store("attn1_branch_output", first_tensor(output))

    def attn2_output_hook(module, inputs, output):
        store("attn2_branch_output", first_tensor(output))

    def ffn_output_hook(module, inputs, output):
        store("ffn_branch_output", first_tensor(output))

    def block_output_hook(module, inputs, output):
        store("block_output_after_ffn", first_tensor(output))

    def q_hook(module, inputs, output):
        store("N1_Q_projected", output)

    def k_hook(module, inputs, output):
        store("N1_K_projected", output)

    def v_hook(module, inputs, output):
        store("N1_V_projected", output)

    handles = [
        grid_module.register_forward_pre_hook(grid_hook),
        block.register_forward_pre_hook(block_input_hook),
        block.register_forward_hook(block_output_hook),
        block.norm2.register_forward_pre_hook(after_attn1_residual_hook),
        block.norm3.register_forward_pre_hook(before_ffn_hook),
        attn1.register_forward_pre_hook(attn1_input_hook),
        attn1.register_forward_hook(attn1_output_hook),
        attn1.to_q.register_forward_hook(q_hook),
        attn1.to_k.register_forward_hook(k_hook),
        attn1.to_v.register_forward_hook(v_hook),
        attn2.register_forward_hook(attn2_output_hook),
        block.ff.register_forward_hook(ffn_output_hook),
    ]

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
        for handle in handles:
            handle.remove()

    required = [
        "grid_hw",
        "X0_block_input",
        "attn1_actual_input",
        "X1_after_attn1_residual",
        "X2_before_ffn_after_attn2",
        "attn1_branch_output",
        "attn2_branch_output",
        "ffn_branch_output",
        "block_output_after_ffn",
        "N1_Q_projected",
        "N1_K_projected",
        "N1_V_projected",
    ]
    missing = [key for key in required if key not in captured]
    if missing:
        raise RuntimeError(f"Missing stage captures: {missing}")

    grid_h, grid_w = captured["grid_hw"]
    stages = [
        "X0_block_input",
        "X1_after_attn1_residual",
        "X2_before_ffn_after_attn2",
        "block_output_after_ffn",
    ]
    stage_profiles = {}
    for name in stages:
        stage_profiles[name] = spatial_frequency_profile(
            captured[name], grid_h, grid_w
        )
    delta_profiles = {
        "attn1_residual_delta": spatial_frequency_profile(
            captured["X1_after_attn1_residual"] - captured["X0_block_input"],
            grid_h,
            grid_w,
        ),
        "attn2_residual_delta": spatial_frequency_profile(
            captured["X2_before_ffn_after_attn2"]
            - captured["X1_after_attn1_residual"],
            grid_h,
            grid_w,
        ),
        "ffn_and_block_postprocessing_delta": spatial_frequency_profile(
            captured["block_output_after_ffn"]
            - captured["X2_before_ffn_after_attn2"],
            grid_h,
            grid_w,
        ),
    }

    reference = captured["X0_block_input"]
    metrics = {}
    for name in stages:
        metrics[name] = state_stats(reference, captured[name])
    metrics["attn1_branch_output"] = {
        "rms": captured["attn1_branch_output"].float().square().mean().sqrt().item()
    }
    metrics["attn2_branch_output"] = {
        "rms": captured["attn2_branch_output"].float().square().mean().sqrt().item()
    }
    metrics["ffn_branch_output"] = {
        "rms": captured["ffn_branch_output"].float().square().mean().sqrt().item()
    }
    metrics["ffn_branch_vs_pre_ffn_relative"] = (
        torch.linalg.vector_norm(captured["ffn_branch_output"].float())
        / (
            torch.linalg.vector_norm(
                captured["X2_before_ffn_after_attn2"].float()
            )
            + 1e-12
        )
    ).item()

    summary = {
        "target_block": args.target_block,
        "N1_module": args.target_block + ".attn1",
        "actual_diffusers_order": [
            "block input X0",
            "attn1 on norm1(X0)",
            "add attn1 residual -> X1",
            "attn2 on norm2(X1)",
            "add attn2 residual",
            "norm3",
            "FFN",
            "add FFN residual -> block output",
        ],
        "tested_stage": "single UNet forward before any scheduler latent update",
        "seed": args.seed,
        "timestep": args.timestep,
        "spatial_grid": [grid_h, grid_w],
        "heads": attn1.heads,
        "head_dim": captured["N1_Q_projected"].shape[-1] // attn1.heads,
        "captured_shapes": {
            name: list(value.shape)
            for name, value in captured.items()
            if torch.is_tensor(value)
        },
        "stage_metrics_vs_block_input": metrics,
        "spatial_frequency_energy_fraction": {
            "bands_cycles_per_grid_pixel": {
                "low": "<=0.125",
                "mid": "(0.125, 0.25]",
                "high": ">0.25",
            },
            "states": stage_profiles,
            "deltas": delta_profiles,
        },
        "interpretation_note": (
            "FFN follows attn2 in this Diffusers BasicTransformerBlock. "
            "The captured FFN contribution therefore cannot alter this same block's "
            "already-computed attn2 query; it can affect subsequent blocks."
        ),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tensor_path = output_dir / "N1_FFN_stages.npz"
    arrays = {
        name: tensor.float().cpu().numpy()
        for name, tensor in captured.items()
        if torch.is_tensor(tensor)
    }
    for name in (
        "attn1_residual_delta",
        "attn2_residual_delta",
        "ffn_and_block_postprocessing_delta",
    ):
        delta = {
            "attn1_residual_delta":
                captured["X1_after_attn1_residual"] - captured["X0_block_input"],
            "attn2_residual_delta":
                captured["X2_before_ffn_after_attn2"]
                - captured["X1_after_attn1_residual"],
            "ffn_and_block_postprocessing_delta":
                captured["block_output_after_ffn"]
                - captured["X2_before_ffn_after_attn2"],
        }[name]
        arrays[name] = delta.float().cpu().numpy()
    np.savez_compressed(tensor_path, **arrays)

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Diffusers order: attn1 -> attn2 -> FFN")
    print("Grid:", grid_h, "x", grid_w)
    for name in stages:
        print(name, metrics[name])
        print("  spectrum:", stage_profiles[name])
    print("FFN branch:", metrics["ffn_branch_output"])
    print("Saved:", tensor_path)
    print("Saved:", summary_path)


if __name__ == "__main__":
    main()
