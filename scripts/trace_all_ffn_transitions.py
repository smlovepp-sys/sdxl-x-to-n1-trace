#!/usr/bin/env python3
"""Trace attention/FFN stage transitions across SDXL UNet transformer blocks."""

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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local SDXL checkpoint path")
    parser.add_argument("--output-dir", default="ALL_FFN_TRANSITIONS")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timestep", type=int, default=500)
    parser.add_argument("--latent-size", type=int, default=128)
    parser.add_argument("--max-blocks", type=int, default=0,
                        help="0 captures every compatible UNet transformer block")
    return parser.parse_args()


def first_tensor(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item):
                return item
    raise TypeError(f"Expected tensor output, got {type(output).__name__}")


def relative_change(reference, value):
    reference = reference.float()
    value = value.float()
    return (
        torch.linalg.vector_norm(value - reference)
        / (torch.linalg.vector_norm(reference) + 1e-12)
    ).item()


@torch.inference_mode()
def frequency_profile(tensor, height, width):
    """Radial spatial power fractions; bands are fixed in grid-frequency units."""
    batch, seq_len, channels = tensor.shape
    if seq_len != height * width:
        raise ValueError(f"{seq_len=} does not match {height}x{width}")
    feature_map = tensor.float().reshape(batch, height, width, channels)
    feature_map = feature_map.permute(0, 3, 1, 2)
    feature_map = feature_map - feature_map.mean(dim=(-2, -1), keepdim=True)
    power = torch.fft.rfft2(feature_map, norm="ortho").abs().square().mean(dim=(0, 1))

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
        f"{name}_fraction": (power[mask].sum() / total).item()
        for name, mask in masks.items()
    }


def rms_map(tensor, height, width):
    batch, seq_len, channels = tensor.shape
    if seq_len != height * width:
        raise ValueError(f"{seq_len=} does not match {height}x{width}")
    return (
        tensor.float()
        .reshape(batch, height, width, channels)
        .square()
        .mean(dim=(0, 3))
        .sqrt()
    )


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

    candidates = []
    for name, module in unet.named_modules():
        if (
            name
            and type(module).__name__ == "BasicTransformerBlock"
            and all(hasattr(module, attr) for attr in ("attn1", "attn2", "norm2", "norm3", "ff"))
        ):
            candidates.append((name, module))
    if not candidates:
        raise RuntimeError(
            "No compatible BasicTransformerBlock modules found in this UNet."
        )
    if args.max_blocks > 0:
        candidates = candidates[:args.max_blocks]

    print(f"Capturing {len(candidates)} transformer blocks")
    per_block = {}
    handles = []

    def install_hooks(block_name, block):
        state = {}
        per_block[block_name] = state
        parent_path = block_name.rsplit(".transformer_blocks.", 1)[0]
        parent = unet.get_submodule(parent_path)

        def grid_hook(module, inputs):
            feature_map = inputs[0]
            if torch.is_tensor(feature_map) and feature_map.ndim == 4:
                state["grid_hw"] = tuple(int(v) for v in feature_map.shape[-2:])

        def capture_tensor(key):
            def hook(module, inputs):
                state[key] = inputs[0].detach().clone()
            return hook

        def branch_hook(key):
            def hook(module, inputs, output):
                state[key] = first_tensor(output).detach().clone()
            return hook

        def block_output_hook(module, inputs, output):
            state["block_output"] = first_tensor(output).detach().clone()
            finalize(block_name, state)

        handles.extend([
            parent.register_forward_pre_hook(grid_hook),
            block.register_forward_pre_hook(capture_tensor("block_input")),
            block.norm2.register_forward_pre_hook(capture_tensor("after_attn1_residual")),
            block.norm3.register_forward_pre_hook(capture_tensor("before_ffn_after_attn2")),
            block.attn1.register_forward_hook(branch_hook("attn1_branch")),
            block.attn2.register_forward_hook(branch_hook("attn2_branch")),
            block.ff.register_forward_hook(branch_hook("ffn_branch")),
            block.register_forward_hook(block_output_hook),
        ])

    def finalize(block_name, state):
        required = [
            "grid_hw",
            "block_input",
            "after_attn1_residual",
            "before_ffn_after_attn2",
            "attn1_branch",
            "attn2_branch",
            "ffn_branch",
            "block_output",
        ]
        missing = [key for key in required if key not in state]
        if missing:
            raise RuntimeError(f"{block_name}: missing captures {missing}")
        height, width = state["grid_hw"]
        x0 = state["block_input"]
        x1 = state["after_attn1_residual"]
        x2 = state["before_ffn_after_attn2"]
        x3 = state["block_output"]
        deltas = {
            "attn1_residual_delta": x1 - x0,
            "attn2_residual_delta": x2 - x1,
            "ffn_and_block_postprocessing_delta": x3 - x2,
        }
        states = {
            "block_input": x0,
            "after_attn1_residual": x1,
            "before_ffn_after_attn2": x2,
            "block_output": x3,
        }

        metrics = {
            "module": block_name,
            "grid_hw": [height, width],
            "state_relative_change_vs_block_input": {
                name: relative_change(x0, tensor)
                for name, tensor in states.items()
            },
            "state_frequency_profile": {
                name: frequency_profile(tensor, height, width)
                for name, tensor in states.items()
            },
            "delta_frequency_profile": {
                name: frequency_profile(tensor, height, width)
                for name, tensor in deltas.items()
            },
            "branch_rms": {
                name: tensor.float().square().mean().sqrt().item()
                for name, tensor in (
                    ("attn1", state["attn1_branch"]),
                    ("attn2", state["attn2_branch"]),
                    ("ffn", state["ffn_branch"]),
                )
            },
            "ffn_branch_rms_over_pre_ffn_rms": (
                state["ffn_branch"].float().square().mean().sqrt()
                / (x2.float().square().mean().sqrt() + 1e-12)
            ).item(),
        }
        state["metrics"] = metrics
        state["maps"] = {
            "block_input_rms": rms_map(x0, height, width),
            "after_attn1_rms": rms_map(x1, height, width),
            "before_ffn_rms": rms_map(x2, height, width),
            "block_output_rms": rms_map(x3, height, width),
            **{
                f"{name}_rms": rms_map(value, height, width)
                for name, value in deltas.items()
            },
        }
        # Release full-resolution activations after recording compact outputs.
        for key in required:
            if key != "grid_hw":
                state.pop(key, None)

    for name, module in candidates:
        install_hooks(name, module)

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

    missing_blocks = [
        name for name, state in per_block.items() if "metrics" not in state
    ]
    if missing_blocks:
        raise RuntimeError(f"Blocks did not execute: {missing_blocks}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = []
    arrays = {}
    for index, (name, _) in enumerate(candidates):
        state = per_block[name]
        layers.append(state["metrics"])
        prefix = f"block_{index:03d}"
        for map_name, tensor in state["maps"].items():
            arrays[f"{prefix}_{map_name}"] = tensor.cpu().numpy()

    npz_path = output_dir / "all_ffn_transition_maps.npz"
    np.savez_compressed(npz_path, **arrays)
    summary = {
        "tested_stage": "single UNet forward before any scheduler latent update",
        "seed": args.seed,
        "timestep": args.timestep,
        "latent_size": args.latent_size,
        "frequency_bands_cycles_per_grid_pixel": {
            "low": "<=0.125",
            "mid": "(0.125, 0.25]",
            "high": ">0.25",
        },
        "frequency_metric_note": (
            "These are radial FFT power fractions after removing per-channel DC. "
            "They are not automatically equivalent to a separately defined LF score."
        ),
        "diffusers_stage_order_per_basic_transformer_block": [
            "attn1",
            "attn1 residual add",
            "attn2",
            "attn2 residual add",
            "norm3",
            "ff",
            "FFN residual/block output",
        ],
        "blocks": layers,
        "npz_path": str(npz_path),
    }
    json_path = output_dir / "summary.json"
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for row in layers:
        ffn = row["delta_frequency_profile"]["ffn_and_block_postprocessing_delta"]
        print(
            f'{row["module"]}: grid={row["grid_hw"]} '
            f'X->out={row["state_relative_change_vs_block_input"]["block_output"]:.4f} '
            f'FFN-delta LF/MF/HF='
            f'{ffn["low_fraction"]:.3f}/'
            f'{ffn["mid_fraction"]:.3f}/'
            f'{ffn["high_fraction"]:.3f}'
        )
    print("Saved:", npz_path)
    print("Saved:", json_path)


if __name__ == "__main__":
    main()
