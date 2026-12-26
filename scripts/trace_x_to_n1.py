#!/usr/bin/env python3
"""Trace an SDXL block input through attn1 into the next cross-attention."""

import argparse
import json
import re
from pathlib import Path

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
    parser.add_argument("--model", required=True, help="Local SDXL .safetensors checkpoint")
    parser.add_argument("--output", default="X_TO_N1_repeat_summary.json")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--target-block", default=DEFAULT_TARGET)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--timesteps", nargs="+", type=int, default=[250, 500, 750])
    parser.add_argument("--latent-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--device", default=None, help="Defaults to CUDA when available")
    return parser.parse_args()


def relative_change(before, after):
    before = before.float()
    after = after.float()
    return (
        torch.linalg.vector_norm(after - before)
        / (torch.linalg.vector_norm(before) + 1e-12)
    ).item()


def cosine_global(left, right):
    left = left.float().reshape(-1)
    right = right.float().reshape(-1)
    return F.cosine_similarity(left[None], right[None], dim=1).item()


def split_heads(tensor, heads):
    batch, seq_len, channels = tensor.shape
    if channels % heads:
        raise ValueError(f"Projection width {channels} is not divisible by {heads} heads")
    head_dim = channels // heads
    return tensor.reshape(batch, seq_len, heads, head_dim).permute(0, 2, 1, 3)


def get_tokens(tokenizer, prompt):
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


def main():
    args = parse_args()
    model_path = Path(args.model).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32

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
    attn2 = block.attn2
    norm2 = block.norm2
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

    tokens = get_tokens(pipe.tokenizer_2, args.prompt)
    time_ids = torch.tensor(
        [[
            args.image_size,
            args.image_size,
            0,
            0,
            args.image_size,
            args.image_size,
        ]],
        device=device,
        dtype=dtype,
    )
    added_cond_kwargs = {"text_embeds": pooled_embeds, "time_ids": time_ids}

    captured = {}
    hook_state = {"enabled": True, "calls": {}}

    def save(name, value, hook_name):
        if not hook_state["enabled"]:
            return
        hook_state["calls"][hook_name] = hook_state["calls"].get(hook_name, 0) + 1
        if torch.is_tensor(value):
            captured[name] = value.detach().clone()

    def block_input_hook(module, inputs):
        save("X0", inputs[0], "block_input")

    def norm2_input_hook(module, inputs):
        save("X1", inputs[0], "norm2_input")

    def norm2_output_hook(module, inputs, output):
        save("norm2_X1", output, "norm2_output")

    def attn1_output_hook(module, inputs, output):
        value = output[0] if isinstance(output, tuple) else output
        save("attn1_output", value, "attn1_output")

    def q_hook(module, inputs, output):
        save("Q1_raw", output, "attn2_to_q")

    def k_hook(module, inputs, output):
        save("K_raw", output, "attn2_to_k")

    handles = [
        block.register_forward_pre_hook(block_input_hook),
        norm2.register_forward_pre_hook(norm2_input_hook),
        norm2.register_forward_hook(norm2_output_hook),
        block.attn1.register_forward_hook(attn1_output_hook),
        attn2.to_q.register_forward_hook(q_hook),
        attn2.to_k.register_forward_hook(k_hook),
    ]

    runs = []
    try:
        for seed in args.seeds:
            generator = torch.Generator(device=device).manual_seed(seed)
            latent = torch.randn(
                (1, 4, args.latent_size, args.latent_size),
                generator=generator,
                device=device,
                dtype=dtype,
            )

            for timestep_value in args.timesteps:
                captured.clear()
                hook_state["calls"].clear()
                hook_state["enabled"] = True
                timestep = torch.tensor([timestep_value], device=device, dtype=torch.long)

                with torch.inference_mode():
                    unet(
                        sample=latent,
                        timestep=timestep,
                        encoder_hidden_states=prompt_embeds,
                        added_cond_kwargs=added_cond_kwargs,
                        return_dict=False,
                    )

                required = ["X0", "X1", "norm2_X1", "Q1_raw", "K_raw"]
                missing = [name for name in required if name not in captured]
                if missing:
                    raise RuntimeError(f"Missing captured tensors: {missing}")

                # Snapshot native-forward captures before computing the baseline.
                x0 = captured["X0"].detach().clone()
                x1 = captured["X1"].detach().clone()
                norm2_x1 = captured["norm2_X1"].detach().clone()
                q1_raw = captured["Q1_raw"].detach().clone()
                k1_raw = captured["K_raw"].detach().clone()
                native_hook_calls = dict(hook_state["calls"])

                # Prevent synthetic baseline projections from overwriting native captures.
                hook_state["enabled"] = False
                with torch.inference_mode():
                    q0_raw = attn2.to_q(norm2(x0))
                    q1_check = attn2.to_q(norm2_x1)

                    norm_q = getattr(attn2, "norm_q", None)
                    norm_k = getattr(attn2, "norm_k", None)
                    q0 = norm_q(q0_raw) if norm_q is not None else q0_raw
                    q1 = norm_q(q1_raw) if norm_q is not None else q1_raw
                    k1 = norm_k(k1_raw) if norm_k is not None else k1_raw

                    q0_heads = split_heads(q0, heads).float()
                    q1_heads = split_heads(q1, heads).float()
                    k1_heads = split_heads(k1, heads).float()

                    head_dim = q1_heads.shape[-1]
                    scale = float(getattr(attn2, "scale", head_dim ** -0.5))
                    logits0 = torch.einsum(
                        "bhid,bhjd->bhij", q0_heads, k1_heads
                    ) * scale
                    logits1 = torch.einsum(
                        "bhid,bhjd->bhij", q1_heads, k1_heads
                    ) * scale
                    weights0 = torch.softmax(logits0, dim=-1)
                    weights1 = torch.softmax(logits1, dim=-1)

                    # [heads, text_positions], averaged over batch and spatial queries.
                    mean0 = weights0.mean(dim=(0, 2))
                    mean1 = weights1.mean(dim=(0, 2))
                    p = weights0.clamp_min(1e-12)
                    q = weights1.clamp_min(1e-12)
                    midpoint = (0.5 * (p + q)).clamp_min(1e-12)
                    js = 0.5 * (
                        (p * (p.log() - midpoint.log())).sum(dim=-1)
                        + (q * (q.log() - midpoint.log())).sum(dim=-1)
                    )

                token_deltas = []
                for item in tokens:
                    position = item["position"]
                    token_deltas.append(
                        {
                            **item,
                            "delta_by_head": (
                                mean1[:, position] - mean0[:, position]
                            ).cpu().tolist(),
                        }
                    )

                run = {
                    "seed": seed,
                    "timestep": timestep_value,
                    "hook_calls": native_hook_calls,
                    "X0_X1_exact_equal": torch.equal(x0, x1),
                    "X_max_abs_diff": (x1.float() - x0.float()).abs().max().item(),
                    "X_mean_abs_diff": (x1.float() - x0.float()).abs().mean().item(),
                    "attn1_output_norm": captured["attn1_output"].float().norm().item(),
                    "X_relative_change": relative_change(x0, x1),
                    "Q_relative_change": relative_change(q0_heads, q1_heads),
                    "Q_cosine": cosine_global(q0_heads, q1_heads),
                    "attention_mean_abs_change": (
                        weights1 - weights0
                    ).abs().mean().item(),
                    "attention_JS_mean": js.mean().item(),
                    "Q1_projection_check_max_abs": (
                        q1_check.float() - q1_raw.float()
                    ).abs().max().item(),
                    "token_delta_by_head": token_deltas,
                }
                runs.append(run)
                print(
                    f"seed={seed} t={timestep_value}: "
                    f"XΔ={run['X_relative_change']:.4f}, "
                    f"QΔ={run['Q_relative_change']:.4f}, "
                    f"Qcos={run['Q_cosine']:.4f}, "
                    f"attnJS={run['attention_JS_mean']:.5f}"
                )
    finally:
        for handle in handles:
            handle.remove()

    result = {
        "prompt": args.prompt,
        "target_block": args.target_block,
        "seeds": args.seeds,
        "timesteps": args.timesteps,
        "heads": heads,
        "tokens_are_tokenizer_2_positions": True,
        "attention_uses_all_77_text_positions": True,
        "attention_weights_are_reconstructed": True,
        "runs": runs,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
