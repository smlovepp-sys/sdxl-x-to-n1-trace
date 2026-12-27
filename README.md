# SDXL N1 spatial Q trace

This repository is about the spatial self-attention stage called **N1** in the experimenter's terminology. In Diffusers, that module is `BasicTransformerBlock.attn1`. It is not the text cross-attention module `attn2`.

The central trace is the first UNet evaluation, before the scheduler updates the latent:

```text
initial noise + prompt conditioning
  → upstream UNet computation
  → X at the selected Transformer block
  → norm1(X) / actual attn1 input
  → attn1.to_q, to_k, to_v
  → N1 spatial QK attention
```

`X` is a spatial latent feature representation, not an RGB image. At the default 128×128 latent input, `down_blocks.1` operates on a 64×64 spatial grid. Each spatial location has a 640-channel state; the attention projections split that width into 10 heads × 64 dimensions. N1's Q, K, and V are all projected from the same spatial-side input. The attention sequence is spatial positions attending to spatial positions, not 77 text tokens.

The prompt can influence this X through computations upstream of the selected block. The test compares the positive prompt with an empty prompt while holding the initial noise and timestep fixed. This measures whether prompt conditioning changes the X/Q/K/V that arrive at N1. It does not claim X is made from text alone: the latent, timestep, and upstream learned computations also contribute.

## Run the N1 test

Pass the path to your local checkpoint:

```powershell
python scripts/trace_n1_first_forward.py `
  --model "D:\sd-webui-forge-neo\models\Stable-diffusion\YOUR_MODEL.safetensors" `
  --output-dir "N1_FIRST_FORWARD_TRACE"
```

By default, it uses the same style of standalone forward as the original test: seeded raw Gaussian noise, timestep 500, and no scheduler latent update. It runs that identical input once with the prompt and once with an empty prompt. This isolates the prompt-conditioned difference at the first UNet evaluation in this setup; it is not intended to reproduce every scheduler's production input scaling. It captures the selected block X, the actual input delivered to `attn1`, and native N1 Q/K/V. It computes QK attention in query chunks and records the top eight spatial keys for every spatial query, avoiding allocation of the full 10×4096×4096 matrix; a few selected query locations also retain their full spatial attention maps.

The outputs are:

- `summary.json`: shapes, prompt-vs-empty deltas, per-head Q cosine, and sparse-attention metadata.
- `N1_first_forward_prompt_vs_empty.npz`: spatial X/Q/K/V and 64×64 delta maps for both conditions, top-k spatial key locations and weights for every query, and selected-query full attention maps.

The Q projection check recomputes `attn1.to_q(attn1_input)` and compares it with the native `to_q` output. This validates the capture boundary; it is not itself a semantic result.

## Map the N1-updated state to prompt tokens

To see which lexical prompt positions receive attention at each spatial query after N1, run:

```powershell
python scripts/trace_n1_to_prompt_token_maps.py `
  --model "D:\path\to\your-sdxl-checkpoint.safetensors"
```

This captures the real `attn2` query **as a readout of the N1-updated spatial state**. It compares that native query with a counterfactual query computed from the same block input before N1, while holding the prompt K fixed. The output maps have spatial-query × lexical-token axes. BOS/EOS/padding and punctuation-only pieces are omitted from the lexical maps. Both the original 77-position softmax mass on lexical tokens and a distribution renormalized over lexical tokens only are saved; these answer different questions.

The script saves `N1_to_prompt_token_maps.npz` and `summary.json`. The maps show attention allocation, not a causal decomposition of each token's contribution to X. Token weights also remain tokenizer pieces (for example, repeated words have different positions).

## Inspect the N1/FFN stage transition

To compare the native residual stream around N1 and the feed-forward network, run:

```powershell
python scripts/trace_n1_ffn_stages.py `
  --model "D:\path\to\your-sdxl-checkpoint.safetensors"
```

It captures the block input, the state after the N1 (`attn1`) residual, the state before FFN, the FFN branch output, and the block output. It also reports low/mid/high spatial Fourier-energy fractions for those states and for the stage deltas, and saves the captured tensors to `N1_FFN_stages.npz`.

Important implementation detail: in Diffusers `BasicTransformerBlock`, the order is `attn1 → attn2 → FFN`, not `attn1 → FFN → attn2`. Thus FFN cannot change the already-computed `attn2` query in the same block; it can affect later blocks. The script records the actual module order so the measured transition is explicit. FFT band summaries are diagnostics, not by themselves proof of semantic “high-/low-frequency selection.”

To scan all compatible UNet transformer blocks in one first-forward pass and compare the N1 residual, N2 residual, and FFN-stage spatial maps, run:

```powershell
python scripts/trace_all_ffn_transitions.py `
  --model "D:\path\to\your-sdxl-checkpoint.safetensors"
```

This exports per-block stage metrics and compact RMS/delta maps. It can take longer than a single-block capture because it measures every transformer block. Its radial FFT fractions use fixed bands and are not interchangeable with another LF score unless the definitions match.

## Prior result in this repository

The earlier repeatability script and its output were focused on Diffusers `attn2` (text cross-attention), despite the original filename suggesting otherwise. They are retained as explicitly labeled legacy material:

- [`scripts/trace_attn2_followup_legacy.py`](scripts/trace_attn2_followup_legacy.py)
- [`results/legacy_attn2_repeat_summary.json`](results/legacy_attn2_repeat_summary.json)

Those measurements do **not** answer the N1 spatial-Q question and should not be cited as N1 results.

## Limits and feedback

- The prompt-vs-empty comparison shows conditioning-associated changes for one fixed noise sample and timestep; it is not by itself a causal decomposition of every upstream contribution.
- Q vectors are learned feature-space queries, not RGB pixels or direct semantic labels.
- Sparse QK maps show where selected spatial queries route attention over spatial keys. They are not final-image pixel attribution.
- Replications across seeds, prompts, checkpoints, and controlled upstream interventions are needed before generalizing.

Related prompt-to-spatial cross-attention work is not automatically a precedent for this N1 question. Corrections, closely matching N1 references, and replications are welcome.

The initial tracing question and measurements were provided by the experimenter; the N1 comparison harness and repository write-up were prepared collaboratively with AI assistance. No model weights are included. No license is granted at this time.
