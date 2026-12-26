# SDXL X → N1 Runtime Trace

An instrumented SDXL experiment tracing the state entering a Transformer block, its update through `attn1`, and the resulting query-to-text attention relation in `attn2`.

The original question behind this repository is operational: **where is the spatial state entering a particular attention block, how can it be captured and labeled, and how does its update alter the next cross-attention query?**

## What is measured

The default target is:

```text
down_blocks.1.attentions.0.transformer_blocks.0
```

For each seed and timestep, the script captures:

- `X0`: input to the selected `BasicTransformerBlock`.
- `X1`: state entering `norm2`, after the `attn1` residual update.
- Native `attn2.to_q` and `attn2.to_k` projections.
- A baseline `Q0 = to_q(norm2(X0))`, computed with the same model weights.
- The actual query `Q1`, captured during the native forward pass.
- Reconstructed attention weights for `Q0 × K` and `Q1 × K`, plus per-head token deltas.

`Q0` is a counterfactual baseline, not a query produced by the native forward pass. The reported attention weights are reconstructed from the captured Q/K projections using scaled dot-product and softmax; they are not captured from an attention kernel. All 77 text positions participate in softmax, including special/padding positions. The token table labels lexical positions using tokenizer 2.

## Run

Install PyTorch and Diffusers in the environment used to load your SDXL checkpoint, then run:

```bash
python scripts/trace_x_to_n1.py \
  --model /path/to/your/sdxl-checkpoint.safetensors \
  --output results/my_run.json \
  --seeds 42 43 44 \
  --timesteps 250 500 750
```

The script uses local checkpoint loading and does not upload model files. On Windows, quote paths containing spaces:

```powershell
python scripts/trace_x_to_n1.py --model "D:\models\your-model.safetensors"
```

## Observed repeat run

The checked-in result uses a locally supplied SDXL checkpoint whose identity is intentionally omitted, one prompt, three seeds (`42, 43, 44`), and three timesteps (`250, 500, 750`). Values below are mean ± sample standard deviation across the three seeds:

| Timestep | X relative change | Q relative change | Q cosine | Attention JS |
|---:|---:|---:|---:|---:|
| 250 | 0.6516 ± 0.0035 | 0.7650 ± 0.0083 | 0.7704 ± 0.0033 | 0.04016 ± 0.00110 |
| 500 | 0.5238 ± 0.0017 | 0.6545 ± 0.0032 | 0.8088 ± 0.0016 | 0.02722 ± 0.00071 |
| 750 | 0.4171 ± 0.0036 | 0.5948 ± 0.0078 | 0.8435 ± 0.0042 | 0.02985 ± 0.00113 |

In this run, head 7 had the largest average absolute lexical-token attention delta. Its spatially averaged attention to `background` increased by about `0.0344` at timestep 500 and `0.1327` at timestep 750, consistently across the three seeds. This is a measurement for this model, prompt, block, and setup—not evidence that the head semantically “represents background” or that these values are pixel-level attribution.

The full per-run, per-head token deltas are in [`results/X_TO_N1_repeat_summary.json`](results/X_TO_N1_repeat_summary.json).

## Interpretation limits

- The experiment traces the selected block. It does not record every upstream operation that constructed `X0`.
- A change in attention weights is not by itself a causal explanation of final image pixels.
- The repeated run covers one checkpoint and one prompt; broader claims require more prompts, checkpoints, and controlled interventions.
- `Q1_projection_check_max_abs = 0` checks that the captured query is reproducible with the same projection. It is an instrumentation consistency check, not independent evidence about model semantics.

## Related work and feedback sought

Related work analyzes or controls cross-attention, including [Prompt-to-Prompt](https://arxiv.org/abs/2208.01626), [DAAM](https://arxiv.org/abs/2210.04885), and [Attend-and-Excite](https://arxiv.org/abs/2301.13826). This repository does not claim those works are unrelated or that this tracing approach is novel. The open question is narrower:

> Are there prior papers, tutorials, or codebases that explicitly document the runtime provenance of an SDXL attention input state (`X`), capture its before/after residual states, and trace the resulting Q/K relation at the next attention stage?

Pointers to closely matching work, corrections to the tensor interpretation, and replication results on other checkpoints are welcome.

## Notes

The initial tracing question and measurements were provided by the experimenter; the repeatability harness and repository write-up were prepared collaboratively with AI assistance. No model weights are included. No license is granted at this time.
