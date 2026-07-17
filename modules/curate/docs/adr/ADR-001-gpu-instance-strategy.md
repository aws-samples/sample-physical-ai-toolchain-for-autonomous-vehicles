# ADR-001: GPU Instance Strategy for Curate Pipeline

**Date:** 2026-05-27  
**Status:** Accepted (revised)  
**Context:** GPU capacity in some regions is chronically constrained

## Decision

Use **g6e (NVIDIA L40S, 48GB VRAM) exclusively** for both Image Builder and pipeline ASG.
g6 (NVIDIA L4, 24GB VRAM) is **not sufficient** — the VllmCaptionStage OOMs.

## Rationale

- Cosmos-Reason2-8B loaded via vLLM consumes ~22GB VRAM for weights + KV cache
- L4 has 22.03GB usable → OOMs when trying to allocate activations
- FP8 quantization was investigated but cosmos-curate's sync VllmCaptionStage
  does not expose quantization parameters via the `split` CLI
- Tensor parallelism across multiple L4s was not effective (vLLM defaults to single GPU)
- The AMI itself is cross-compatible (both are sm_89 Ada Lovelace) — the
  limitation is purely runtime VRAM

## Instance Fallback Chain

Pipeline ASG: `g6e.12xlarge → g6e.4xlarge → g6e.2xlarge`
Image Builder: `g6e.xlarge → g6e.2xlarge`

## Consequences

- Pipeline requires patience when regional g6e capacity is constrained
- AMIs built on g6e.xlarge (Image Builder) work on all g6e sizes at runtime
- If capacity issues persist, consider deploying to us-east-2 (primary region)
  where g6e availability is typically better

## Rejected Alternatives

- **g6 (L4) + FP8 quantization:** cosmos-curate's sync captioning stage doesn't
  support `--vllm-async-quantization`. Requires upstream code changes.
- **g6.12xlarge tensor parallelism:** vLLM loads model on single GPU by default.
  Would need `tensor_parallel_size=4` but sync stage doesn't expose this.
- **Skipping captioning on L4:** Viable for partial runs but loses key metadata.
