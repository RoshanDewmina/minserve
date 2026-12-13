# 4-bit weight-only linear layer: interface contract

Owner: the serving-engine side (this folder). The kernel lives in `/mnt/project-files/triton-kernel/`.
Version: **v1 (2026-12-13)**. Any change bumps the version and is listed in the changelog at the bottom.

The engine replaces each `nn.Linear` in the transformer blocks (q/k/v/o projections and the
gate/up/down MLP projections) with a `QuantLinear`. `QuantLinear` stores the packed weights below and
calls one function. The kernel's only job is to make that function fast.

## The scheme in one line

**W4A16, asymmetric, group-wise along the input dimension, group size 128.**
Weights are 4-bit unsigned integers with one fp16 scale and one 4-bit zero point per group of 128
input channels. Activations and outputs stay fp16 (or bf16). This is the same family as GPTQ/AWQ.

## Notation

A PyTorch `nn.Linear(in_features=K, out_features=N)` has `weight` of shape `[N, K]` and computes
`y = x @ weight.T + bias`.

- `M`: number of tokens in the batch (rows of `x`). Decode steps have small `M` (1 to ~256), prefill has large `M`.
- `K`: input features. Must be a multiple of `G`.
- `N`: output features. Must be a multiple of 8.
- `G`: group size, **128** in v1 (the function takes it as an argument so 64 can be tried later).

## Tensors

| name      | dtype            | shape          | meaning |
|-----------|------------------|----------------|---------|
| `x`       | fp16 or bf16     | `[M, K]`       | activations, contiguous |
| `qweight` | int32            | `[K // 8, N]`  | 4-bit weights, 8 values per int32, packed **along K** |
| `scales`  | same as `x`      | `[K // G, N]`  | one scale per (group, output column) |
| `qzeros`  | uint8            | `[K // G, N]`  | zero point per (group, output column), values 0..15, **not packed** |
| `bias`    | same as `x` or None | `[N]`       | optional |
| output    | same as `x`      | `[M, N]`       | contiguous |

Note the transpose: `qweight` is indexed `[k, n]`, not `[n, k]` like `nn.Linear.weight`. Packing along K
means one int32 holds 8 consecutive input channels of a single output column, which is what a tiled
matmul loads when it walks the K dimension.

### Bit layout of `qweight`

For `p` in `0 .. K/8 - 1` and `i` in `0 .. 7`, the 4-bit value for input channel `k = 8*p + i` and
output column `n` sits in bits `4*i .. 4*i+3` of `qweight[p, n]` (nibble 0 is the least significant).

```
qweight[p, n] (int32) = q[8p+7] q[8p+6] ... q[8p+1] q[8p+0]
                         bits 31..28           bits 3..0
unpack: q[8p+i, n] = (qweight[p, n] >> (4*i)) & 0xF
```

int32 is signed, so use an arithmetic shift followed by `& 0xF` (the mask removes the sign bits).

### Dequantization

```
g = k // G
w[k, n] = (q[k, n] - qzeros[g, n]) * scales[g, n]       # w is W.T, shape [K, N]
y = x @ w + bias
```

Accumulate in fp32, cast the output to `x.dtype`.

## Function

```python
def quant_linear(x, qweight, scales, qzeros, group_size=128, bias=None) -> torch.Tensor:
    ...
```

- `x` may arrive as `[..., K]`; the engine flattens it to `[M, K]` before the call, so the kernel only needs 2-D.
- Must not modify its inputs. Must not allocate anything other than the output (no per-call dequantized weight copy; that would defeat the point).
- Must handle any `M >= 1`, including `M` not a multiple of the tile size.

The engine imports it like this, so put it at this path:

```python
from triton_kernel import quant_linear   # /mnt/project-files/triton-kernel/triton_kernel/__init__.py
```

## Reference implementation (the source of truth)

`minserve/quant.py` in this folder has:

- `quantize_weight(weight [N, K], group_size) -> (qweight, scales, qzeros)` : produces the format above.
- `dequantize_weight(qweight, scales, qzeros, group_size) -> w [K, N]` : the unpacking rule, written plainly.
- `quant_linear_ref(x, qweight, scales, qzeros, group_size, bias)` : `x @ dequantize_weight(...) + bias` in fp32.

The kernel must match `quant_linear_ref` on the same packed inputs. If the two ever disagree about the
format, `quant.py` wins and this file gets fixed.

## Correctness bar

On random inputs (`x ~ N(0, 1)`, weights `~ N(0, 0.02)` quantized with `quantize_weight`), fp16:

```
max |kernel - ref| <= 1e-2 * max |ref|        (ref computed in fp32)
```

Test at least these shapes (they are the real ones for the evaluation models, plus edge cases):

| (K, N)          | why |
|-----------------|-----|
| (128, 128)      | smallest legal case |
| (1536, 1536)    | Qwen2.5-1.5B q/o proj |
| (1536, 256)     | Qwen2.5-1.5B k/v proj (GQA, small N) |
| (1536, 8960)    | Qwen2.5-1.5B gate/up |
| (8960, 1536)    | Qwen2.5-1.5B down |
| (2048, 8192)    | Llama-3.2-1B gate/up |

with `M` in {1, 3, 16, 64, 257, 2048}.

## What the engine measures

For each shape above and `M` in {1, 16, 64, 256, 2048}: kernel time vs `torch.nn.functional.linear`
with the fp16 weight, and vs dequantize-then-matmul. The expected story (to be confirmed by
measurement, not assumed): 4-bit wins at small `M` because decode is memory-bound and the weights are
4x smaller; the advantage shrinks or reverses at large `M` where the matmul is compute-bound.

## Changelog

- v1 (2026-12-13): first version.
