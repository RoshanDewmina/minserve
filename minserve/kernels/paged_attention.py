"""M4: paged attention in Triton. Reads K/V straight out of the block pool, no gather copy.

One program instance handles one (query token, query head) pair:

    pos = position of this query token;  its context is positions 0 .. pos (causal)
    for each chunk of BLOCK_N context positions:
        follow the block table to find each position's slot
        load K for those slots, score = q . k / sqrt(D)
        online softmax: keep a running max m, running sum l, running weighted sum acc,
                        rescale them whenever a larger score appears
    out = acc / l

Online softmax is the FlashAttention idea: the full row of scores is never stored, so memory per
program is O(D), not O(context). Causality needs no mask matrix: a token at position p simply
stops reading at p, because the cache already holds this step's own K/V (written just before).

This simple form launches T x H programs and treats prefill tokens one by one, so it is good for
decode (T = number of sequences) and wasteful for long prefills, where a tiled kernel that shares
K/V loads across many query tokens wins. That tiled version is a later step; this one is the
version to understand first.

Run on a CPU for testing with TRITON_INTERPRET=1 (slow, but exact).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attention_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, out_ptr,
    block_tables_ptr, seq_idx_ptr, q_pos_ptr,
    scale,
    stride_qt, stride_qh,  # q and out: [T, H, D], contiguous in D
    stride_cs, stride_ch,  # caches: [num_slots, Hkv, D]
    stride_bt,  # block_tables: [num_seqs, max_blocks]
    GROUP: tl.constexpr,  # query heads per kv head (GQA)
    BLOCK_SIZE: tl.constexpr,  # tokens per cache block
    BLOCK_N: tl.constexpr,  # context positions processed per loop iteration
    D: tl.constexpr,  # head dim, power of two
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // GROUP
    seq = tl.load(seq_idx_ptr + t)
    pos = tl.load(q_pos_ptr + t)

    d = tl.arange(0, D)
    q = tl.load(q_ptr + t * stride_qt + h * stride_qh + d).to(tl.float32)

    m = tl.full((), float("-inf"), tl.float32)  # running max of scores
    l = tl.full((), 0.0, tl.float32)  # running sum of exp(score - m)
    acc = tl.zeros((D,), tl.float32)  # running sum of exp(score - m) * v

    for start in range(0, pos + 1, BLOCK_N):
        n = start + tl.arange(0, BLOCK_N)  # context positions in this chunk
        valid = n <= pos
        block = tl.load(block_tables_ptr + seq * stride_bt + n // BLOCK_SIZE, mask=valid, other=0)
        slot = block * BLOCK_SIZE + n % BLOCK_SIZE
        kv_off = slot[:, None] * stride_cs + kvh * stride_ch + d[None, :]
        k = tl.load(k_cache_ptr + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_cache_ptr + kv_off, mask=valid[:, None], other=0.0).to(tl.float32)

        s = tl.sum(q[None, :] * k, axis=1) * scale
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=0))
        alpha = tl.exp(m - m_new)  # how much to shrink what was accumulated so far
        p = tl.exp(s - m_new)
        l = l * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m = m_new

    out = acc / l
    tl.store(out_ptr + t * stride_qt + h * stride_qh + d, out.to(out_ptr.dtype.element_ty))


def paged_attention(q, k_cache, v_cache, block_tables, seq_idx, q_pos, block_size, block_n=16):
    """q: [T, H, D]; k_cache/v_cache: [num_slots, Hkv, D] (one layer, flat by slot);
    block_tables: [num_seqs, max_blocks] int32 (padded with 0); seq_idx, q_pos: [T] int32.
    Returns [T, H, D]."""
    T, H, D = q.shape
    Hkv = k_cache.shape[1]
    assert D & (D - 1) == 0, "head_dim must be a power of two"
    q = q.contiguous()
    out = torch.empty_like(q)
    _paged_attention_kernel[(T, H)](
        q, k_cache, v_cache, out, block_tables, seq_idx, q_pos,
        D ** -0.5,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), block_tables.stride(0),
        GROUP=H // Hkv, BLOCK_SIZE=block_size, BLOCK_N=block_n, D=D,
    )
    return out
