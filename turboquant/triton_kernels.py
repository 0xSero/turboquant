"""
TurboQuant fused Triton kernels for decode attention.

The main bottleneck during decode is computing attention scores from the
packed TurboQuant representation. Without fusion, the PyTorch path is:

  1. Unpack MSE indices (bit-shift)
  2. Lookup centroids (gather)
  3. Rotate back (d×d matmul)
  4. Scale by norms
  5. Dot with query (another matmul)
  ──
  6. Sketch query through S (d×d matmul)
  7. Unpack QJL signs (bit-shift)
  8. Dot sketched query with signs
  9. Scale by residual norms

With fusion, we avoid materializing the full d-dim dequantized vectors.
Instead we compute the score directly from packed data using:
  - 2D coalesced packed-byte loads across (BLOCK_N, PACKED_D)
  - Register-resident query vectors & branchless centroid LUTs (zero inner-loop global gathers)
  - FlashDecoding Split-K parallelism across sequence length N for full SM occupancy
  - On-the-fly SRAM unpacking of 2-bit / 4-bit bit-packed values (zero HBM unpack copy)

Kernel 1: turboquant_mse_score
  For each (query, quantized_key) pair, compute <q, dequant(key)>
  by fusing steps 1-5 into a single kernel.

Kernel 2: turboquant_qjl_score
  For each (query, qjl_signs) pair, compute <S^T q, signs> * scale
  by fusing steps 6-9 (query sketch is precomputed once per query).

Kernel 3: turboquant_fused_decode
  Full fused kernel: computes softmax(scores/sqrt(d)) @ V in one pass
  using online softmax + FlashDecoding Split-K over bit-packed TQ KV.
"""

import torch
import triton
import triton.language as tl


# ─── Register-only centroid lookup helper ─────────────────────────────

@triton.jit
def _lookup_centroid(
    idx,
    CENTROIDS_ptr,
    N_CLUSTERS: tl.constexpr,
    c0, c1, c2, c3, c4, c5, c6, c7,
):
    """Map quantized centroid indices to float32 values using register selects
    for standard TurboQuant bit-widths (2, 4, 8 clusters) to avoid global gathers."""
    if N_CLUSTERS == 2:
        return tl.where(idx == 0, c0, c1)
    elif N_CLUSTERS == 4:
        lo = tl.where((idx & 1) == 0, c0, c1)
        hi = tl.where((idx & 1) == 0, c2, c3)
        return tl.where(idx < 2, lo, hi)
    elif N_CLUSTERS == 8:
        b0 = tl.where((idx & 1) == 0, c0, c1)
        b1 = tl.where((idx & 1) == 0, c2, c3)
        b2 = tl.where((idx & 1) == 0, c4, c5)
        b3 = tl.where((idx & 1) == 0, c6, c7)
        q0 = tl.where((idx & 2) == 0, b0, b1)
        q1 = tl.where((idx & 2) == 0, b2, b3)
        return tl.where(idx < 4, q0, q1)
    else:
        return tl.load(CENTROIDS_ptr + idx).to(tl.float32)


# ─── Kernel 1: MSE score computation ──────────────────────────────────
#
# Key insight: instead of rotating keys back (y @ Pi), rotate query forward
# (q_rot = q @ Pi^T), then load bit-packed MSE indices as contiguous 2D tiles
# (BLOCK_N, PACKED_D), look up centroids in registers, and reduce along D.

@triton.jit
def _turboquant_mse_score_kernel(
    # Pointers
    Q_ptr,          # (BH, D) query vectors (already rotated: q @ Pi^T)
    MSE_ptr,        # (BH, N, packed_d) bit-packed indices
    NORMS_ptr,      # (BH, N) original norms
    CENTROIDS_ptr,  # (n_clusters,) centroid values
    OUT_ptr,        # (BH, N) output scores
    # Strides
    stride_q_bh, stride_q_d,
    stride_m_bh, stride_m_n, stride_m_d,
    stride_n_bh, stride_n_n,
    stride_o_bh, stride_o_n,
    # Dimensions
    N,
    D: tl.constexpr,
    PACKED_D: tl.constexpr,
    BLOCK_DP: tl.constexpr,        # next_power_of_2(PACKED_D)
    N_CLUSTERS: tl.constexpr,
    # Quantization params
    BITS: tl.constexpr,            # MSE bits (1, 2, 4, or 8 after packing)
    VALS_PER_BYTE: tl.constexpr,   # indices per packed byte
    # Block sizes
    BLOCK_N: tl.constexpr,
):
    """Compute MSE attention scores for a block of KV tokens using 2D coalesced loads."""
    pid_bh = tl.program_id(0)
    pid_n = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    dp_offs = tl.arange(0, BLOCK_DP)
    dp_mask = dp_offs < PACKED_D

    # Hoist centroids into scalar registers once per CTA (zero global gathers in inner path)
    c0 = tl.load(CENTROIDS_ptr + 0).to(tl.float32)
    c1 = tl.load(CENTROIDS_ptr + 1).to(tl.float32) if N_CLUSTERS >= 2 else 0.0
    c2 = tl.load(CENTROIDS_ptr + 2).to(tl.float32) if N_CLUSTERS >= 4 else 0.0
    c3 = tl.load(CENTROIDS_ptr + 3).to(tl.float32) if N_CLUSTERS >= 4 else 0.0
    c4 = tl.load(CENTROIDS_ptr + 4).to(tl.float32) if N_CLUSTERS >= 8 else 0.0
    c5 = tl.load(CENTROIDS_ptr + 5).to(tl.float32) if N_CLUSTERS >= 8 else 0.0
    c6 = tl.load(CENTROIDS_ptr + 6).to(tl.float32) if N_CLUSTERS >= 8 else 0.0
    c7 = tl.load(CENTROIDS_ptr + 7).to(tl.float32) if N_CLUSTERS >= 8 else 0.0

    # Single 2D coalesced load of packed bytes: (BLOCK_N, BLOCK_DP)
    packed = tl.load(
        MSE_ptr + pid_bh * stride_m_bh + n_offs[:, None] * stride_m_n + dp_offs[None, :] * stride_m_d,
        mask=n_mask[:, None] & dp_mask[None, :],
        other=0,
    ).to(tl.int32)

    BIT_MASK: tl.constexpr = (1 << BITS) - 1
    scores = tl.zeros([BLOCK_N], dtype=tl.float32)

    for sub in tl.static_range(VALS_PER_BYTE):
        coord_offs = dp_offs * VALS_PER_BYTE + sub
        coord_mask = dp_mask & (coord_offs < D)
        q_sub = tl.load(
            Q_ptr + pid_bh * stride_q_bh + coord_offs * stride_q_d,
            mask=coord_mask,
            other=0.0,
        ).to(tl.float32)
        idx = (packed >> (sub * BITS)) & BIT_MASK
        c_val = _lookup_centroid(idx, CENTROIDS_ptr, N_CLUSTERS, c0, c1, c2, c3, c4, c5, c6, c7)
        scores += tl.sum(c_val * q_sub[None, :], axis=1)

    norms = tl.load(
        NORMS_ptr + pid_bh * stride_n_bh + n_offs * stride_n_n,
        mask=n_mask,
        other=0.0,
    ).to(tl.float32)
    scores = scores * norms

    tl.store(OUT_ptr + pid_bh * stride_o_bh + n_offs * stride_o_n, scores, mask=n_mask)


# ─── Kernel 2: QJL score computation ──────────────────────────────────

@triton.jit
def _turboquant_qjl_score_kernel(
    Q_SKETCH_ptr,    # (BH, D) pre-sketched query (q @ S^T)
    SIGNS_ptr,       # (BH, N, packed_d_signs) packed sign bits
    RES_NORMS_ptr,   # (BH, N) residual norms
    OUT_ptr,         # (BH, N) output QJL scores (overwritten or added in-place)
    # Strides
    stride_qs_bh, stride_qs_d,
    stride_s_bh, stride_s_n, stride_s_d,
    stride_rn_bh, stride_rn_n,
    stride_o_bh, stride_o_n,
    # Dims
    N,
    D: tl.constexpr,
    PACKED_D_SIGNS: tl.constexpr,
    BLOCK_DP_SIGNS: tl.constexpr,  # next_power_of_2(PACKED_D_SIGNS)
    QJL_SCALE,
    ADD_TO_OUT: tl.constexpr,
    # Block sizes
    BLOCK_N: tl.constexpr,
):
    """Compute QJL 1-bit residual attention score contribution with 2D coalesced loads."""
    pid_bh = tl.program_id(0)
    pid_n = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    dp_offs = tl.arange(0, BLOCK_DP_SIGNS)
    dp_mask = dp_offs < PACKED_D_SIGNS

    # Single 2D coalesced load of packed sign bytes: (BLOCK_N, BLOCK_DP_SIGNS)
    packed = tl.load(
        SIGNS_ptr + pid_bh * stride_s_bh + n_offs[:, None] * stride_s_n + dp_offs[None, :] * stride_s_d,
        mask=n_mask[:, None] & dp_mask[None, :],
        other=0,
    ).to(tl.int32)

    dot = tl.zeros([BLOCK_N], dtype=tl.float32)

    for bit in tl.static_range(8):
        coord_offs = dp_offs * 8 + bit
        coord_mask = dp_mask & (coord_offs < D)
        q_sub = tl.load(
            Q_SKETCH_ptr + pid_bh * stride_qs_bh + coord_offs * stride_qs_d,
            mask=coord_mask,
            other=0.0,
        ).to(tl.float32)
        sign_bit = ((packed >> bit) & 1).to(tl.float32)
        sign_val = 2.0 * sign_bit - 1.0
        dot += tl.sum(sign_val * q_sub[None, :], axis=1)

    res_norms = tl.load(
        RES_NORMS_ptr + pid_bh * stride_rn_bh + n_offs * stride_rn_n,
        mask=n_mask,
        other=0.0,
    ).to(tl.float32)
    qjl_scores = dot * res_norms * QJL_SCALE

    if ADD_TO_OUT:
        existing = tl.load(
            OUT_ptr + pid_bh * stride_o_bh + n_offs * stride_o_n,
            mask=n_mask,
            other=0.0,
        )
        qjl_scores = existing + qjl_scores

    tl.store(OUT_ptr + pid_bh * stride_o_bh + n_offs * stride_o_n, qjl_scores, mask=n_mask)


# ─── Kernel 3: FlashDecoding Split-K Fused Decode Attention ───────────
#
# Parallelizes across both BH and sequence length N (grid = (BH, NUM_SPLITS)),
# loads packed keys & bit-packed values directly with 2D coalesced accesses,
# and unpacks values on-the-fly in SRAM/registers (zero HBM unpack copy).

@triton.jit
def _turboquant_fused_decode_splitk_kernel(
    # Query (already rotated for MSE, and sketched for QJL)
    Q_ROT_ptr,       # (BH, D) q @ Pi^T
    Q_SKETCH_ptr,    # (BH, D) q @ S^T
    # Quantized keys
    MSE_ptr,         # (BH, N, packed_d_mse) packed MSE indices
    SIGNS_ptr,       # (BH, N, packed_d_signs) packed QJL signs
    NORMS_ptr,       # (BH, N) key norms
    RES_NORMS_ptr,   # (BH, N) residual norms
    CENTROIDS_ptr,   # (n_clusters,) codebook
    # Values (group-quantized, bit-packed or unpacked uint8)
    V_DATA_ptr,      # (BH, N, packed_d_v) uint8
    V_SCALES_ptr,    # (BH, N, N_GROUPS) value scales
    V_ZEROS_ptr,     # (BH, N, N_GROUPS) value zeros
    # Outputs (direct OUT when NUM_SPLITS==1, else partial buffers)
    OUT_ptr,         # (BH, NUM_SPLITS, D) fp32 if NUM_SPLITS > 1 else (BH, D) fp32
    PARTIAL_M_ptr,   # (BH, NUM_SPLITS) fp32 (unused when NUM_SPLITS == 1)
    PARTIAL_L_ptr,   # (BH, NUM_SPLITS) fp32 (unused when NUM_SPLITS == 1)
    # Strides
    stride_q_bh, stride_q_d,
    stride_m_bh, stride_m_n, stride_m_d,
    stride_s_bh, stride_s_n, stride_s_d,
    stride_n_bh, stride_n_n,
    stride_rn_bh, stride_rn_n,
    stride_v_bh, stride_v_n, stride_v_d,
    stride_vs_bh, stride_vs_n, stride_vs_g,
    stride_vz_bh, stride_vz_n, stride_vz_g,
    stride_o_bh, stride_o_sp, stride_o_d,
    stride_pm_bh, stride_pm_sp,
    # Dims
    N,
    D: tl.constexpr,
    PACKED_D_MSE: tl.constexpr,
    BLOCK_DP_MSE: tl.constexpr,
    PACKED_D_SIGNS: tl.constexpr,
    BLOCK_DP_SIGNS: tl.constexpr,
    PACKED_D_V: tl.constexpr,
    BLOCK_DP_V: tl.constexpr,
    N_CLUSTERS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    # Quant params
    BITS: tl.constexpr,
    VALS_PER_BYTE: tl.constexpr,
    V_BITS: tl.constexpr,
    V_VALS_PER_BYTE: tl.constexpr,
    QJL_SCALE,
    SM_SCALE,
    # Split-K / block
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_sp = tl.program_id(1)

    tokens_per_split = tl.cdiv(N, NUM_SPLITS)
    split_start = pid_sp * tokens_per_split
    split_end = tl.minimum(split_start + tokens_per_split, N)

    # Empty split guard (small N)
    if split_start >= N:
        if NUM_SPLITS > 1:
            tl.store(PARTIAL_M_ptr + pid_bh * stride_pm_bh + pid_sp * stride_pm_sp, float("-inf"))
            tl.store(PARTIAL_L_ptr + pid_bh * stride_pm_bh + pid_sp * stride_pm_sp, 0.0)
        return

    BIT_MASK: tl.constexpr = (1 << BITS) - 1
    V_MASK: tl.constexpr = (1 << V_BITS) - 1

    # Hoist centroids into scalar registers once per CTA
    c0 = tl.load(CENTROIDS_ptr + 0).to(tl.float32)
    c1 = tl.load(CENTROIDS_ptr + 1).to(tl.float32) if N_CLUSTERS >= 2 else 0.0
    c2 = tl.load(CENTROIDS_ptr + 2).to(tl.float32) if N_CLUSTERS >= 4 else 0.0
    c3 = tl.load(CENTROIDS_ptr + 3).to(tl.float32) if N_CLUSTERS >= 4 else 0.0
    c4 = tl.load(CENTROIDS_ptr + 4).to(tl.float32) if N_CLUSTERS >= 8 else 0.0
    c5 = tl.load(CENTROIDS_ptr + 5).to(tl.float32) if N_CLUSTERS >= 8 else 0.0
    c6 = tl.load(CENTROIDS_ptr + 6).to(tl.float32) if N_CLUSTERS >= 8 else 0.0
    c7 = tl.load(CENTROIDS_ptr + 7).to(tl.float32) if N_CLUSTERS >= 8 else 0.0

    dp_mse = tl.arange(0, BLOCK_DP_MSE)
    dp_mse_mask = dp_mse < PACKED_D_MSE

    dp_sig = tl.arange(0, BLOCK_DP_SIGNS)
    dp_sig_mask = dp_sig < PACKED_D_SIGNS

    dp_v = tl.arange(0, BLOCK_DP_V)
    dp_v_mask = dp_v < PACKED_D_V

    # Online softmax state
    m_i = float("-inf")
    l_i = 0.0

    # Lean sub-lane accumulators avoid materializing (BLOCK_N, D) FP32 value tiles
    acc0 = tl.zeros([BLOCK_DP_V], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_DP_V], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_DP_V], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_DP_V], dtype=tl.float32)

    v_group_offs = (dp_v * V_VALS_PER_BYTE) // GROUP_SIZE

    n_local = tl.arange(0, BLOCK_N)
    for n_base in range(split_start, split_end, BLOCK_N):
        n_offs = n_base + n_local
        n_mask = n_offs < split_end

        # ── Part 1: Coalesced 2D MSE score ──
        mse_packed = tl.load(
            MSE_ptr + pid_bh * stride_m_bh + n_offs[:, None] * stride_m_n + dp_mse[None, :] * stride_m_d,
            mask=n_mask[:, None] & dp_mse_mask[None, :],
            other=0,
        ).to(tl.int32)

        mse_scores = tl.zeros([BLOCK_N], dtype=tl.float32)
        for sub in tl.static_range(VALS_PER_BYTE):
            coord_offs = dp_mse * VALS_PER_BYTE + sub
            coord_mask = dp_mse_mask & (coord_offs < D)
            q_sub = tl.load(
                Q_ROT_ptr + pid_bh * stride_q_bh + coord_offs * stride_q_d,
                mask=coord_mask,
                other=0.0,
            ).to(tl.float32)
            idx = (mse_packed >> (sub * BITS)) & BIT_MASK
            c_val = _lookup_centroid(idx, CENTROIDS_ptr, N_CLUSTERS, c0, c1, c2, c3, c4, c5, c6, c7)
            mse_scores += tl.sum(c_val * q_sub[None, :], axis=1)

        key_norms = tl.load(
            NORMS_ptr + pid_bh * stride_n_bh + n_offs * stride_n_n,
            mask=n_mask,
            other=0.0,
        ).to(tl.float32)
        mse_scores = mse_scores * key_norms

        # ── Part 2: Coalesced 2D QJL score ──
        sig_packed = tl.load(
            SIGNS_ptr + pid_bh * stride_s_bh + n_offs[:, None] * stride_s_n + dp_sig[None, :] * stride_s_d,
            mask=n_mask[:, None] & dp_sig_mask[None, :],
            other=0,
        ).to(tl.int32)

        qjl_dot = tl.zeros([BLOCK_N], dtype=tl.float32)
        for bit in tl.static_range(8):
            coord_offs = dp_sig * 8 + bit
            coord_mask = dp_sig_mask & (coord_offs < D)
            qs_sub = tl.load(
                Q_SKETCH_ptr + pid_bh * stride_q_bh + coord_offs * stride_q_d,
                mask=coord_mask,
                other=0.0,
            ).to(tl.float32)
            sign_val = 2.0 * (((sig_packed >> bit) & 1).to(tl.float32)) - 1.0
            qjl_dot += tl.sum(sign_val * qs_sub[None, :], axis=1)

        res_norms = tl.load(
            RES_NORMS_ptr + pid_bh * stride_rn_bh + n_offs * stride_rn_n,
            mask=n_mask,
            other=0.0,
        ).to(tl.float32)
        qjl_scores = qjl_dot * res_norms * QJL_SCALE

        # Combined scaled logits
        scores = (mse_scores + qjl_scores) * SM_SCALE
        scores = tl.where(n_mask, scores, float("-inf"))

        # ── Online softmax update ──
        m_block = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_block)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(n_mask, tl.exp(scores - m_new), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc0 = acc0 * alpha
        if V_VALS_PER_BYTE >= 2:
            acc1 = acc1 * alpha
        if V_VALS_PER_BYTE == 4:
            acc2 = acc2 * alpha
            acc3 = acc3 * alpha

        # ── On-the-fly SRAM value dequantization & weighted accumulation ──
        v_pack = tl.load(
            V_DATA_ptr + pid_bh * stride_v_bh + n_offs[:, None] * stride_v_n + dp_v[None, :] * stride_v_d,
            mask=n_mask[:, None] & dp_v_mask[None, :],
            other=0,
        ).to(tl.int32)
        v_scale = tl.load(
            V_SCALES_ptr + pid_bh * stride_vs_bh + n_offs[:, None] * stride_vs_n + v_group_offs[None, :] * stride_vs_g,
            mask=n_mask[:, None] & dp_v_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        v_zero = tl.load(
            V_ZEROS_ptr + pid_bh * stride_vz_bh + n_offs[:, None] * stride_vz_n + v_group_offs[None, :] * stride_vz_g,
            mask=n_mask[:, None] & dp_v_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        # Factor scale/zero across sub-lanes sharing each packed byte:
        # sum_n p[n] * (q_sub * s + z) = sum_n (p[n] * s) * q_sub + sum_n (p[n] * z)
        p_s = p[:, None] * v_scale
        p_z_sum = tl.sum(p[:, None] * v_zero, axis=0)

        if V_VALS_PER_BYTE == 4:
            acc0 += tl.sum(p_s * ((v_pack & V_MASK).to(tl.float32)), axis=0) + p_z_sum
            acc1 += tl.sum(p_s * (((v_pack >> 2) & V_MASK).to(tl.float32)), axis=0) + p_z_sum
            acc2 += tl.sum(p_s * (((v_pack >> 4) & V_MASK).to(tl.float32)), axis=0) + p_z_sum
            acc3 += tl.sum(p_s * (((v_pack >> 6) & V_MASK).to(tl.float32)), axis=0) + p_z_sum
        elif V_VALS_PER_BYTE == 2:
            acc0 += tl.sum(p_s * ((v_pack & V_MASK).to(tl.float32)), axis=0) + p_z_sum
            acc1 += tl.sum(p_s * (((v_pack >> 4) & V_MASK).to(tl.float32)), axis=0) + p_z_sum
        else:
            acc0 += tl.sum(p_s * v_pack.to(tl.float32), axis=0) + p_z_sum

        m_i = m_new

    out_base = OUT_ptr + pid_bh * stride_o_bh + pid_sp * stride_o_sp
    if NUM_SPLITS == 1:
        inv_l = 1.0 / l_i
        acc0 = acc0 * inv_l
        if V_VALS_PER_BYTE >= 2:
            acc1 = acc1 * inv_l
        if V_VALS_PER_BYTE == 4:
            acc2 = acc2 * inv_l
            acc3 = acc3 * inv_l
    else:
        tl.store(PARTIAL_M_ptr + pid_bh * stride_pm_bh + pid_sp * stride_pm_sp, m_i)
        tl.store(PARTIAL_L_ptr + pid_bh * stride_pm_bh + pid_sp * stride_pm_sp, l_i)

    if V_VALS_PER_BYTE == 4:
        d0 = dp_v * 4 + 0
        d1 = dp_v * 4 + 1
        d2 = dp_v * 4 + 2
        d3 = dp_v * 4 + 3
        tl.store(out_base + d0 * stride_o_d, acc0, mask=dp_v_mask & (d0 < D))
        tl.store(out_base + d1 * stride_o_d, acc1, mask=dp_v_mask & (d1 < D))
        tl.store(out_base + d2 * stride_o_d, acc2, mask=dp_v_mask & (d2 < D))
        tl.store(out_base + d3 * stride_o_d, acc3, mask=dp_v_mask & (d3 < D))
    elif V_VALS_PER_BYTE == 2:
        d0 = dp_v * 2 + 0
        d1 = dp_v * 2 + 1
        tl.store(out_base + d0 * stride_o_d, acc0, mask=dp_v_mask & (d0 < D))
        tl.store(out_base + d1 * stride_o_d, acc1, mask=dp_v_mask & (d1 < D))
    else:
        tl.store(out_base + dp_v * stride_o_d, acc0, mask=dp_v_mask & (dp_v < D))


@triton.jit
def _turboquant_decode_reduce_kernel(
    PARTIAL_OUT_ptr,  # (BH, NUM_SPLITS, D) fp32 (unnormalized sum_n exp(s - m_sp) * v_n)
    PARTIAL_M_ptr,    # (BH, NUM_SPLITS) fp32
    PARTIAL_L_ptr,    # (BH, NUM_SPLITS) fp32
    OUT_ptr,          # (BH, D) fp32
    stride_po_bh, stride_po_sp, stride_po_d,
    stride_pm_bh, stride_pm_sp,
    stride_o_bh, stride_o_d,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """FlashDecoding Stage-2 log-sum-exp reduction across Split-K partitions."""
    pid_bh = tl.program_id(0)
    sp_offs = tl.arange(0, NUM_SPLITS)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    m_sp = tl.load(PARTIAL_M_ptr + pid_bh * stride_pm_bh + sp_offs * stride_pm_sp)
    l_sp = tl.load(PARTIAL_L_ptr + pid_bh * stride_pm_bh + sp_offs * stride_pm_sp)

    m_max = tl.max(m_sp, axis=0)
    scale_sp = tl.where(l_sp > 0.0, tl.exp(m_sp - m_max), 0.0)
    l_total = tl.sum(l_sp * scale_sp, axis=0)

    po = tl.load(
        PARTIAL_OUT_ptr
        + pid_bh * stride_po_bh
        + sp_offs[:, None] * stride_po_sp
        + d_offs[None, :] * stride_po_d,
        mask=d_mask[None, :],
        other=0.0,
    )
    out = tl.sum(po * scale_sp[:, None], axis=0) / l_total
    tl.store(OUT_ptr + pid_bh * stride_o_bh + d_offs * stride_o_d, out, mask=d_mask)


# ─── Python wrappers ──────────────────────────────────────────────────

def _get_packing_params(bits: int):
    """Get packing parameters matching _pack_indices logic."""
    if bits == 1:
        return 1, 8
    elif bits == 2:
        return 2, 4
    elif bits <= 4:
        return 4, 2  # 3-bit rounds up to 4-bit packing
    else:
        return 8, 1


def _choose_num_splits(bh: int, n: int, block_n: int) -> int:
    """Select power-of-2 Split-K partition count to saturate GPU SMs without over-splitting."""
    if n <= max(128, 2 * block_n):
        return 1
    target_blocks = 1024
    desired = max(1, (target_blocks + bh - 1) // bh)
    max_useful = max(1, n // (4 * block_n))
    raw = min(64, desired, max_useful)
    # Round down to largest power of 2 <= raw
    p = 1
    while (p << 1) <= raw:
        p <<= 1
    return p


def turboquant_mse_score(
    query_rot: torch.Tensor,     # (BH, D) or (BH, 1, D) — q @ Pi^T
    mse_packed: torch.Tensor,    # (BH, N, packed_d) uint8
    norms: torch.Tensor,         # (BH, N) float
    centroids: torch.Tensor,     # (n_clusters,) float32
    mse_bits: int,
) -> torch.Tensor:
    """
    Compute MSE attention scores using Triton kernel.

    Returns: (BH, N) attention logits (before scaling by 1/sqrt(d)).
    """
    if query_rot.dim() == 3:
        query_rot = query_rot.squeeze(1)

    BH, D = query_rot.shape
    N = mse_packed.shape[1]
    packed_d = mse_packed.shape[2]
    eff_bits, vals_per_byte = _get_packing_params(mse_bits)

    out = torch.empty(BH, N, device=query_rot.device, dtype=torch.float32)
    if N == 0:
        return out

    BLOCK_N = min(64, max(16, triton.next_power_of_2(N)))
    BLOCK_DP = triton.next_power_of_2(packed_d)
    grid = (BH, triton.cdiv(N, BLOCK_N))

    _turboquant_mse_score_kernel[grid](
        query_rot, mse_packed, norms, centroids, out,
        query_rot.stride(0), query_rot.stride(1),
        mse_packed.stride(0), mse_packed.stride(1), mse_packed.stride(2),
        norms.stride(0), norms.stride(1),
        out.stride(0), out.stride(1),
        N=N, D=D, PACKED_D=packed_d, BLOCK_DP=BLOCK_DP,
        N_CLUSTERS=centroids.shape[0],
        BITS=eff_bits, VALS_PER_BYTE=vals_per_byte,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )

    return out


def turboquant_qjl_score(
    q_sketched: torch.Tensor,       # (BH, D) — q @ S^T
    qjl_signs: torch.Tensor,        # (BH, N, D//8) uint8 packed signs
    residual_norms: torch.Tensor,   # (BH, N)
    qjl_scale: float,               # sqrt(pi/2) / D
    out: torch.Tensor = None,       # (BH, N) — will be ADDED to if provided
) -> torch.Tensor:
    """
    Compute QJL attention score contribution.

    If `out` is provided, the QJL scores are added to it in-place.
    Returns: (BH, N) combined scores.
    """
    if q_sketched.dim() == 3:
        q_sketched = q_sketched.squeeze(1)

    BH, D = q_sketched.shape
    N = qjl_signs.shape[1]
    packed_d_signs = qjl_signs.shape[2]

    add_to_out = out is not None
    if out is None:
        out = torch.empty(BH, N, device=q_sketched.device, dtype=torch.float32)
    if N == 0:
        return out

    BLOCK_N = min(64, max(16, triton.next_power_of_2(N)))
    BLOCK_DP_SIGNS = triton.next_power_of_2(packed_d_signs)
    grid = (BH, triton.cdiv(N, BLOCK_N))

    _turboquant_qjl_score_kernel[grid](
        q_sketched, qjl_signs, residual_norms, out,
        q_sketched.stride(0), q_sketched.stride(1),
        qjl_signs.stride(0), qjl_signs.stride(1), qjl_signs.stride(2),
        residual_norms.stride(0), residual_norms.stride(1),
        out.stride(0), out.stride(1),
        N=N, D=D, PACKED_D_SIGNS=packed_d_signs, BLOCK_DP_SIGNS=BLOCK_DP_SIGNS,
        QJL_SCALE=qjl_scale,
        ADD_TO_OUT=add_to_out,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )

    return out


def turboquant_attention_score(
    query: torch.Tensor,               # (B, H, 1, D) or (BH, 1, D)
    quantized_key,                      # ProdQuantized namedtuple
    Pi: torch.Tensor,                   # (D, D) rotation matrix
    S: torch.Tensor,                    # (D, D) QJL matrix
    centroids: torch.Tensor,           # (n_clusters,) codebook
    mse_bits: int,
    qjl_scale: float,
) -> torch.Tensor:
    """
    High-level: compute TurboQuant attention scores using Triton kernels.

    Precomputes q_rot = q @ Pi^T and q_sketch = q @ S^T,
    then calls the two Triton kernels.

    Returns: (BH, N) raw logits (caller applies /sqrt(d) and softmax).
    """
    if query.dim() == 4:
        B, H, Q, D = query.shape
        query_flat = query.reshape(B * H, Q, D)
    else:
        query_flat = query

    q_f32 = query_flat.squeeze(1).float()
    q_rot = torch.matmul(q_f32, Pi.T)      # (BH, D)
    q_sketch = torch.matmul(q_f32, S.T)    # (BH, D)

    mse_packed = quantized_key.mse_indices
    qjl_signs = quantized_key.qjl_signs
    norms = quantized_key.norms
    res_norms = quantized_key.residual_norms

    if mse_packed.dim() == 4:
        BH = mse_packed.shape[0] * mse_packed.shape[1]
        mse_packed = mse_packed.reshape(BH, *mse_packed.shape[2:])
        qjl_signs = qjl_signs.reshape(BH, *qjl_signs.shape[2:])
        norms = norms.reshape(BH, -1)
        res_norms = res_norms.reshape(BH, -1)

    scores = turboquant_mse_score(q_rot, mse_packed, norms, centroids, mse_bits)
    scores = turboquant_qjl_score(q_sketch, qjl_signs, res_norms, qjl_scale, out=scores)

    return scores


def turboquant_fused_decode(
    query: torch.Tensor,               # (BH, 1, D) or (BH, D)
    quantized_key,                      # ProdQuantized
    value_quantized,                    # ValueQuantized
    Pi: torch.Tensor,                   # (D, D)
    S: torch.Tensor,                    # (D, D)
    centroids: torch.Tensor,           # (n_clusters,)
    mse_bits: int,
    qjl_scale: float,
    sm_scale: float,
    group_size: int = 32,
) -> torch.Tensor:
    """
    Fully fused decode attention: scores + softmax + value aggregation.
    Single pass over bit-packed compressed KV using FlashDecoding Split-K
    and on-the-fly SRAM value unpacking (zero HBM value dequant/unpack copy).

    Returns: (BH, D) attention output.
    """
    orig_dtype = query.dtype
    if query.dim() == 3:
        query = query.squeeze(1)
    BH, D = query.shape

    q_f32 = query.float()
    q_rot = torch.matmul(q_f32, Pi.T)
    q_sketch = torch.matmul(q_f32, S.T)

    mse_packed = quantized_key.mse_indices
    qjl_signs = quantized_key.qjl_signs
    norms = quantized_key.norms
    res_norms = quantized_key.residual_norms

    if mse_packed.dim() > 3:
        BH_actual = mse_packed.shape[0] * mse_packed.shape[1]
        mse_packed = mse_packed.reshape(BH_actual, *mse_packed.shape[2:])
        qjl_signs = qjl_signs.reshape(BH_actual, *qjl_signs.shape[2:])
        norms = norms.reshape(BH_actual, -1)
        res_norms = res_norms.reshape(BH_actual, -1)

    N = mse_packed.shape[1]
    packed_d_mse = mse_packed.shape[2]
    packed_d_signs = qjl_signs.shape[2]

    v_data = value_quantized.data
    v_scales = value_quantized.scales
    v_zeros = value_quantized.zeros
    v_bits_raw = value_quantized.bits if len(value_quantized) > 3 else 2

    if v_data.dim() > 3:
        v_data = v_data.reshape(BH, N, -1)
        v_scales = v_scales.reshape(BH, N, -1)
        v_zeros = v_zeros.reshape(BH, N, -1)

    packed_d_v = v_data.shape[2]
    # Detect whether values are bit-packed or pre-unpacked uint8 (1 value/byte)
    if packed_d_v == D:
        v_bits = 8
        v_vals_per_byte = 1
    elif v_bits_raw == 2 and packed_d_v * 4 == D:
        v_bits = 2
        v_vals_per_byte = 4
    elif v_bits_raw == 4 and packed_d_v * 2 == D:
        v_bits = 4
        v_vals_per_byte = 2
    else:
        # Fallback for any unusual packing: unpack once to uint8
        from turboquant.kv_cache import unpack_values
        v_data = unpack_values(value_quantized).reshape(BH, N, -1)
        packed_d_v = v_data.shape[2]
        v_bits = 8
        v_vals_per_byte = 1

    eff_bits, vals_per_byte = _get_packing_params(mse_bits)

    BLOCK_N = 16
    NUM_SPLITS = _choose_num_splits(BH, N, BLOCK_N)
    BLOCK_DP_MSE = triton.next_power_of_2(packed_d_mse)
    BLOCK_DP_SIGNS = triton.next_power_of_2(packed_d_signs)
    BLOCK_DP_V = triton.next_power_of_2(packed_d_v)

    if NUM_SPLITS == 1:
        out = torch.empty(BH, D, device=query.device, dtype=torch.float32)
        partial_m = out  # unused sentinel when NUM_SPLITS == 1
        partial_l = out
        o_stride_bh, o_stride_sp, o_stride_d = out.stride(0), 0, out.stride(1)
        pm_stride_bh, pm_stride_sp = 0, 0
        target_out = out
    else:
        partial_out = torch.empty(BH, NUM_SPLITS, D, device=query.device, dtype=torch.float32)
        partial_m = torch.empty(BH, NUM_SPLITS, device=query.device, dtype=torch.float32)
        partial_l = torch.empty(BH, NUM_SPLITS, device=query.device, dtype=torch.float32)
        o_stride_bh, o_stride_sp, o_stride_d = partial_out.stride(0), partial_out.stride(1), partial_out.stride(2)
        pm_stride_bh, pm_stride_sp = partial_m.stride(0), partial_m.stride(1)
        target_out = partial_out

    grid = (BH, NUM_SPLITS)
    _turboquant_fused_decode_splitk_kernel[grid](
        q_rot, q_sketch,
        mse_packed, qjl_signs, norms, res_norms, centroids,
        v_data, v_scales, v_zeros,
        target_out, partial_m, partial_l,
        q_rot.stride(0), q_rot.stride(1),
        mse_packed.stride(0), mse_packed.stride(1), mse_packed.stride(2),
        qjl_signs.stride(0), qjl_signs.stride(1), qjl_signs.stride(2),
        norms.stride(0), norms.stride(1),
        res_norms.stride(0), res_norms.stride(1),
        v_data.stride(0), v_data.stride(1), v_data.stride(2),
        v_scales.stride(0), v_scales.stride(1), v_scales.stride(2),
        v_zeros.stride(0), v_zeros.stride(1), v_zeros.stride(2),
        o_stride_bh, o_stride_sp, o_stride_d,
        pm_stride_bh, pm_stride_sp,
        N=N, D=D,
        PACKED_D_MSE=packed_d_mse, BLOCK_DP_MSE=BLOCK_DP_MSE,
        PACKED_D_SIGNS=packed_d_signs, BLOCK_DP_SIGNS=BLOCK_DP_SIGNS,
        PACKED_D_V=packed_d_v, BLOCK_DP_V=BLOCK_DP_V,
        N_CLUSTERS=centroids.shape[0],
        GROUP_SIZE=group_size,
        BITS=eff_bits, VALS_PER_BYTE=vals_per_byte,
        V_BITS=v_bits, V_VALS_PER_BYTE=v_vals_per_byte,
        QJL_SCALE=qjl_scale, SM_SCALE=sm_scale,
        NUM_SPLITS=NUM_SPLITS,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )

    if NUM_SPLITS > 1:
        out = torch.empty(BH, D, device=query.device, dtype=torch.float32)
        _turboquant_decode_reduce_kernel[(BH,)](
            partial_out, partial_m, partial_l, out,
            partial_out.stride(0), partial_out.stride(1), partial_out.stride(2),
            partial_m.stride(0), partial_m.stride(1),
            out.stride(0), out.stride(1),
            D=D, BLOCK_D=triton.next_power_of_2(D),
            NUM_SPLITS=NUM_SPLITS,
            num_warps=4,
        )

    return out.to(orig_dtype)
