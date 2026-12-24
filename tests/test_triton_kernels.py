"""Comprehensive correctness, edge-case, and CUDA-graph tests for TurboQuant Triton decode kernels."""

import math
import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")


def _reference_attention(q, quantizer, key_q, val_q, sm_scale, group_size):
    from turboquant.kv_cache import dequantize_values

    pt_scores = quantizer.attention_score(q, key_q).squeeze(1)
    v_deq = dequantize_values(val_q, group_size)
    probs = F.softmax(pt_scores * sm_scale, dim=-1)
    return pt_scores, torch.bmm(probs.unsqueeze(1), v_deq).squeeze(1)


@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("key_bits", [2, 3, 4])
@pytest.mark.parametrize("n", [1, 17, 64, 257, 4096])
def test_mse_and_qjl_score_exact_parity(d, key_bits, n):
    from turboquant.quantizer import TurboQuantProd
    from turboquant.triton_kernels import turboquant_attention_score

    torch.manual_seed(42)
    bh = 4
    device = torch.device("cuda")
    q = torch.randn(bh, 1, d, device=device, dtype=torch.float32)
    k = torch.randn(bh, n, d, device=device, dtype=torch.float32)

    quantizer = TurboQuantProd(dim=d, bits=key_bits, device=device, dtype=torch.float32, seed=42)
    key_q = quantizer.quantize(k)

    pt_scores = quantizer.attention_score(q, key_q).squeeze(1)
    tr_scores = turboquant_attention_score(
        q,
        key_q,
        quantizer.mse_quantizer.Pi,
        quantizer.S,
        quantizer.mse_quantizer.centroids,
        key_q.mse_bits,
        quantizer.qjl_scale,
    )

    max_err = (pt_scores - tr_scores).abs().max().item()
    assert max_err < 1e-4, f"d={d}, key_bits={key_bits}, n={n}: max_err={max_err}"


@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("key_bits", [2, 3, 4])
@pytest.mark.parametrize("val_bits", [2, 4, 8])
@pytest.mark.parametrize("n", [1, 31, 128, 1025, 8192])
def test_fused_decode_splitk_and_on_the_fly_value_unpack(d, key_bits, val_bits, n):
    from turboquant.kv_cache import quantize_values
    from turboquant.quantizer import TurboQuantProd
    from turboquant.triton_kernels import turboquant_fused_decode

    torch.manual_seed(123)
    bh = 4
    group_size = 32
    device = torch.device("cuda")
    q = torch.randn(bh, 1, d, device=device, dtype=torch.float32)
    k = torch.randn(bh, n, d, device=device, dtype=torch.float32)
    v = torch.randn(bh, n, d, device=device, dtype=torch.float32)
    sm_scale = 1.0 / math.sqrt(d)

    quantizer = TurboQuantProd(dim=d, bits=key_bits, device=device, dtype=torch.float32, seed=42)
    key_q = quantizer.quantize(k)
    val_q = quantize_values(v, bits=val_bits, group_size=group_size)

    _, pt_out = _reference_attention(q, quantizer, key_q, val_q, sm_scale, group_size)
    tr_out = turboquant_fused_decode(
        q,
        key_q,
        val_q,
        quantizer.mse_quantizer.Pi,
        quantizer.S,
        quantizer.mse_quantizer.centroids,
        key_q.mse_bits,
        quantizer.qjl_scale,
        sm_scale,
        group_size=group_size,
    )

    max_err = (pt_out - tr_out).abs().max().item()
    cos_sim = F.cosine_similarity(pt_out.flatten(), tr_out.flatten(), dim=0).item()
    assert cos_sim > 0.99999, f"d={d}, kb={key_bits}, vb={val_bits}, n={n}: cos={cos_sim}"
    assert max_err < 5e-4, f"d={d}, kb={key_bits}, vb={val_bits}, n={n}: max_err={max_err}"


def test_fused_decode_accepts_preunpacked_values_and_4d_inputs():
    from turboquant.kv_cache import ValueQuantized, quantize_values, unpack_values
    from turboquant.quantizer import TurboQuantProd
    from turboquant.triton_kernels import turboquant_fused_decode

    torch.manual_seed(7)
    B, H, N, D = 2, 4, 1024, 128
    device = torch.device("cuda")
    q = torch.randn(B * H, 1, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(B, H, N, D, device=device, dtype=torch.float32)
    v = torch.randn(B, H, N, D, device=device, dtype=torch.float32)
    sm_scale = 1.0 / math.sqrt(D)

    quantizer = TurboQuantProd(dim=D, bits=3, device=device, dtype=torch.float32, seed=42)
    key_q = quantizer.quantize(k)
    val_q = quantize_values(v, bits=2, group_size=32)
    val_q_unpacked = ValueQuantized(
        data=unpack_values(val_q),
        scales=val_q.scales,
        zeros=val_q.zeros,
        bits=val_q.bits,
    )

    out_packed = turboquant_fused_decode(
        q, key_q, val_q, quantizer.mse_quantizer.Pi, quantizer.S,
        quantizer.mse_quantizer.centroids, key_q.mse_bits, quantizer.qjl_scale, sm_scale, 32,
    )
    out_unpacked = turboquant_fused_decode(
        q, key_q, val_q_unpacked, quantizer.mse_quantizer.Pi, quantizer.S,
        quantizer.mse_quantizer.centroids, key_q.mse_bits, quantizer.qjl_scale, sm_scale, 32,
    )
    assert out_packed.dtype == torch.bfloat16
    assert torch.allclose(out_packed.float(), out_unpacked.float(), atol=1e-2, rtol=1e-2)


def test_fused_decode_cuda_graph_safe():
    from turboquant.kv_cache import quantize_values
    from turboquant.quantizer import TurboQuantProd
    from turboquant.triton_kernels import turboquant_fused_decode

    torch.manual_seed(99)
    BH, N, D = 8, 4096, 128
    device = torch.device("cuda")
    q = torch.randn(BH, 1, D, device=device, dtype=torch.bfloat16)
    k = torch.randn(BH, N, D, device=device, dtype=torch.bfloat16)
    v = torch.randn(BH, N, D, device=device, dtype=torch.bfloat16)
    sm_scale = 1.0 / math.sqrt(D)

    quantizer = TurboQuantProd(dim=D, bits=3, device=device, dtype=torch.float32, seed=42)
    key_q = quantizer.quantize(k)
    val_q = quantize_values(v.float(), bits=2, group_size=32)

    eager_out = turboquant_fused_decode(
        q, key_q, val_q, quantizer.mse_quantizer.Pi, quantizer.S,
        quantizer.mse_quantizer.centroids, key_q.mse_bits, quantizer.qjl_scale, sm_scale, 32,
    )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            turboquant_fused_decode(
                q, key_q, val_q, quantizer.mse_quantizer.Pi, quantizer.S,
                quantizer.mse_quantizer.centroids, key_q.mse_bits, quantizer.qjl_scale, sm_scale, 32,
            )
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_out = turboquant_fused_decode(
            q, key_q, val_q, quantizer.mse_quantizer.Pi, quantizer.S,
            quantizer.mse_quantizer.centroids, key_q.mse_bits, quantizer.qjl_scale, sm_scale, 32,
        )
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(eager_out, graph_out), "CUDA graph output must be bit-identical to eager"
