"""Metal epilogues shared by the GQA16 attention writeback kernels."""

_GATE = r"""
inline bfloat16_t head_gate(bfloat16_t logit) {
    float x = float(logit);
    float e = precise::exp(-abs(x));
    return bfloat16_t((x >= 0.f ? 1.f : e) / (1.f + e));
}
"""


# The KV8 paths round attention and the inverse Hadamard to T before gating.
def kv_store_header(gated):
    if gated:
        return (
            _GATE
            + r"""
#define SPARK_HEAD_GATE
#define STORE_ONE(v) T(float(T(v)) * gate)
#define STORE_FOUR(v) metal::vec<T, 4>(float4(metal::vec<T, 4>(v)) * gate)
"""
        )
    return r"""
#define STORE_ONE(v) T(v)
#define STORE_FOUR(v) metal::vec<T, 4>(v)
"""
