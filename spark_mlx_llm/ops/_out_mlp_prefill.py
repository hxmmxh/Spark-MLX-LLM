"""TensorOps W4/G32 projection tiles for the four tuned Spark3 prefill sizes."""

from functools import cache

import mlx.core as mx

ROWS = (511, 512, 2047, 2048)

# Each 32x32 tile holds 512 bytes of codes, followed by the 32 BF16
# (scale, bias) pairs. The gate/up tile holds 16 channels of each projection.
_PACK = r"""
const uint tid = thread_position_in_grid.x;
const uint lane = tid % 32;
const uint group = (tid / 32) % (K / 32);
const uint block = tid / K;
const uint y = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const uint x = (((lane >> 2) & 2) | (lane & 1)) * 4;
auto tile = packed + (tid / 32) * 160;
auto words = reinterpret_cast<const device ushort*>(codes);
auto dst = reinterpret_cast<device ushort*>(tile) + lane * 8;
for (uint n = 0; n < 2; ++n) {
    uint first = PAIRED ? block * 16 + n * (N / 2) : block * 32 + n * 16;
    for (uint ry = 0; ry < 2; ++ry) {
        uint row = first + y + ry * 8;
        for (uint kk = 0; kk < 2; ++kk) {
            dst[n * 4 + ry * 2 + kk] = words[row * (K / 4) + group * 8 + kk * 4 + x / 4];
        }
    }
}
uint row = PAIRED ? block * 16 + lane % 16 + (lane / 16) * (N / 2) : block * 32 + lane;
uint index = row * (K / 32) + group;
tile[128 + lane] = uint(as_type<ushort>(scales[index])) | (uint(as_type<ushort>(biases[index])) << 16);
"""

# Each lane decodes two four-weight words for each of its four weight rows.
_TILE_READ = r"""
auto tile = packed + base * 160;
auto words = reinterpret_cast<const device metal::vec<ushort, 8>*>(tile)[lane];
"""
_TILE_ROW = r"""
auto coeff = as_type<bfloat2>(tile[128 + nf * 16 + fm + 8 * ry]);
"""
_DIRECT_ROW = r"""
uint first = PAIRED ? block0 * 16 + nf * (N / 2) : block0 * 32 + nf * 16;
uint row = first + fm + 8 * ry;
uint group = row * (K / 32) + g;
auto coeff = bfloat2(scales[group], biases[group]);
auto words = reinterpret_cast<const device ushort*>(codes) + row * (K / 4) + g * 8 + fn / 4;
"""
_DEQUANT = r"""
for (uint nf = 0; nf < 2; ++nf) {
    for (uint ry = 0; ry < 2; ++ry) {
        // LOAD_ROW
        for (uint kk = 0; kk < 2; ++kk) {
#ifdef SPARK_PREFILL_GELU_TABLE
            ushort word = WORD;
#else
            uint word = WORD;
#endif
            for (uint j = 0; j < 4; ++j) {
                right[(kk * 2 + nf) * 8 + ry * 4 + j] =
                    bfloat(float((word >> (4 * j)) & 15) * float(coeff[0]) + float(coeff[1]));
            }
        }
    }
}
"""

_PROJECT = r"""
constexpr uint BK = 32, TM = 2, F = 2;
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, BK, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
using Left = metal::remove_addrspace_t<decltype(left)>;
using Right = metal::remove_addrspace_t<decltype(right)>;
auto dst = op.template get_destination_cooperative_tensor<Left, Right, float>();
// Keep both 16-row accumulators live across K, reusing the decoded RHS.
float acc[TM][16] = {};

const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint gx = threadgroup_position_in_grid.x;
const uint row0 = (threadgroup_position_in_grid.y * STRIPE + (gx % STRIPE)) * 16 * TM * GM +
                  (sg / GN) * 16 * TM;
const uint block0 = gx / STRIPE * GN + sg % GN;
if (row0 >= M) return;
const uint fm = ((lane >> 2) & 4) | ((lane >> 1) & 3),
           fn = (((lane >> 2) & 2) | (lane & 1)) * 4;
for (uint g = 0; g < K / BK; ++g) {
    bfloat a[TM][BK / 2];
    for (uint t = 0; t < TM; ++t) {
        for (uint f = 0; f < F; ++f) {
            for (uint ry = 0; ry < 2; ++ry) {
                uint m = row0 + t * 16 + fm + 8 * ry;
                // The final partial tile reads a valid row. Only logical rows are written.
#ifdef SPARK_PREFILL_LONG_DOWN
                uint off = (M % 32 ? min(m, uint(M - 1)) : m) * K + g * BK + f * 16 + fn;
#else
                uint off = min(m, uint(M - 1)) * K + g * BK + f * 16 + fn;
#endif
                auto v = *reinterpret_cast<const device bfloat4 *>(x + off);
                for (uint i = 0; i < 4; ++i) a[t][f * 8 + ry * 4 + i] = v[i];
            }
        }
    }
    uint base = block0 * (K / BK) + g;
    // LOAD_WEIGHTS
    for (uint t = 0; t < TM; ++t) {
        for (uint i = 0; i < BK / 2; ++i) left[i] = a[t][i];
        for (uint i = 0; i < 16; ++i) dst[i] = acc[t][i];
        op.run(left, right, dst);
        for (uint i = 0; i < 16; ++i) acc[t][i] = dst[i];
    }
}
for (uint t = 0; t < TM; ++t) {
    constexpr uint cols = PAIRED ? 16 : 32;
    for (uint ry = 0; ry < 2; ++ry) {
        uint row = row0 + t * 16 + fm + ry * 8;
        if (row >= M) continue;
        for (uint nf = 0; nf < (PAIRED ? 1 : 2); ++nf)
            for (uint i = 0; i < 4; ++i) {
                uint index = row * (PAIRED ? N / 2 : N) + block0 * cols + nf * 16 + fn + i;
                auto v = bfloat16_t(acc[t][nf * 8 + ry * 4 + i]);
                if constexpr (PAIRED) {
                    auto up = bfloat16_t(acc[t][8 + ry * 4 + i]);
#ifdef SPARK_PREFILL_GELU_TABLE
                    out[index] = bfloat16_t(float(activation[as_type<ushort>(v)]) * float(up));
#else
                    out[index] = gated_activation(v, up);
#endif
                } else if constexpr (ADD)
                    out[index] = bfloat16_t(float(v) + float(residual[index]));
                else out[index] = v;
            }
    }
}
"""


@cache
def _packer():
    return mx.fast.metal_kernel(
        name="spark_prefill_pack_w4",
        input_names=["codes", "scales", "biases"],
        output_names=["packed"],
        source=_PACK,
    )


def pack(weights, paired):
    n, words = weights[0].shape
    k = words * 8
    return _packer()(
        inputs=list(weights),
        template=[("K", k), ("N", n), ("PAIRED", paired)],
        grid=(n * k // 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n // 32, k // 32, 160)],
        output_dtypes=[mx.uint32],
    )[0]


@cache
def _gelu_table_kernel():
    from ._out_mlp import _GELU, _header

    return mx.fast.metal_kernel(
        name="spark_prefill_bf16_gelu_table",
        input_names=["anchor"],
        output_names=["table"],
        header=_header("erf.h") + _GELU,
        source="""
            uint i = thread_position_in_grid.x;
            table[i] = gated_activation(as_type<bfloat>(ushort(i)), bfloat(1.f));
        """,
        compile_options={"math_mode": "safe"},
    )


def gelu_table(anchor):
    # The layer input keeps this 128 KiB temporary inside the compiled FFN.
    # All four bands share it. Only the kernel object is cached.
    return _gelu_table_kernel()(
        inputs=[anchor],
        grid=(65536, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(65536,)],
        output_dtypes=[mx.bfloat16],
    )[0]


@cache
def _kernel(direct, lookup=False, long_down=False):
    from ._out_mlp import _GELU, _header

    if direct:
        inputs = ["codes", "scales", "biases"]
        load = _DEQUANT.replace("// LOAD_ROW", _DIRECT_ROW).replace(
            "WORD", "words[kk * 4]"
        )
    else:
        inputs = ["packed"]
        load = _TILE_READ + _DEQUANT.replace("// LOAD_ROW", _TILE_ROW).replace(
            "WORD", "words[nf * 4 + ry * 2 + kk]"
        )
    name = "spark_prefill_w4_rows" if direct else "spark_prefill_out_mlp"
    defines = ""
    if lookup:
        name += "_gelu_table"
        defines = "#define SPARK_PREFILL_GELU_TABLE\n"
        inputs.append("activation")
    elif long_down:
        name += "_long_down"
        defines = "#define SPARK_PREFILL_LONG_DOWN\n"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", *inputs, "residual"],
        output_names=["out"],
        header=defines
        + "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        + _header("erf.h")
        + _GELU,
        source=_PROJECT.replace("// LOAD_WEIGHTS", load),
        compile_options={"math_mode": "safe"},
    )


def project(x, weights, paired, residual, *, activation=None, long_down=False):
    k = x.shape[-1]
    m = x.size // k
    n = 20480 if paired else 2560
    direct = isinstance(weights, (tuple, list))
    if direct:
        # Gate/up and long-prefill down reuse each weight row across four M
        # tiles. Out and standalone short down group two adjacent N tiles.
        gm, gn, stripe = (4, 1, 1) if paired or long_down else (1, 2, 1)
    else:
        gm, gn = (2, 2) if m <= 512 else (1, 4)
        stripe = 4
    threads = gm * gn * 32
    row_band = 32 * gm * stripe
    operands = weights if direct else (weights,)
    if activation is not None:
        operands = (*operands, activation)
    return _kernel(direct, activation is not None, long_down)(
        inputs=[x, *operands, x if residual is None else residual],
        template=[
            ("M", m),
            ("N", n),
            ("K", k),
            ("GM", gm),
            ("GN", gn),
            ("STRIPE", stripe),
            ("PAIRED", paired),
            ("ADD", residual is not None),
        ],
        grid=(n // (32 * gn) * stripe * threads, (m + row_band - 1) // row_band, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(*x.shape[:-1], n // 2 if paired else n)],
        output_dtypes=[x.dtype],
    )[0]
