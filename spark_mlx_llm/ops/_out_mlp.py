"""Shape-specialized Spark3 W4/G32 output projection and gated MLP on M5 Pro.

The single-row dot order follows MLX quantized.h (Copyright Apple Inc., MIT).
The multi-row path uses the NAX fragment layout from the installed MLX.
"""

import re
from functools import cache
from pathlib import Path
from threading import Lock

import mlx.core as mx
import numpy as np
from mlx import nn

from . import _out_mlp_prefill
from ._ffn_gate_up import _packed_w4_gate_up
from ._residual_rms import add_rms

_GELU = r"""
inline bfloat16_t gated_activation(bfloat16_t gate, bfloat16_t up) {
    using T = bfloat16_t;
    T arg = T(float(gate) / float(T(1.414213562373095f)));
    T one = T(1.f + float(T(erf(float(arg)))));
    T product = T(float(gate) * float(one));
    return T(float(T(float(product) * 0.5f)) * float(up));
}
"""

_VECTOR = r"""
const uint lane = thread_index_in_simdgroup;
const uint first = (threadgroup_position_in_grid.x * GROUPS + simdgroup_index_in_threadgroup) * ROWS;
constexpr uint outputs = PAIRED ? ROWS * 2 : ROWS;
float result[outputs] = {};
for (uint k = lane * 16; k < K; k += 512) {
    float values[16];
    float sum = 0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 16; i += 4) {
        float a = x[k+i], b = x[k+i+1], c = x[k+i+2], d = x[k+i+3];
        sum += a + b + c + d;
        values[i] = a;
        values[i+1] = b / 16.f;
        values[i+2] = c / 256.f;
        values[i+3] = d / 4096.f;
    }
    #pragma clang loop unroll(full)
    for (uint j = 0; j < outputs; ++j) {
        uint n = first + j % ROWS + (j / ROWS) * (N / 2);
        auto coeff = as_type<metal::vec<bfloat16_t,2>>(table[indices[n*(K/32)+k/32]]);
        auto words = reinterpret_cast<const device ushort*>(codes + n*(K/8) + k/8);
        float dot = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            ushort w = words[i];
            dot += values[4*i] * (w & 15) + values[4*i+1] * (w & 240)
                 + values[4*i+2] * (w & 3840) + values[4*i+3] * (w & 61440);
        }
        result[j] += float(coeff[0]) * dot + sum * float(coeff[1]);
    }
}
for (uint j = 0; j < ROWS; ++j) {
    bfloat16_t value = bfloat16_t(simd_sum(result[j]));
    bfloat16_t up;
    if constexpr (PAIRED) up = bfloat16_t(simd_sum(result[ROWS+j]));
    if (lane == 0) {
        uint n = first + j;
        if constexpr (PAIRED) out[n] = gated_activation(value, up);
        else if constexpr (ADD) out[n] = bfloat16_t(float(value) + float(residual[n]));
        else out[n] = value;
    }
}
"""

# Each 32x32 tile contains 512 bytes of W4 codes in NAX fragment order
# and 64 bytes of uint16 coefficient indices. Gate and up own 16 columns each.
_PACK = r"""
const uint index = thread_position_in_grid.x;
const uint lane = index % 32;
const uint group = (index / 32) % (K / 32);
const uint block = index / K;
const uint qid = lane / 4;
const uint y = (qid & 4) | ((lane >> 1) & 3);
const uint x = ((qid & 2) | (lane & 1)) * 4;
const uint base = (block * (K/32) + group) * 144;
for (uint tile = 0; tile < 2; ++tile) {
    const uint first = PAIRED ? block*16 + tile*(N/2) : block*32 + tile*16;
    for (uint ry = 0; ry < 2; ++ry) {
        uint row = first + y + ry*8;
        for (uint kk = 0; kk < 2; ++kk) {
            uint k = group*32 + kk*16 + x;
            reinterpret_cast<device ushort*>(packed+base)[lane*8+tile*4+ry*2+kk] =
                reinterpret_cast<const device ushort*>(codes)[row*(K/4)+k/4];
        }
    }
}
uint row = PAIRED ? block*16 + lane%16 + (lane/16)*(N/2) : block*32 + lane;
reinterpret_cast<device ushort*>(packed+base+128)[lane] = indices[row*(K/32)+group];
"""

_MATRIX = r"""
using namespace mlx::steel;
const uint split = simdgroup_index_in_threadgroup;
const uint block = threadgroup_position_in_grid.x;
const short2 sc = BaseNAXFrag::get_coord();
NAXTile<float,1,2> result;
result.clear();
for (uint group = split; group < K/32; group += SPLITS) {
    const device uint* tile_data = packed + (block*(K/32)+group)*144;
    auto words = reinterpret_cast<const device metal::vec<ushort,8>*>(tile_data)[thread_index_in_simdgroup];
    NAXTile<bfloat16_t,1,2> activations;
    NAXTile<bfloat16_t,2,2> weights;
    float sum = 0;
    #pragma clang loop unroll(full)
    for (uint tile = 0; tile < 2; ++tile) {
        for (uint ry = 0; ry < 2; ++ry) {
            for (uint kk = 0; kk < 2; ++kk) {
                ushort code = words[tile*4+ry*2+kk];
                for (uint i = 0; i < 4; ++i) {
                    weights.frag_at(tile,kk)[ry*4+i] =
                        bfloat16_t(float((code >> (4*i)) & 15) - 8.f);
                }
            }
        }
        for (uint i = 0; i < 4; ++i) {
            GATE_OR_LOAD_ACTIVATION
            activations.frag_at(0,tile)[i] = v;
            activations.frag_at(0,tile)[4+i] = bfloat16_t(0);
            sum += float(v);
        }
    }
    NAXTile<float,1,2> dot;
    dot.clear();
    tile_matmad_nax(dot, activations, metal::bool_constant<false>{},
                    weights, metal::bool_constant<true>{});
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    auto ids = reinterpret_cast<const device ushort*>(tile_data+128);
    for (uint tile = 0; tile < 2; ++tile) {
        for (uint i = 0; i < 4; ++i) {
            auto coeff = as_type<metal::vec<bfloat16_t,2>>(table[ids[tile*16+sc.x+i]]);
            float scale = coeff[0], bias = coeff[1];
            result.frag_at(0,tile)[i] += scale*dot.frag_at(0,tile)[i] + (bias+8.f*scale)*sum;
        }
    }
}
threadgroup float partials[SPLITS*M*32];
if (sc.y < M) {
    for (uint tile = 0; tile < 2; ++tile) {
        for (uint i = 0; i < 4; ++i) {
            partials[(split*M+sc.y)*32 + tile*16+sc.x+i] = result.frag_at(0,tile)[i];
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
constexpr uint cols = PAIRED ? 16 : 32;
for (uint i = thread_index_in_threadgroup; i < M*cols; i += SPLITS*32) {
    uint offset = (i/cols)*32 + i%cols;
    uint index = (i/cols)*(PAIRED ? N/2 : N) + block*cols + i%cols;
    float value = partials[offset];
    for (uint s = 1; s < SPLITS; ++s) value += partials[s*M*32+offset];
    if constexpr (PAIRED) {
        float up = partials[offset+16];
        for (uint s = 1; s < SPLITS; ++s) up += partials[s*M*32+offset+16];
        out[index] = gated_activation(bfloat16_t(value), bfloat16_t(up));
    } else if constexpr (ADD) {
        out[index] = bfloat16_t(float(bfloat16_t(value)) + float(residual[index]));
    } else {
        out[index] = bfloat16_t(value);
    }
}
"""


_MATRIX_GATED = _MATRIX.replace("            GATE_OR_LOAD_ACTIVATION", r"""
            uint token = sc.y % M, head = group / 8;
            uint dim = (group % 8) * 32 + tile * 16 + sc.x + i;
            auto v = bfloat16_t(float(x[head*x_strides[1] + token*x_strides[2] + dim*x_strides[3]])
                                * float(gates[token*16 + head]));""")
_MATRIX = _MATRIX.replace("            GATE_OR_LOAD_ACTIVATION",
                          "auto v = x[(sc.y%M)*K + group*32 + tile*16 + sc.x+i];")


# In a 16x32 NAX tile, row = group*M + token and column = channel*FOLD + group.
# Only the matching group pairs contribute. Consecutive G32 groups for each
# output channel now come from consecutive addresses in the original W4 row.
_SHARED_MATRIX = r"""
using namespace mlx::steel;
constexpr uint fold = 16 / M;
constexpr uint channels = 32 / fold;
constexpr uint cols = PAIRED ? channels/2 : channels;
const uint block = threadgroup_position_in_grid.x;
const uint split = simdgroup_index_in_threadgroup;
const short2 sc = BaseNAXFrag::get_coord();
auto weight_row = [block](uint channel) {
    if constexpr (PAIRED) return block*cols + channel%cols + (channel/cols)*(N/2);
    return block*cols + channel;
};
float result[2][2][4/fold] = {};
for (uint base = split*fold; base < K/32; base += SPLITS*fold) {
    NAXTile<bfloat16_t,1,2> a;
    NAXTile<bfloat16_t,2,2> b;
    float sums[2] = {};
    #pragma clang loop unroll(full)
    for (uint tile = 0; tile < 2; ++tile) {
        #pragma clang loop unroll(full)
        for (uint ry = 0; ry < 2; ++ry) {
            uint row = sc.y + ry*8;
            uint brow = tile*16 + row;
            uint n = weight_row(brow/fold);
            uint group = base + brow%fold;
            auto words = reinterpret_cast<const device ushort*>(codes) + n*(K/4) + group*8;
            for (uint kk = 0; kk < 2; ++kk) {
                ushort word = words[kk*4 + sc.x/4];
                for (uint i = 0; i < 4; ++i) {
                    b.frag_at(tile,kk)[ry*4+i] = bfloat16_t(float((word >> (4*i)) & 15) - 8.f);
                }
            }
            for (uint i = 0; i < 4; ++i) {
                auto value = x[(row%M)*K + (base+row/M)*32 + tile*16 + sc.x+i];
                a.frag_at(0,tile)[ry*4+i] = value;
                sums[ry] += float(value);
            }
        }
    }
    NAXTile<float,1,2> dot;
    dot.clear();
    tile_matmad_nax(dot, a, metal::bool_constant<false>{}, b, metal::bool_constant<true>{});
    for (uint ry = 0; ry < 2; ++ry) {
        sums[ry] += simd_shuffle_xor(sums[ry], 1);
        sums[ry] += simd_shuffle_xor(sums[ry], 8);
    }
    for (uint tile = 0; tile < 2; ++tile) {
        for (uint ry = 0; ry < 2; ++ry) {
            uint group = (sc.y + ry*8)/M;
            for (uint j = 0; j < 4/fold; ++j) {
                uint i = j*fold + group;
                uint channel = (tile*16 + sc.x + i)/fold;
                uint idx = weight_row(channel)*(K/32) + base+group;
                auto coeff = as_type<metal::vec<bfloat16_t,2>>(table[indices[idx]]);
                float scale = coeff[0], bias = coeff[1];
                result[tile][ry][j] += scale*dot.frag_at(0,tile)[ry*4+i] + (bias+8.f*scale)*sums[ry];
            }
        }
    }
}
threadgroup float partials[SPLITS*fold*M*channels];
for (uint tile = 0; tile < 2; ++tile) {
    for (uint ry = 0; ry < 2; ++ry) {
        uint row = sc.y + ry*8;
        uint offset = (split*16+row)*channels + (tile*16+sc.x)/fold;
        for (uint j = 0; j < 4/fold; ++j) partials[offset+j] = result[tile][ry][j];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint i = thread_index_in_threadgroup; i < M*cols; i += SPLITS*32) {
    uint offset = (i/cols)*channels + i%cols;
    uint index = (i/cols)*(PAIRED ? N/2 : N) + block*cols + i%cols;
    float v = partials[offset], u = 0;
    if constexpr (PAIRED) u = partials[offset+cols];
    for (uint s = 1; s < SPLITS*fold; ++s) {
        v += partials[s*M*channels+offset];
        if constexpr (PAIRED) u += partials[s*M*channels+offset+cols];
    }
    if constexpr (PAIRED) out[index] = gated_activation(bfloat16_t(v), bfloat16_t(u));
    else if constexpr (ADD) out[index] = bfloat16_t(float(bfloat16_t(v)) + float(residual[index]));
    else out[index] = bfloat16_t(v);
}
"""


@cache
def _header(name):
    root = Path(mx.__file__).parent / "include"
    seen = set()

    def expand(path):
        if path in seen:
            return ""
        seen.add(path)
        source = (root / path).read_text().replace("#pragma once", "")
        return re.sub(
            r'^#include "(mlx/[^"]+)"',
            lambda m: expand(m[1]),
            source,
            flags=re.MULTILINE,
        )

    return expand("mlx/backend/metal/kernels/" + name)


@cache
def _supported():
    if (
        mx.__version__ != "0.32.4"
        or not mx.metal.is_available()
        or mx.device_info(mx.gpu)["device_name"] != "Apple M5 Pro"
    ):
        return False
    try:
        _header("steel/gemm/nax.h")
        _header("erf.h")
    except OSError:
        return False
    return True


@cache
def _kernel(single, shared, read_gate=False):
    names = ["codes", "indices", "table"] if single or shared else ["packed", "table"]
    if shared:
        name, source = "spark_out_mlp_shared_nax", _SHARED_MATRIX
    elif single:
        name, source = "spark_out_mlp_qmv", _VECTOR
    else:
        name, source = "spark_out_mlp_nax", _MATRIX_GATED if read_gate else _MATRIX
    return mx.fast.metal_kernel(
        name=name + ("_head_gate" if read_gate else ""),
        input_names=["x", *names, "residual"] + (["gates"] if read_gate else []),
        output_names=["out"],
        ensure_row_contiguous=not read_gate,
        header=("" if single else _header("steel/gemm/nax.h"))
        + _header("erf.h")
        + _GELU,
        source=source,
        compile_options={"math_mode": "safe"},
    )


@cache
def _pack_kernel():
    return mx.fast.metal_kernel(
        name="spark_out_mlp_pack",
        input_names=["codes", "indices"],
        output_names=["packed"],
        source=_PACK,
    )


# An exact 32-bit key holds both BF16 bit patterns. Slot zero represents
# the all-zero key. A full probe window routes the block back to native MLX.
_BUILD_TABLE = r"""
const uint i = thread_position_in_grid.x;
uint key = uint(as_type<ushort>(scales[i])) | (uint(as_type<ushort>(biases[i])) << 16);
uint slot = 0;
if (key != 0) {
    uint h = key ^ (key >> 16);
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    for (uint probe = 0; probe < 64; ++probe) {
        uint candidate = 1 + ((h + probe) & 16383);
        uint found = atomic_load_explicit(keys+candidate, memory_order_relaxed);
        if (found == 0) {
            if (atomic_compare_exchange_weak_explicit(keys+candidate, &found, key,
                    memory_order_relaxed, memory_order_relaxed)) found = key;
        }
        if (found == key) {
            slot = candidate;
            break;
        }
    }
    if (slot == 0) atomic_store_explicit(keys+16385, 1u, memory_order_relaxed);
}
atomic_store_explicit(slots+i, slot, memory_order_relaxed);
"""


@cache
def _dictionary_kernel():
    return mx.fast.metal_kernel(
        name="spark_out_mlp_coefficient_table",
        input_names=["scales", "biases"],
        output_names=["keys", "slots"],
        source=_BUILD_TABLE,
        atomic_outputs=True,
    )


def _encode(weights):
    codes, scales, biases = weights
    keys, slots = _dictionary_kernel()(
        inputs=[scales, biases],
        grid=(scales.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(16386,), scales.shape],
        output_dtypes=[mx.uint32, mx.uint32],
        init_value=0,
    )
    host = np.asarray(keys)
    if host[-1]:
        return None
    # Only this small table crosses to the host. Sort its keys so the final
    # layout is independent of GPU insertion order, then remap indices on GPU.
    table, remap = np.unique(host[:-1], return_inverse=True)
    indices = mx.take(mx.array(remap.astype(np.uint16)), slots)
    mx.eval(indices)
    return codes, indices, mx.array(table)


def _tile(encoded, paired):
    codes, indices, table = encoded
    n, words = codes.shape
    (packed,) = _pack_kernel()(
        inputs=[codes, indices],
        template=[("K", words * 8), ("N", n), ("PAIRED", paired)],
        grid=(n * words // 4, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n // 32, words // 4, 144)],
        output_dtypes=[mx.uint32],
    )
    return packed, table


_lock = Lock()
_TUNED_ROWS = (1, 4, 8) + _out_mlp_prefill.ROWS


def prepare(block, x):
    """Build inference-only caches, invalidating both layouts on parameter replacement."""
    if (
        block.training
        or x.ndim != 3
        or x.shape[-1] != 2560
        or x.size // 2560 not in _TUNED_ROWS
        or x.dtype != mx.bfloat16
        or mx.default_device() != mx.gpu
        or not _supported()
    ):
        return None
    norm = block.post_attention_layernorm
    attn = block.self_attn
    if (
        type(norm) is not nn.RMSNorm
        or norm.eps != 1e-6
        or norm.weight.shape != (2560,)
        or norm.weight.dtype != mx.bfloat16
        or not attn.headwise_attn_output_gate
        or type(attn.g_proj) is not nn.Linear
        or "bias" in attn.g_proj
        or attn.g_proj.weight.dtype != mx.bfloat16
    ):
        return None
    mlp = block.mlp
    modules = (attn.out_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    if any(
        type(module) is not nn.QuantizedLinear
        or module.mode != "affine"
        or (module.bits, module.group_size) != (4, 32)
        or "bias" in module
        for module in modules
    ):
        return None

    def parameters():
        return tuple(a for p in modules for a in (p.weight, p.scales, p.biases))

    single = x.size == 2560
    prefill = x.size // 2560 in _out_mlp_prefill.ROWS
    cache_name = "_out_mlp_prefill_cache" if prefill else "_out_mlp_cache"
    with _lock:
        shared = block.out_mlp_layout == "shared"
        if shared and hasattr(block, "_out_mlp_prefill_cache"):
            object.__delattr__(block, "_out_mlp_prefill_cache")
        sources = parameters()
        prev = getattr(block, cache_name, None)
        if prev is None or any(a is not b for a, b in zip(sources, prev[0])):
            shapes = ((2560, 512), (10240, 320), (10240, 320), (2560, 1280))
            for p, shape in zip(modules, shapes):
                if (
                    p.weight.shape != shape
                    or p.weight.dtype != mx.uint32
                    or p.biases is None
                    or p.scales.dtype != mx.bfloat16
                    or p.biases.dtype != mx.bfloat16
                    or p.scales.shape != p.biases.shape
                    or p.scales.shape != (shape[0], shape[1] // 4)
                ):
                    return None
            gate_up = _packed_w4_gate_up(mlp)
            # The gate/up pack replaces the modules' arrays with aliased views.
            sources = parameters()
            matrices = (sources[:3], gate_up[:3], sources[-3:])
            if prefill and shared:
                # Decode also reads these exact three row-major code buffers.
                cached = getattr(block, "_out_mlp_cache", None)
                if cached is not None:
                    if any(a is not b for a, b in zip(sources, cached[0])):
                        object.__delattr__(block, "_out_mlp_cache")
                    elif cached[2] is not None:
                        object.__setattr__(block, "_out_mlp_cache", (*cached[:2], None))
                return matrices
            if prefill:
                packed = tuple(_out_mlp_prefill.pack(w, i == 1) for i, w in enumerate(matrices))
                mx.eval(packed)
                object.__setattr__(block, cache_name, (sources, packed))
                return packed
            encoded = tuple(_encode(w) for w in matrices)
            if any(p is None for p in encoded):
                encoded = None
            prev = sources, encoded, None
            object.__setattr__(block, "_out_mlp_cache", prev)
        if prefill:
            return prev[1]
        _, encoded, tiles = prev
        if shared:
            if tiles is not None:
                object.__setattr__(block, "_out_mlp_cache", (sources, encoded, None))
            return encoded
        if single or encoded is None:
            return encoded
        if tiles is None:
            tiles = tuple(_tile(p, i == 1) for i, p in enumerate(encoded))
            mx.eval(tiles)
            object.__setattr__(block, "_out_mlp_cache", (sources, encoded, tiles))
        return tiles


@mx.compile
def gated_project(output, x, gate_weight, weights):
    """Apply BF16 head gates on the activation load of a dual-layout W4 projection."""
    rows = x.shape[1]
    gates = mx.sigmoid((x @ gate_weight.T).astype(mx.float32)).astype(output.dtype)
    splits = 4 if rows == 4 else 8
    return _kernel(False, False, True)(
        inputs=[output, *weights, gates, gates],
        template=[("K", 4096), ("N", 2560), ("M", rows), ("SPLITS", splits),
                  ("PAIRED", False), ("ADD", False)],
        grid=(2560 * splits, 1, 1), threadgroup=(32 * splits, 1, 1),
        output_shapes=[(1, rows, 2560)], output_dtypes=[output.dtype],
    )[0]


def project(x, weights, *, paired=False, residual=None):
    k = x.shape[-1]
    m = x.size // k
    if m in _out_mlp_prefill.ROWS:
        return _out_mlp_prefill.project(x, weights, paired, residual)
    n = 20480 if paired else 2560
    add = residual is not None
    template = [("K", k), ("N", n), ("PAIRED", paired), ("ADD", add)]
    shared = m != 1 and len(weights) == 3
    if m == 1:
        groups, rows = (2, 1) if paired else (4, 2) if add else (2, 4)
        template += [("GROUPS", groups), ("ROWS", rows)]
        threads = n // (2 if paired else 1) // rows * 32
    elif shared:
        groups = 16 if m == 4 else 8
        template += [("M", m), ("SPLITS", groups)]
        threads = n * (16 // m) * groups
    else:
        groups = 4 if m == 4 and not paired else 8
        template += [("M", m), ("SPLITS", groups)]
        threads = n // 32 * groups * 32
    return _kernel(m == 1, shared)(
        inputs=[x, *weights, residual if add else x],
        template=template,
        grid=(threads, 1, 1),
        threadgroup=(groups * 32, 1, 1),
        output_shapes=[(*x.shape[:-1], n // 2 if paired else n)],
        output_dtypes=[x.dtype],
    )[0]


def _ffn_rows(x, attention, norm, gate_up, down):
    h, z = add_rms(x, attention, norm, native_rounding=True)
    activated = project(z, gate_up, paired=True)
    return project(activated, down, residual=h)


@mx.compile
def ffn(x, attention_output, norm, gate_up, down):
    rows = x.reshape(1, -1, 2560)
    attention = attention_output.reshape(rows.shape)
    if rows.shape[1] in (2047, 2048) and isinstance(gate_up, (tuple, list)):
        # Each down projection consumes at most 512 x 10240 GEGLU elements.
        activation = _out_mlp_prefill.gelu_table(norm)
        bands = []
        for start in range(0, rows.shape[1], 512):
            band = slice(start, start + 512)
            h, z = add_rms(rows[:, band], attention[:, band], norm, native_rounding=True)
            a = _out_mlp_prefill.project(z, gate_up, True, None, activation=activation)
            bands.append(_out_mlp_prefill.project(a, down, False, h, long_down=True))
        result = mx.concatenate(bands, axis=1)
    else:
        result = _ffn_rows(rows, attention, norm, gate_up, down)
    return result.reshape(x.shape)
