# Spark X3 text and vision inference

### Spark3 / Spark X3

`spark_mlx_llm/spark3.py` supports `Spark3ForCausalLM` checkpoints with
`model_type: spark3`. It supports SWA, full attention and QSA.

The Spark3 model, MLP, attention, RoPE, residual blocks and quantization adapters
are defined independently in this module; it does not import or subclass the
Spark2_5 implementation.

- Factorized query projection follows `q_down_proj -> RMSNorm -> q_up_proj -> RoPE`
  and requires a positive `q_lora_rank` matching the checkpoint. QSA also accepts
  direct query projection, including checkpoints with fused `q_k_v_proj` weights.
- Separate K/V projections, MQA/GQA, partial non-interleaved RoPE, optional
  head-wise sigmoid output gates, and GELU-gated MLPs.
- Per-layer sliding/full attention and tied or independent output embeddings.
- Optional FULL CED: `kv_source_layer_ids` is one zero-based FULL producer
  index. Every later FULL layer reads its KV, computes its own Q, and omits
  its K/V projections. SWA layers retain independent KV.

The current 9B CED configuration uses 40 layers, hidden size 4096, intermediate
size 12288, 32 Q heads, one KV head, head dimension 256, Q rank 1024, a 512-token
window, and an independent LM head over 131072 tokens. The schedule is
`[SWA, SWA, SWA, FULL] * 10`. Producer layer 19 supplies layers 23, 27, 31, 35
and 39. Checkpoint RoPE settings override the configuration defaults.

`model.make_cache()` returns **35 cache objects** for this model, ordered by
the owning layer indices in `model.model.cache_layer_ids`. Consumers allocate
no cache. This permits native MLX LM prompt-cache save/load without duplicate
storage or updates. Both full-sequence inference and cached chunked prefill /
decode preserve causal attention and absolute RoPE positions across SWA wraps.
Legacy exports containing unused consumer K/V weights are accepted; missing
owner weights still fail strict loading.

Load an unquantized BF16 or already MLX-quantized checkpoint through the same
Python `load()` API and CLI. Model selection follows `config.json`:

```sh
spark-mlx generate --model /path/to/spark3 --prompt '你好' --max-tokens 32
```

For explicit construction, use `from spark_mlx_llm.spark3 import Model,
ModelArgs`, or the package aliases `Spark3Model` and `Spark3ModelArgs`.
The `spark-mlx generate`, `spark-mlx chat` and `spark-mlx server` commands support
both architectures for text inference. Native MLX affine weight quantization
keeps head-gate projections at source precision. The unified `spark-mlx convert`
command remains Spark2_5-only; use the Spark3 quantization tool below for X3
checkpoints.

### QSA

当 checkpoint 提供全部五个 `indexer_*` 参数时，所有 `full_attention` 层启用 QSA。
配置也接受 `qwen_sparse_attention` 层类型和同名 RoPE 分组。QSA 的主注意力与
indexer 使用同一套 RoPE 或 mRoPE 配置。`apply_q_lora=true` 使用低秩 Q，
QSA checkpoint 省略该字段或设为 `false` 时使用直接 Q 投影。

索引器每积累 `indexer_compress_ratio` 个 token，就把索引键取均值、做 RMSNorm，
再用块首 token 的坐标旋转。每个查询按索引头的 `sum(ReLU(q · k)) / sqrt(d)`
为完整历史块打分，最多选择 `indexer_budget / indexer_compress_ratio` 块，同分时优先选较早的块。
主注意力读取这些块的原始 KV，并始终包含当前未满块中满足因果条件的 token。

三档模型的 prefill 和 decode 参数、延迟、峰值内存及输出对照见 [QSA 调优记录](qsa-tuning.md)。

单请求 BF16 推理可通过 `load(path, model_config={"qsa_block_attention": True})` 启用块索引 attention。
M5 系列 GPU 的块 attention 直接读取主 KV，支持 16、32 个查询头，以及 query 行数至少 256 的 8 头 prefill。三档均使用 1 个 KV 头、头维度 256、
块长 4 和 2048 token 预算。该选项默认关闭。分段 softmax 和 BF16 权重舍入可能改变接近并列的 token 排序。

单路 decode 或多 token 验证时，`M` 表示同一请求本次追加的连续 query 数。对于 `1 ≤ M ≤ 8`、4 个 128 维索引头且 query 正好位于 KV 缓存末尾的调用，第一行可见至少 512 个完整块、缓存共有 513–32768 个完整块时，三档模型可一次为全部 M 行打分。每行独立选出 512 个可见块，并加入自己可见的 0–3 个尾部 token。8 头模型在 M5 Pro/Max 上直接按块号读取 KV，用 128 个交错分区沿用 MLX 单 query 向量 attention 的归约顺序。16、32 头沿用块 attention 的分段，省去显式位置数组。8 头在其余短 query 情形使用原有 gather 路径。

8 头和 16 头模型在 4 个 128 维索引头、当前 query 数 `L ≥ 256` 时，按主 KV 长度和 `L` 分别选择每批 query 行数与 KV 分段。每批估算打分元素上限为 2²⁵，实际行数也受剩余 query 数限制。例如 32K、L=2048 时两档都使用 64 行、416-token 分段。128K、L=2048 时 8 头使用 64 行、416-token 分段，16 头使用 64 行、544-token 分段。

对 32 个主查询头、4 个 128 维索引头的模型，块索引内核按当前层的 query 数 `L` 和主 KV 长度选路。
当 `L ≥ 256` 且主 KV 长度在 [4K, 96K) 内时，内核按 416 个已选 KV token 分段，满预算的 2048 个 token 加因果尾部最多需要 5 段。
下表为 M5 Pro 单路 BF16 prefill 按整块延迟调优后的每批 query 上限。1K 表示 1024 个 token，主 KV 长度包含当前 chunk。

| 主 KV 长度 | 256 ≤ L ≤ 512 | L > 512 |
|---|---:|---:|
| [4K, 16K) | 64 | 44 |
| [16K, 32K) | 24 | 64 |
| [32K, 48K) | 32 | 64 |
| [48K, 56K) | 24 | 36 |
| [56K, 64K) | 24 | 16 |
| [64K, 72K) | 16 | 16 |
| [72K, 96K) | 24 | 24 |

这一区间每批的索引打分预算为 2²² 个估算元素，实际行数还受剩余 query 数限制。
主 KV 小于 4K 且 `L ≥ 256` 时，两档 chunk 分别使用 12 行、384-token 分段和 16 行、320-token 分段。
从 96K 起，`L ≥ 256` 时每批至多 16 行，受 2²¹ 的打分预算限制，KV 分段由块注意力内核选择。

对本地 16 头、2560 隐藏维、索引预算 2048 的 X3 QSA 配置，启用 `qsa_block_attention=True` 后，
匹配的 M5 Pro W4/G32 模型在单请求、单行、KV 长度 2048–17408 的前向中启用优化的输出投影、FFN 和 mRoPE 系数复用。
显式设置 `tuned_out_mlp=False` 可关闭这组自动优化。`tuned_out_mlp="decode"` 可显式对支持的单行前向启用投影和 FFN。KV 长度为 2052–17408 时，匹配的 16 头 QSA 层打包低秩 Q 和主 K/V 投影，独立计算索引与门控投影，
在一次 Metal 派发中计算主 Q/K 的 mRoPE 和索引 Q 的归一化与 mRoPE，并在稀疏 attention 归并时写出门控结果。
索引使用原打分、精确 Top-K 及原有并列分数规则。稀疏分支继续维护压缩键与未满块，可跨过该区间续写。

CED 源层维护主 KV、压缩索引键和未满块状态。后续 QSA 消费层共用这些缓存，
使用自己的索引 query 选块。`model.make_cache()` 按物理拥有层添加索引缓存，
支持跨 chunk、逐 token decode 和 MLX-LM prompt cache 保存与恢复。

### 尾部 prefill

Spark3 CED 模型在 `spark_mlx_llm.generate` 单请求文本生成中默认开启尾部 prefill。
模型按 SWA 窗口保留尾部 token。9B CED 模型默认每块处理 2048 个输入 token，
后 20 层只在末尾的缓存重建阶段处理块尾最多 512 个 token。

```python
from spark_mlx_llm import generate, load

model, tokenizer = load("/path/to/9b_ced_20000-w4-head8-g64")
result = generate(model, tokenizer, "你好")
```

模型将每个预填充块完整处理到第 19 层（从 0 开始）。块长至少为一个 SWA 窗口时，
第 20–39 层从最后一个中间块开始重建自己的窗口。若最后一个中间块短于窗口，
重建从再前一个块开始，以保留短块需要的历史 KV。参与重建的块将其尾部最多
512 个 token 送入后 20 层，并保留这些 token 的绝对位置。
FULL 消费层读取第 19 层完整的因果 KV。最后一个 prompt token 和后续 decode
走常规前向。
加载时传入 `model_config={"ced_prefill_keep_tokens": None}` 可以关闭尾部 prefill。
适用范围见 [验证说明](defensive-notes.md#ced-tail-prefill)。

### SWA prefill 跳块

X3 4B 默认在 M5 Pro、MLX 0.32.4、单请求、BF16 KV、512 滑窗和至少 1024 个
query token 的 SWA prefill 上启用跳块。
每个 Q 块按滑窗算出可见的 KV 块范围，边界仍按 token 屏蔽。其他形状和设备走原生 SDPA。
调用 `model.set_swa_prefill_kv_skip(False)` 可切回原生实现，用于 prefill A/B 测量。

### W4/G32 FFN

Metal 上的 BF16 推理在 M=1、4、8 时使用打包的 W4/G32 gate/up。两组权重和量化系数
按输出通道打包，由一次 MLX `quantized_matmul` 投影后切成 gate 和 up。打包权重在后续调用中复用。
M 为进入 FFN 的总 token 行数。

### Spark3 images and mRoPE

Spark3 also loads nested `text_config` plus optional `vision_config`, including
the local `models/test/hf_latest` checkpoint. Explicit root text fields override
nested fields. A single-element CED source list such as `[19]` is accepted.
The existing flat 9B CED checkpoint continues to use its original text path,
ordinary RoPE and 35 owner KV caches.

The MLX vision tower follows `SglangSparkPlugin`: biased Linear patch embedding
after temporal averaging, interpolated absolute positions, adjacent-pair 2D
RoPE, pre-norm Transformer blocks, and a 2x2 spatial merger. It accepts the
checkpoint's `model.visual.*` names and the shorter `visual.*` prefix. Vision
weight shapes are strictly checked. Video and audio are not supported.

The vision implementation keeps the original `native` path and one optional
`segmented` backend. The final QKV/RoPE, Attention, projection and MLP kernels
live in `spark_mlx_llm/vit_fusion`. See the [ViT fusion guide](vit-fusion.md)
for the computation flow, configuration, fixed-input tests and measured results.

The text model reads `mrope_section` and `mrope_interleaved` independently for
SWA/FULL layers, including the interleaved layout used by `hf_latest`. Image
tokens receive T/H/W coordinates; later text and decode retain the resulting
position offset. Each mRoPE request has one additional native `ArraysCache`
holding that offset, so save/load retains it and concurrent requests do not
share position state. These caches cannot be trimmed into an image prefix.

Install Pillow for image loading and resizing (no PyTorch is required):

```sh
python -m pip install -e '.[vision]'
spark-mlx generate --model ../models/test/hf_latest \
  --image /absolute/path/to/image.png --prompt '请描述这张图片。' --max-tokens 128
```

For the locked uv environment, use `uv sync --locked --extra vision` and run
`.venv/bin/spark-mlx generate`. The unified `generate()` Python API also accepts
`images`, an optional matching `processor`, and `images_kwargs`, and returns the
same `GenerationResult` or streaming chunks as text generation. The CLI supports
`--stream`, `--json` and `--stats` for image prompts. Multimodal requests retain
model-precision KV caches and do not support speculative decoding.

Repeat `--image` for multiple images. The CLI inserts one image placeholder per
image before applying the checkpoint's chat template, unless the prompt already
contains image placeholders. Both one-placeholder-per-image and already expanded
contiguous placeholders are accepted. `--image-min-pixels` and
`--image-max-pixels` control the resize bounds. Supply `--tokenizer-path` if the
checkpoint's matching tokenizer is stored separately.

The supplied `hf_latest` tokenizer vocabulary contains `<|System|>`, `<|User|>`
and `<|Bot|>` (and older `<System>`, `<User>`, `<Bot>` tokens). Its bundled chat
template instead uses `<｜User｜>` / `<｜Assistant｜>`, which are not registered
role tokens in that vocabulary. This can produce repeated role text. The
package preserves the checkpoint template; pass the actual training template
with `--chat-template /path/to/template.jinja`, or supply the exact serialized
training prompt with `--no-apply-chat-template`. A vocabulary alone does not
establish the training prompt's newline, end-of-turn or system-message rules.

Preprocessing reads `preprocessor_config.json` when present; otherwise it uses
Qwen-style patch grouping, Pillow bicubic resize, repeated still frames and RGB
mean/std 0.5, following the SGLang plugin's fallback convention. The processor
validates the patch/temporal/merge geometry against the vision config. Use the
checkpoint's training preprocessing settings for quality evaluation.

The Python image API uses MLX LM's generation/sampling machinery and encodes
images once, including when prefill chunks split an image:

```python
from spark_mlx_llm import load, Spark3Processor, generate_multimodal

model_path = "../models/test/hf_latest"
model, tokenizer = load(model_path)
processor = Spark3Processor.from_pretrained(model_path, tokenizer, model.args)
prompt = processor.image_placeholder + "\n请描述这张图片。"
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    tokenize=False, add_generation_prompt=True,
)
text = generate_multimodal(
    model, processor, prompt, ["/absolute/path/to/image.png"], max_tokens=128,
)
```

`generate_multimodal` starts a fresh prompt. For explicit cache continuation,
call the model with processor-produced `pixel_values`, `image_grid_thw` and
`image_offsets`, or with prepared embeddings and explicit `[3,batch,length]`
positions. Text-only calls work for both ordinary RoPE and mRoPE checkpoints.
Image requests currently accept one prompt per call; multiple images within it
are supported. The unified chat/server commands remain text interfaces;
their HTTP image routing is not implemented by this package.

Run the numerical/cache tests and opt in to real multimodal header checks:

```sh
python -m pytest tests/ -v
SPARK3_MM_MODEL=../models/test/hf_latest \
  python -m pytest tests/test_spark3_multimodal.py -v
```

Run unit tests and opt in to real-checkpoint integration checks:

```sh
python -m pytest tests/ -v
SPARK3_MODEL=/path/to/spark3 python -m pytest tests/test_spark3_integration.py -v
```

The integration checks inspect every shard's completeness and parameter shapes,
strictly load the checkpoint, and compare cached decode with a full forward.
For BF16, they require equal greedy tokens, relative logit L2 error below 2%,
and output-distribution KL divergence below 0.002. The tiny-model unit tests
separately use a strict FP32-to-FP64 NumPy comparison on CPU, precision-aware
Metal checks, chunked prefill, SWA wraps and cache serialization.

### Quantize BF16 Spark3 to W4 with an 8-bit LM head

[`tools/quantize_spark3_w4_head8.py`](../tools/quantize_spark3_w4_head8.py)
converts local BF16 Spark3 checkpoints directly to MLX affine weights without
calibration. Text matrices and input embeddings use 4 bits, while `lm_head`
uses 8 bits; both use group size 64. Vision weights, attention head gates,
normalization weights and biases remain BF16. Activations are not quantized.
For tied checkpoints, the converter exports independent 4-bit input embeddings
and an 8-bit output head and sets `tie_word_embeddings` to false.

Run from the repository root with the installed MLX environment:

```sh
.venv/bin/python tools/quantize_spark3_w4_head8.py \
    --input-root ../models/test \
    --models 9b_ced_20000 hf_latest second_hf \
    --output-root ../models/quantized_mlx
```

These are the defaults; default paths are resolved relative to the repository,
so the script can also be called from another working directory. Outputs are
named `<model>-w4-head8-g64`. Existing output or `.incomplete` directories are
never overwritten; use a new `--output-root` to repeat a conversion.

The converter processes tensors in batches and writes shards of approximately
1 GiB. Before publishing each output directory, it verifies the saved tensor
shapes and dtypes, byte equality of preserved BF16 tensors, strict model loading,
text prefill and cached decode, and a synthetic image forward for vision models.
Each model includes `quantization_report.json`; the output root receives
`quantization_summary.json` after all requested models finish. These checks
verify loading and execution, without evaluating generation quality.
