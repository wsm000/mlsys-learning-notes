# SGLang KV Cache 量化源码简报 · Task5 2.3 用

> 全部引用来自 **sgl-project/sglang@a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2**（2026-11-15T12:12:21Z）。
> 抽取快照：`_raw/` 下相关片段（`kv_cache_dtype.py` 全文、`choices.py:60-90`、`memory_pool.py` 关键行、`quantized_kv_cache.mdx` 关键段）。

## 0. 三句话结论

1. `--kv-cache-dtype` 的合法取值是 **8 个**（`auto, fp8_e5m2, fp8_e4m3, mxfp8, bf16, bfloat16, nvfp4, fp4_mx_block16`），**没有 `fp4_e2m1` 这个名字**（FP4 用 `nvfp4` / `fp4_mx_block16`），默认 `auto`。
2. **FP8 KV 不需要专门的 `MHATokenToKVPoolFP8` 类**：仍然用 `MHATokenToKVPool`，量化/反量化逻辑挂在 `quant_method` 上（`k_scale_buffer`/`v_scale_buffer` + `dequantize_kv_tensor`）；只有 FP4/MXFP8 才有专门的子类（`MHATokenToKVPoolFP4`、`MHATokenToKVPoolMXFP8`）。
3. **官方明确写了「反量化不与 attention 融合会严重掉性能」**——就是 `quantized_kv_cache.mdx:11` 那段 Warning（原文见 §4），这是 Task5 2.3 最该引的一句话。

## 1. `--kv-cache-dtype` 的全部 choices（原文）

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/arg_groups/choices.py:69-79
BUILT_IN_KV_CACHE_DTYPES = (
    "auto",
    "fp8_e5m2",
    "fp8_e4m3",
    "mxfp8",
    "bf16",
    "bfloat16",
    "nvfp4",
    "fp4_mx_block16",
)
KV_CACHE_DTYPE_CHOICES = list(BUILT_IN_KV_CACHE_DTYPES)
```

插件/平台还能继续追加（`choices.py:249` 的 `add_kv_cache_dtype_choices = KV_CACHE_DTYPE_CHOICES.extend`），
所以「完整可接受集合」运行时可能更多；上面 8 个是 builtin。

> ⚠️ **诚实边界**：`--kv-cache-dtype` 这个 argparse 字段本身的定义**不在我抓取的 60 个文件里**
> （`grep -rn 'kv_cache_dtype:' ` 在 `arg_groups/` 只命中 `fields/spec.py:151` 的 `speculative_draft_kv_cache_dtype`）。
> 取值集合以 `choices.py:69-79` 为准（它被 `fields/*.py` 引用为 `choices=KV_CACHE_DTYPE_CHOICES`）。
> **默认值**：从 `kv_cache_dtype.py:43` 的 `if server_args_kv_cache_dtype == "auto":` 与 `spec.py:160` 的
> "Default follows --kv-cache-dtype" 反推，默认是 `auto`；未直接抓到 `= "auto"` 那一行。

## 2. 字符串 → torch.dtype 的映射（含每个取值的语义）

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/mem_cache/kv_cache_dtype.py:28-107（节选）
def configure_kv_cache_dtype(
    *,
    server_args_kv_cache_dtype: str,
    quant_config: Optional["QuantizationConfig"],
    model_dtype: torch.dtype,
    is_draft_worker: bool,
    is_dflash: bool,
    speculative_draft_attention_backend: str,
    speculative_draft_kv_cache_dtype: Optional[str] = None,
) -> tuple[str, torch.dtype]:
    """(label, torch dtype) of a runner's KV cache; a pool in the compute
    dtype is labelled "auto", which backends gate FP8 casts and descales on."""
    if is_draft_worker and speculative_draft_kv_cache_dtype is not None:
        server_args_kv_cache_dtype = speculative_draft_kv_cache_dtype
    kv_cache_dtype_str = server_args_kv_cache_dtype
    if server_args_kv_cache_dtype == "auto":
        kv_cache_quant_algo = getattr(quant_config, "kv_cache_quant_algo", None)
        if (
            isinstance(kv_cache_quant_algo, str)
            and kv_cache_quant_algo.upper() == "FP8"
        ):
            kv_cache_dtype = fp8_dtype if _is_hip else torch.float8_e4m3fn
            kv_cache_dtype_str = TORCH_DTYPE_TO_KV_CACHE_STR[kv_cache_dtype]
        else:
            kv_cache_dtype = model_dtype
    elif server_args_kv_cache_dtype == "fp8_e5m2":
        ...
            kv_cache_dtype = torch.float8_e5m2
    elif server_args_kv_cache_dtype == "fp8_e4m3":
        ...
            kv_cache_dtype = torch.float8_e4m3fn
    elif server_args_kv_cache_dtype == "mxfp8":
        kv_cache_dtype = torch.float8_e4m3fn
    elif server_args_kv_cache_dtype in ("bf16", "bfloat16"):
        kv_cache_dtype = torch.bfloat16
    elif server_args_kv_cache_dtype in ("nvfp4", "fp4_mx_block16"):
        if hasattr(torch, "float4_e2m1fn_x2"):
            kv_cache_dtype = torch.float4_e2m1fn_x2
            logger.warning(
                "%s KV Cache might lead to an accuracy drop!",
                server_args_kv_cache_dtype.upper(),
            )
        else:
            raise ValueError(...)
    elif (
        storage_dtype := registered_kv_cache_storage_dtype(server_args_kv_cache_dtype)
    ) is not None:
        kv_cache_dtype = storage_dtype
    else:
        raise ValueError(f"Unsupported kv_cache_dtype: {server_args_kv_cache_dtype}.")
```

| `--kv-cache-dtype` | torch dtype | 备注 |
|---|---|---|
| `auto`（默认） | = `model_dtype`；若 `quant_config.kv_cache_quant_algo == "FP8"` 则升级成 FP8 | **`auto` 是"未量化池"的标签**，backend 用它来决定要不要做 FP8 cast/descale（见 docstring） |
| `fp8_e5m2` | `torch.float8_e5m2`（HIP 用 `fp8_dtype`） | CPU 上直接报错 |
| `fp8_e4m3` | `torch.float8_e4m3fn`（HIP 用 `fp8_dtype`） | 最常用 |
| `mxfp8` | `torch.float8_e4m3fn`（+ block scale） | **需要 SM100+（Blackwell）**，见 `kv_cache_hook.py:103-112` |
| `bf16` / `bfloat16` | `torch.bfloat16` | 两个名字等价 |
| `nvfp4` / `fp4_mx_block16` | `torch.float4_e2m1fn_x2` | **需要 Blackwell SM100/SM120** + PyTorch 2.8/CUDA 12.8+ |

平台门槛原文（`arg_groups/kv_cache_hook.py`）：

- `handle_mxfp8_kv_cache_compatibility`（103-112）：`if cfg.kv_cache_dtype != "mxfp8": ...` 否则报
  `"--kv-cache-dtype mxfp8 requires an SM100+ (Blackwell) GPU for the ..."`
- 159-175 附近：`nvfp4` 需要 SM100 或 SM120，提示 `"Use --kv-cache-dtype=fp4_mx_block16 for the block-size-16 FP4 recipe."`

> 对 **RTX 4090 D**（Ada，SM89）的直接含义：`mxfp8` / `nvfp4` / `fp4_mx_block16` **全部不可用**；
> 能试的只有 `fp8_e4m3` / `fp8_e5m2`。这是 Task5 2.3 的硬约束，写笔记时要明写。

## 3. dtype → KV Pool 具体类：**FP8 没有专门类，FP4/MXFP8 才有**

`mem_cache/memory_pool.py`（6630 行）里全部的池类：

```
2281  class MHATokenToKVPool(KVCache, MHAKVView)
3533  class NoOpMHATokenToKVPool(MHATokenToKVPool)
3644  class MHATokenToKVPoolFP4(MHATokenToKVPool)
3798  class PageMajorMHATokenToKVPool(MHATokenToKVPool)
3870  class MHATokenToKVPoolMXFP8(MHATokenToKVPool)
4251  class HybridLinearKVPool(KVCache)
4858  class MLATokenToKVPool(KVCache, MLAKVView)
5273  class MLATokenToKVPoolFP4(MLATokenToKVPool)
5432  class DSATokenToKVPool(MLATokenToKVPool)
6111  class MiniMaxSparseKVPool(KVCache)
6606  class UnlimitedOCRV2KVPool(MiniMaxSparseKVPool)
```

**关键更正**（很多旧笔记会写错）：这里**没有 `MHATokenToKVPoolFP8`**。
FP8 KV 走的是 `MHATokenToKVPool` + 一个 **KV-cache quant method** 对象；
只有 FP4（`MHATokenToKVPoolFP4`）与 MXFP8（`MHATokenToKVPoolMXFP8`）因为 buffer 布局不同才单独成类。

证据链（全部在 `MHATokenToKVPool` 内）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/mem_cache/memory_pool.py:2574-2626（节选）
        self._check_quantized_buffer_access_requirements()

    def _check_quantized_buffer_access_requirements(self):
        expected_workspace_dtype = self.quant_method.dequant_workspace_dtype()
        has_k_workspace = self.dq_k_buffer is not None
        has_v_workspace = self.dq_v_buffer is not None
        has_k_native_scales = self.native_k_scale_buffer is not None
        ...
        if has_k_workspace != has_v_workspace:
            raise RuntimeError(
                f"KV cache method {self.quant_method.name!r} created only one "
                "dequant workspace buffer."
            )
```

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/mem_cache/memory_pool.py:2944-2976（节选）
        local_layer_id = layer_id - self.start_layer
        if (
            self.is_quantized_kv_cache
            and self.quant_method.needs_plain_kv_dequant_read()
        ):
            return self.quant_method.dequantize_kv_tensor(
                self.k_buffer[local_layer_id],
                self.k_scale_buffer[local_layer_id],
                layer_id,
            )
        ...
            return self.quant_method.dequantize_kv_tensor(
                self.v_buffer[local_layer_id],
                self.v_scale_buffer[local_layer_id],
                layer_id,
            )
```

→ **这就是「未融合」的那条慢路径**：`needs_plain_kv_dequant_read()` 为真时，`get_k()`/`get_v()`
会**先把整段 KV 反量化成一个 workspace 张量**（`dq_k_buffer`/`dq_v_buffer`）再交给 attention。
每层每步都要多做一次读-反量化-写，并且 workspace 还要额外显存。

scale 的分配与解析：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/mem_cache/memory_pool.py:2206-2221
    # No scale on ROCm: the eager fallback below is a plain saturating cast, which the fused kernel does
    # bit-exactly at scale 1.0 (one launch instead of five per layer).
    fused_k_scale = (
        1.0
        if _is_hip and k_scale is None
        else _resolve_fused_scale(
            ...
            getattr(layer, "k_scale_float", None),
        )
    )
    fused_v_scale = (
        1.0
        if _is_hip and v_scale is None
        else _resolve_fused_scale(
            ...
```

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/mem_cache/memory_pool.py:3167-3170
    def _quantized_scales(self, global_layer_id: int, k_scale, v_scale):
        if k_scale is None and hasattr(self.quant_method, "k_scales_gpu"):
            k_scale = self.quant_method.k_scales_gpu[
                global_layer_id : global_layer_id + 1
            ]
```

即：**scale 是按 layer 存的 buffer**（`k_scale_buffer` / `v_scale_buffer`，或 quant method 持有的 `k_scales_gpu` /
`v_scales_gpu`），不是全局一个标量；FP8 需要**预先标定**（见 §4 的 Scaling Factors 段），
FP4/MXFP8 是 block-wise、在量化/反量化时**动态算**，不需要预标定。

## 4. ⭐ 官方原文：反量化未与 attention 融合会严重掉性能

```
ref: sgl-project/sglang@a51b0e2 docs/docs/advanced_features/quantized_kv_cache.mdx:10-13

<Warning>
**Performance Warning**: When quantized KV cache must be dequantized before use in attention operations, performance can be extremely slow if dequantization is not fused with the attention kernel. Always verify that your chosen attention backend supports quantized KV cache. Backends without fused support may experience significant throughput degradation, potentially negating the memory benefits.

**Backend Support**: Not all attention backends support quantized KV cache. Refer to [Attention Backend](./attention_backend) for which backends support it.
</Warning>
```

- 链接：`https://github.com/sgl-project/sglang/blob/a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2/docs/docs/advanced_features/quantized_kv_cache.mdx#L10-L13`
- 文档页：`https://docs.sglang.ai/advanced_features/quantized_kv_cache.html`
- 同一份文档里另外两条可直接引用的原文：
  - `:104` — "FP8 quantization requires scaling factors to properly quantize and dequantize the KV cache."
  - `:138` — "**FP4 (MXFP4)**: Unlike FP8, FP4 quantization handles scaling factors automatically on-the-fly during quantization and dequantization. No pre-quantized models or external scaling factor files are required—the block-based scaling factors are computed dynamically as needed."

这段 Warning 正好就是 Task5 2.3 要论证的核心：**KV 量化省显存 ≠ 提速；不融合就掉性能**。
而「哪些 backend 融合了」这件事，SGLang 自己在 `attention_backend` 文档里另开一节说明（见 `attn-backend-cudagraph.md`）。

## 5. attention 侧怎么处理 fp8 KV（耦合点）

三处硬证据：

**(1) "未量化"是用字符串 `"auto"` 标记的**，backend 靠它决定走不走 cast/descale：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/mem_cache/kv_cache_dtype.py:38-39
    """(label, torch dtype) of a runner's KV cache; a pool in the compute
    dtype is labelled "auto", which backends gate FP8 casts and descales on."""
```

**(2) backend 的接口里确实有 `kv_cache_dtype` 参数**（以 FlashInfer 为例）：

```
ref: sgl-project/sglang@a51b0e2 python/sglang/srt/layers/attention/flashinfer_backend.py:3006,3014
kv_cache_dtype: torch.dtype,
kv_cache_dtype: Data type of the KV cache
```

**(3) 反例最能说明「融合」是逐 backend 的事**——DFLASH 的 fa4 draft 明确读不了 fp8 KV：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/mem_cache/kv_cache_dtype.py:89-105
    # DFLASH: fa4 draft attention can't read the target's fp8 KV (needs K.dtype == Q.dtype),
    # so give the fa4 draft its own compute-dtype KV. fp8-capable backends keep the target dtype.
    if (
        is_draft_worker
        and is_dflash
        and speculative_draft_attention_backend == "fa4"
        and kv_cache_dtype != model_dtype
    ):
        logger.info(
            "DFLASH fa4 draft: overriding KV cache dtype %s -> %s "
            "(fa4 needs K.dtype == Q.dtype; cannot read the target's quantized KV).",
            kv_cache_dtype,
            model_dtype,
        )
        kv_cache_dtype = model_dtype
        # "auto" is the tag for an unquantized pool; backends gate descale on it.
        kv_cache_dtype_str = "auto"
```

> 这条注释是「KV 量化的代价是 backend 兼容性矩阵」的最佳一手证据：
> **fa4 要求 K.dtype == Q.dtype，于是 SGLang 主动给 draft 降级回 bf16，把省下的显存又还回去。**

## 6. 对 Task5 2.3 的可操作结论

1. **4090 D（SM89）上唯一可试的 KV 量化是 `--kv-cache-dtype fp8_e4m3`**（或 `fp8_e5m2`）；
   `mxfp8`/`nvfp4`/`fp4_mx_block16` 有 SM100/SM120 硬门槛，**直接排除**（`kv_cache_hook.py:103-112`、159-175）。
2. **FP8 KV 不是"打开就快"**：如果所选 attention backend 的 kernel 不融合 descale，就会走
   `get_k()/get_v()` → `dequantize_kv_tensor` → 额外 `dq_k/dq_v` workspace 的路径（`memory_pool.py:2944-2976`），
   代价是**每层每步两次额外搬运 + 一块额外显存**，官方说这会 "potentially negating the memory benefits"。
3. 因此 Task5 2.3 的正确结论姿势是：**报告"显存下降 X% / 吞吐下降 Y%"这对数字**，并引用 §4 的 Warning 解释为什么，
   而不是笼统说"KV 量化能省显存"。
4. 若要定量判断 backend 是否融合，可看跑起来后是否分配了 `dq_k_buffer`/`dq_v_buffer`
   （`memory_pool.py:2576-2617` 的断言逻辑会因 backend 是否声明 `DEQUANT_WORKSPACE` 而不同）。

## 7. 未取到 / 待补

| 点 | 状态 | 已尝试 |
|---|---|---|
| `--kv-cache-dtype` 字段定义行与默认值原文 | **未取到** | `grep -rn 'kv_cache_dtype:'` 覆盖 60 个文件，只命中 `fields/spec.py:151`；取值集合用 `choices.py:69-79` 替代 |
| `store_kv` 的 fp8 写入实现（是否有 fused quant kernel） | **未取到** | `grep '^    def store_kv'` 在 `memory_pool.py` 命中 0（说明签名在不同缩进/装饰器下），未抓到函数体 |
| 各 attention backend 的 fused descale 清单 | 部分 | 只确认 flashinfer 有 `kv_cache_dtype` 参数；完整矩阵见 `attn-backend-cudagraph.md` 与官方 `attention_backend` 文档 |
| `layers/quantization/kv_cache.py`（KV quant method 基类） | 未抓 | 树里有该文件（`python/sglang/srt/layers/quantization/kv_cache.py`） |
