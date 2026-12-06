# SGLang Attention Backend 与 CUDA Graph 耦合 · Task5 2.5 / Task6 4.4 用

> 全部引用来自 **sgl-project/sglang@a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2**（2026-11-15T12:12:21Z）。

## 0. 结论速览

1. **backend 不是 `if/elif` 硬编码，而是 `@register_attention_backend(name)` 注册表**（`layers/attention/attention_registry.py:45-52`），
   `ATTENTION_BACKENDS = {}` 是全局 dict，每个 backend 用一个装饰器工厂函数登记。
2. **CLI 的 choices 有 24 项**（`arg_groups/choices.py:81-112`），另有 **draft 专用子集 7 项**（`DRAFT_ATTENTION_BACKEND_CHOICES`，116-124）与
   `DETERMINISTIC_ATTENTION_BACKEND_CHOICES`（128-135）。
3. **prefill / decode 可以分开指定**：`--prefill-attention-backend` / `--decode-attention-backend`；
   只给一个时，另一个阶段继承 `--attention-backend`（官方文档原文，见 §3）。
4. **CUDA Graph 与 backend 的契约是 3 个函数**（官方文档原文 + 代码）：
   `init_cuda_graph_state`（一次）/ `init_forward_metadata_capture_cuda_graph`（capture 前）/
   `init_forward_metadata_replay_cuda_graph`（replay 前，**在关键路径上，必须快**）。
5. `--attention-backend` 不给值时，SGLang 会**按硬件 + 模型架构自动选**最合适的 backend（官方文档原文，:12）。

## 1. 注册表机制（原文）

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/layers/attention/attention_registry.py:45-52
ATTENTION_BACKENDS = {}
OOT_LINEAR_ATTENTION_BACKENDS = {}
HYBRID_GDN_SM100_BACKENDS = {"triton", "trtllm_mha", "fa4", "flashinfer"}

def register_attention_backend(name):
    ...
    ATTENTION_BACKENDS[name] = fn
```

已注册的工厂（本 SHA，按行号）：

| 名字 | 工厂函数 | 行 |
|---|---|---|
| `flashinfer` | `create_flashinfer_backend` | 80-81 |
| `llada2_cfg_flashinfer` | `create_llada2_cfg_flashinfer_backend` | 105-106 |
| `trtllm_mla` | `create_trtllm_mla_backend` | 119-120 |
| `cutedsl_mla` | `create_cutedsl_mla_backend` | 143-144 |
| `aiter` | `create_aiter_backend` | 152-153 |
| `wave` | `create_wave_backend` | 159-160 |
| `ascend` | `create_ascend_backend` | 166-167 |
| `dsa` | `create_dsa_backend` | 175-176 |
| `qsa` | `create_qsa_backend` | 189-190 |
| `nsa`（= `dsa` 的 deprecated 别名） | `_create_nsa_compat` | 198-199 |
| `dsv4` | `create_dsv4_backend` | 209-210 |
| `ernie55` | `create_ernie55_backend` | 243-244 |
| `triton` | `create_triton_backend` | 250-251 |
| `unlimited_ocr_v2` | `create_unlimited_ocr_v2_backend` | 261-262 |
| `torch_native` | `create_torch_native_backend` | 271-272 |
| `flex_attention` | `create_flex_attention_backend` | 278-279 |

## 2. `--attention-backend` 的全部 choices（原文）

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/arg_groups/choices.py:81-112
ATTENTION_BACKEND_CHOICES = [
    # Common
    "triton",
    "torch_native",
    "flex_attention",
    "dsa",
    "nsa",  # Deprecated alias for "dsa"
    "qsa",
    "unlimited_ocr_v2",
    "dsv4",
    "ernie55",
    # NVIDIA specific
    "fa3",
    "fa4",
    "flashinfer",
    "llada2_cfg_flashinfer",
    "flashmla",
    "trtllm_mla",
    "cutedsl_mla",
    "tokenspeed_mla",  # Deprecated alias for "cutedsl_mla"
    "trtllm_mha",
    "hpc_ops",  # HPC-Ops (https://github.com/Tencent/hpc-ops), Hopper (SM90) only, requires --page-size 64
    "minicpm_flashattn",
    "minicpm_flashinfer",
    # AMD specific
    "aiter",
    "wave",
    # Other platforms
    "intel_amx",
    "ascend",
    "intel_xpu",
]
```

**数一下 = 24 项**（含 2 个 deprecated 别名 `nsa`、`tokenspeed_mla`）。

draft（投机解码草稿）专用子集：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/arg_groups/choices.py:114-124
# trtllm_mha is valid for decode-only dense-MQA drafts. DFLASH rejects it
# earlier when its per-layer attention requirements are not met.
DRAFT_ATTENTION_BACKEND_CHOICES = [
    "flashinfer",
    "fa3",
    "fa4",
    "triton",
    "ascend",
    "trtllm_mha",
    "intel_xpu",
]

DFLASH_MLA_ONLY_DRAFT_BACKENDS = ("cutedsl_mla", "trtllm_mla")
```

> 对 **4090 D（SM89）** 直接可用的子集（Ada 架构）：`triton` / `torch_native` / `flex_attention` /
> `flashinfer` / `fa3`(需 FA3 支持，Ada 通常不行，实际会回退) / `trtllm_mha`(视版本)；
> `fa4`（Blackwell）、`flashmla`/`hpc_ops`（SM90+）、`dsv4`/`dsa`/`qsa`（DeepSeek 专用）基本用不上。
> **写笔记时不要写"我们测了 fa4"之类**。

## 3. prefill / decode 分离（原文 + 官方文档）

- 参数：`--prefill-attention-backend`、`--decode-attention-backend`、`--attention-backend`。
- 官方文档原文（`docs/docs/advanced_features/attention_backend.mdx:537`）：
  > "If you set only one of `--prefill-attention-backend` or `--decode-attention-backend`, the unspecified phase inherits `--attention-backend`."
- 文档 `:543`：
  > "If the `--attention-backend` argument is not specified, SGLang automatically selects the best backend based on the hardware (CUDA) and model architecture."
- 文档 `:305`（分离的典型动机）：
  > "For the KV4 FA4 scenario, FA4 requires using a different --decode-attention-backend to run. Except for trtllm_mha being incompatible with FA4, all other decode backends b..."
- 文档 `:390`（另一个例子，Blackwell SM120）：`trtllm_mha` 只支持作为 `--decode-attention-backend`。

**为什么 decode 侧更容易分化**：decode 的 shape 是 (bs, 1, heads, dim)，走的是 paged-KV + 长上下文读取，
和 prefill 的 (tokens, heads, dim) 完全是两类 kernel；所以 SGLang 允许两阶段用不同 backend，
这也解释了 `--speculative-attention-mode prefill|decode`（`fields/spec.py:129-136`）为什么存在——
**verify 用哪一套 attention kernel，是一个独立的开关**。

## 4. ⭐ CUDA Graph 与 attention backend 的契约（官方文档原文）

```
ref: sgl-project/sglang@a51b0e2 docs/docs/advanced_features/attention_backend.mdx:732-752

1. Run without cuda graph. Support the two forward functions
    - forward_extend
        - Will be used for prefill, prefill with KV cache, and target verification
        - It will be called once per layer
    - forward_decode
        - Will be used for normal decode, and draft decode
        - It will be called once per layer
    - init_forward_metadata
        - Initialize the class and common metadata shared by all layers
        - Call the plan function for optimizations like split_kv
        - It will be called once per forward
2. Run with cuda graph. It has two phases (capture and replay) and you need to implement three functions
    - init_cuda_graph_state
        - It will be called once during life time
        - Create all common shared buffers
    - init_forward_metadata_capture_cuda_graph
        - It will be called before capturing a cuda graph
        - It is similar to init_forward_metadata but write the medatada to some pre-defined buffers
    - init_forward_metadata_replay_cuda_graph
        - It will be called before replaying a cuda graph
        - This function is in the critical path and needs to be fast
```

链接：`https://github.com/sgl-project/sglang/blob/a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2/docs/docs/advanced_features/attention_backend.mdx#L732-L752`

同一份文档 `:533` 还给了一个具体 backend 的捕获策略原文：
> "- CUDA Graph: the decode backend is always captured; the prefill backend is captured only when `--speculative-attention-mode prefill`."

**三个函数在代码里的调用点**（Task6 4.4 要讲的"耦合深度"）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:487
        self.attn_backend.init_cuda_graph_state(self.max_bs, self.max_num_token)
```

→ 一次性按 `(max_bs, max_num_token)` 分配所有 bs 共用的 metadata 缓冲；
capture / replay 时再分别调 `init_forward_metadata_capture_cuda_graph` /
`init_forward_metadata_replay_cuda_graph`（replay 那次在每个 step 的关键路径上）。

再叠加一层复杂度的，是 runner 侧的 **attention variant**（同一个 bs 因 metadata 不同要抓多张图）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:282-285
    # The attention variants, captured at attention_variant_sizes (None: every batch
    # size); class defaults, since runners built without __init__ set neither
    attention_graph_variants: Optional[AttentionGraphVariants] = None
    attention_variant_sizes: Optional[frozenset[int]] = None
```

## 5. 与量化的交叉（Task5 2.5 的连接点）

- **fp8 KV 的 fused descale 是逐 backend 的能力**：官方 `quantized_kv_cache.mdx:13` 明说
  "Not all attention backends support quantized KV cache. Refer to Attention Backend for which backends support it."
- 已知的具体不兼容例子（同一份 attention_backend 文档）：
  - `:496-497`（AMD aiter 路径）：`use --kv-cache-dtype fp8_e4m3`: "batched decode currently returns incorrect output under fp8 KV on this path (a pre-existing aiter fp8-decode issue)"
  - `:305`：trtllm_mha 与 fa4 不兼容，KV4 FA4 场景必须换 decode backend
- 因此 **Task5 2.5「attention backend 优化」和 2.3「KV 量化」不是两件事**：
  换 backend 会改变「KV 量化是提速还是掉速」，两者必须同一张表里测。

## 6. 未取到 / 待补

| 点 | 状态 | 已尝试 |
|---|---|---|
| `--attention-backend` 字段定义行与默认值 | **未取到** | 字段在 `arg_groups/attention_hook.py`（未下载）；choices 已由 `choices.py:81-112` 确认 |
| `BaseAttnBackend` 基类的方法签名原文 | 未抓 | 树里有 `layers/attention/base_attn_backend.py`（未下载） |
| 各 backend 的 `init_cuda_graph_state` 实现差异 | 未抓 | `flashinfer_backend.py`(128 KB)/`flashattention_backend.py`(169 KB)/`trtllm_mha_backend.py`(100 KB) 已下载未细读 |
| "哪些 backend 支持量化 KV" 的完整矩阵 | **未取到** | 文档指向 `attention_backend` 页，但该页是按 backend 分节叙述，没有汇总表；需逐节读 753 行 |
