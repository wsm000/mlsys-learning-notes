# SGLang 投机解码源码简报 · Task6 4.1 用

> 全部引用来自 **sgl-project/sglang@a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2**（2026-11-15T12:12:21Z）。
> 抽取快照：`_raw/x2.txt`（speculative/ 全部文件的符号表 + spec_registry 全文）、`_raw/x4.txt`（`fields/spec.py` 全文 + 枚举 + tree mask）、`_raw/x5.txt`（Req KV 字段 + accept 路径 + ngram）。
> 链接模板：`https://github.com/sgl-project/sglang/blob/a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2/<path>#L<a>-L<b>`

## 0. 直接回答 Lead 的三列硬事实

| 算法 | 草稿来源（draft source） | 验证方式（verify） | draft KV 处理 |
|---|---|---|---|
| **EAGLE / EAGLE3**（`--speculative-algorithm EAGLE` / `EAGLE3`） | 独立 EAGLE draft model（`--speculative-draft-model-path`），topk>1 时是**树状**候选 | target model 一次 forward 验证整棵树；tree attention mask | **有 draft KV**（`has_draft_kv()=True`，`spec_info.py:173-177`）；accept 后只把 accepted path 的 KV 搬到 target pool |
| **NEXTN（MTP）** | 不是独立枚举值，是 **CLI 别名**：`NEXTN` → `EAGLE`（`_RESERVED_ALIASES`，`spec_registry.py:180-183` + `spec_info.py:59-60`） | 同 EAGLE | 同 EAGLE |
| **FROZEN_KV_MTP** | MTP 变体（`FrozenKVMTPWorkerV2`），`is_eagle()` 也返回 True（`spec_info.py:101-108` 的 FIXME） | 同 EAGLE | 同 EAGLE |
| **STANDALONE** | **普通小 LLM**（`--speculative-draft-model-path`），chain（topk=1）风格 | EAGLE 的 verify 路径复用（`spec_info.py:170-171` 注释："STANDALONE inherits the EAGLE V2 worker's verify path, barrier included"） | 有 draft KV（各自独立 pool） |
| **NGRAM** | **无模型**：n-gram 缓存查表（SAM / trie，`--speculative-ngram-*`） | 同 EAGLE 的树验证，但树**只存在于 verify mask 里** | **没有 draft KV**（`has_draft_kv()` 对 NGRAM 返回 False，`spec_info.py:173-177`） |
| **DFLASH** | 独立 DFLASH draft checkpoint，**block/窗口**式（`--speculative-dflash-block-size` = num_draft_tokens 的别名） | 块验证（`--speculative-use-block-verification`），可对 draft 做 target verify（`supports_target_verify_for_draft()=True`） | **有**，且可单独指定 dtype（`--speculative-draft-kv-cache-dtype`，`spec.py:151-164`）；支持 per-request KV ring |
| **DSPARK** | 独立 draft，`gamma = --speculative-dspark-block-size`，verify 窗口 `gamma+1` | ragged verify（每请求验证长度不等）+ 代价表调度 | 有；`is_dflash_family()` 含 DSPARK |
| **UNO** | **target 模型的 LoRA adapter**（`--uno-lora-path`），不是独立模型 | EAGLE verify 路径；`UnoDraftInput.prepare_for_decode` 单独分支 | 有 |

> 上面「验证方式」与「draft source」两列的**逐行出处**在 §2 的注册表原文 + §4 的 tree mask 原文里；
> 官方文档里也有一张同样口径的表（Draft source / Separate draft model? / How to enable / Notes），可直接对照引用：
> `https://github.com/sgl-project/sglang/blob/a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2/docs/docs/advanced_features/speculative_decoding.mdx#L40-L120`（本 SHA 该文件 1216 行）

## 1. `--speculative-algorithm` 到底有没有 choices？（关键更正）

**没有 `choices=`**。它是 `Optional[str]`，帮助文本里列出 builtin 名字，运行时再解析：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/arg_groups/fields/spec.py:31-34
    speculative_algorithm: A[
        Optional[str],
        "Speculative algorithm. Builtins: EAGLE, EAGLE3, NEXTN, STANDALONE, NGRAM, DFLASH, DSPARK, UNO. Or any name registered via `SpeculativeAlgorithm.register`.",
    ] = None
```

解析逻辑在 `SpeculativeAlgorithm.from_string()`：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/spec_info.py:48-64
    @classmethod
    def from_string(
        cls, name: Optional[str]
    ) -> Union[SpeculativeAlgorithm, CustomSpecAlgo]:
        if name is None:
            return cls.NONE
        upper = name.upper()
        try:
            return cls[upper]
        except KeyError:
            pass
        if upper in _RESERVED_ALIASES:
            return cls.EAGLE
        spec = _get_registered_spec(upper)
        if spec is not None:
            return spec
        raise ValueError(f"Unknown speculative algorithm name: {name}")
```

`_RESERVED_ALIASES = frozenset({"NEXTN"})`（`spec_registry.py:183`），**NEXTN 不在枚举里，是 EAGLE 的别名**。

## 2. `SpeculativeAlgorithm` 枚举原文（9 个成员）+ worker 注册表

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/spec_info.py:31-46
class SpeculativeAlgorithm(Enum):
    """Builtin speculative decoding algorithms. Plugin-registered ones are
    ``CustomSpecAlgo`` instances; ``from_string`` returns either type, and
    both expose the same ``is_*()`` / ``create_worker`` interface so callers
    dispatch uniformly without isinstance checks.
    """

    DFLASH = auto()
    UNO = auto()
    DSPARK = auto()
    EAGLE = auto()
    EAGLE3 = auto()
    FROZEN_KV_MTP = auto()
    STANDALONE = auto()
    NGRAM = auto()
    NONE = auto()
```

**算法 → worker 类**（这就是「每个 worker 负责什么」的权威映射）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/spec_info.py:323-373（节选）
        if self.is_dflash():
            # V2 worker drives both overlap and non-overlap (scheduler runs it
            # synchronously when overlap is disabled), same as EAGLE.
            from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
            return DFlashWorkerV2
        if self.is_uno():
            from sglang.srt.speculative.uno_worker_v2 import UnoWorkerV2
            return UnoWorkerV2
        if self.is_dspark():
            from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
                DSparkWorkerV2,
            )
            return DSparkWorkerV2
        if self.is_frozen_kv_mtp():
            from sglang.srt.speculative.frozen_kv_mtp_worker_v2 import (
                FrozenKVMTPWorkerV2,
            )
            return FrozenKVMTPWorkerV2

        # EAGLE / EAGLE3 / STANDALONE / MULTI_LAYER always use the V2 worker,
        # even with overlap disabled (scheduler drives it synchronously).
        if self.is_eagle() and cfg.enable_multi_layer_eagle:
            from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
                MultiLayerEagleWorkerV2,
            )
            return MultiLayerEagleWorkerV2
        elif self.is_eagle():
            from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
            return EAGLEWorkerV2
        elif self.is_standalone():
            from sglang.srt.speculative.standalone_worker_v2 import StandaloneWorkerV2
            return StandaloneWorkerV2
        elif self.is_ngram():
            from sglang.srt.speculative.ngram_worker import NGRAMWorker
            return NGRAMWorker
```

注意 `is_eagle()` **把 FROZEN_KV_MTP 也算进来**（`spec_info.py:101-108`，注释是 `FIXME(kpham_sgl)`），
所以三个 EAGLE 家族成员共用 `EAGLEWorkerV2` 的骨架；`is_eagle3()` 单独存在只是为了特判 EAGLE-3。

`srt/speculative/` 目录**共 73 个文件**（本 SHA，见 `_raw` 里的树清单），其中对外有意义的 worker/工具：

| 文件 | 作用 |
|---|---|
| `spec_info.py` (540 行) | 枚举 + `SpecInput` 基类 + 谓词 |
| `spec_registry.py` (273 行) | 插件注册表（`register_algorithm` / `_REGISTRY`） |
| `base_spec_worker.py` (397 行) | `BaseSpecWorker` / `EagleDraftWorkerBase` 抽象基类 |
| `eagle_worker_v2.py` (2123 行) | `EAGLEWorkerV2` + `EagleDraftWorker`（EAGLE/EAGLE3/MTP 主实现） |
| `eagle_worker_common.py` (1109 行) | verify 与 accept 的公共流程（`run_eagle_verify`、`_finalize_accept_tree_path`） |
| `eagle_info.py` (477 行) | `EagleVerifyInput` / `EagleDraftInput` / `EagleDraftExtendInput` |
| `eagle_utils.py` (1389 行) | **tree mask 构造**（`build_tree_kernel_efficient`）+ verify 采样 |
| `spec_utils.py` (1450 行) | 公共 kernel：`move_accept_tokens_to_target_kvcache`、`traverse_tree`（语法约束）、`spec_prepare_for_decode` |
| `ngram_worker.py` (605 行) | `NGRAMWorker`（无 draft 模型） |
| `standalone_worker_v2.py` (207 行) | `StandaloneDraftWorker` / `StandaloneWorkerV2`（继承 EAGLE 的类） |
| `dflash_worker_v2.py` (3262 行) | `DFlashWorkerV2`（块验证 + draft KV ring） |
| `dspark_components/dspark_worker_v2.py` | `DSparkWorkerV2`（ragged verify） |
| `uno_worker_v2.py` | `UnoWorkerV2`（LoRA draft） |
| `*_cuda_graph_runner.py` | draft/verify 的专用图：`eagle_draft_cuda_graph_runner.py`(35 KB)、`eagle_draft_extend_cuda_graph_runner.py`、`frozen_kv_mtp_cuda_graph_runner.py`、`multi_layer_eagle_draft_extend_cuda_graph_runner.py`、`uno_cuda_graph_runner.py` |

## 3. 相关 CLI 参数（全部取自 `fields/spec.py`，含默认值）

| 参数 | 类型 / 默认值 | 原文行 |
|---|---|---|
| `--speculative-algorithm` | `Optional[str] = None`（无 choices） | 31-34 |
| `--speculative-draft-model-path`（别名 `--speculative-draft-model`） | `Optional[str] = None` | 36-42 |
| `--speculative-num-steps` | `Optional[int] = None` | 58-61 |
| `--speculative-eagle-topk` | `Optional[int] = None` | 62-65 |
| `--speculative-num-draft-tokens` | `Optional[int] = None` | 66-69 |
| `--speculative-accept-threshold-single` | `float = 1.0` | 109-112 |
| `--speculative-accept-threshold-acc` | `float = 1.0` | 113-116 |
| `--speculative-use-rejection-sampling` | `bool = False`（要求 topk=1） | 117-119 |
| `--speculative-use-block-verification` | `bool = False`（要求 topk=1；或 DFLASH/DSPARK 的采样 draft） | 120-124 |
| `--speculative-attention-mode` | `"prefill"` / `"decode"`，默认 `"prefill"` | 129-136 |
| `--speculative-draft-attention-backend` | `Optional[str] = None` | 137-143 |
| `--speculative-draft-kv-cache-dtype` | `choices=["auto","fp8_e5m2","fp8_e4m3","bf16","bfloat16"]`，默认跟随 `--kv-cache-dtype` | 151-164 |
| `--speculative-draft-window-size` / `--speculative-draft-sink-size` | `Optional[int] = None` | 178-195 |
| `--speculative-token-map`（FR-Spec 小词表） | `Optional[str] = None` | 125-128 |
| `--speculative-dflush-block-size` → 实为 `--speculative-dflash-block-size` | `Optional[int] = None`（= num_draft_tokens 的别名） | 70-73 |
| `--speculative-dspark-block-size` | `Optional[int] = None`（gamma，verify 窗口 gamma+1） | 78-81 |
| `--speculative-adaptive` / `--speculative-adaptive-config` | `bool=False` / `Optional[str]` | 258-265 |
| `--enable-multi-layer-eagle` | `bool = False` | 251-257 |
| `--speculative-ngram-{min,max}-bfs-breadth` | `1` / `10` | 273-280 |
| `--speculative-ngram-match-type` | `"BFS"` / `"PROB"`，默认 `BFS` | 281-284 |
| `--speculative-ngram-max-trie-depth` | `18` | 285-288 |
| `--speculative-ngram-capacity` | `10*1000*1000` | 289-292 |

关键默认值原文（可直接抄进笔记）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/arg_groups/fields/spec.py:109-124
    speculative_accept_threshold_single: A[
        float,
        "Accept a draft token if its probability in the target model is greater than this threshold.",
    ] = 1.0
    speculative_accept_threshold_acc: A[
        float,
        "The accept probability of a draft token is raised from its target probability p to min(1, p / threshold_acc).",
    ] = 1.0
    speculative_use_rejection_sampling: A[
        bool, "Use rejection sampling for speculative decoding (requires topk=1)."
    ] = False
    speculative_use_block_verification: A[
        bool,
        "Use block verification for EAGLE/EAGLE3/NEXTN (requires topk=1) or for "
        "sampled DFLASH/DSPARK drafts, on CUDA or ROCm.",
    ] = False
```

> ⚠️ `--speculative-num-steps` / `--speculative-eagle-topk` / `--speculative-num-draft-tokens` 三个**默认都是 `None`**，
> 实际值由各 worker 的 `handle_server_args` 兜底填（`spec_info.py:234` 有 `handle_server_args`，`eagle_worker_v2.py:1388` 的
> `EAGLEWorkerV2.__init__` 里再算）。**跑 benchmark 时不要假设默认值等于某个固定数**，启动日志里看实际生效值。

## 4. Token Tree + Tree Attention：tree mask 是怎么造出来的

### 4.1 主函数（GPU 内核 + 三种 mask 布局）

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/eagle_utils.py:194-197
def default_tree_mask_mode() -> TreeMaskMode:
    # The CPU verify attention kernel (intel_amx) consumes the qlen x qlen
    # QLEN_ONLY tree mask directly; FULL_MASK is for the GPU kernels.
    return TreeMaskMode.QLEN_ONLY if _is_cpu else TreeMaskMode.FULL_MASK
```

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/eagle_utils.py:200-296（节选）
def build_tree_kernel_efficient(
    bonus_tokens: torch.Tensor,
    parent_list: List[torch.Tensor],
    top_scores_index: torch.Tensor,
    draft_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_sum: int,
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    tree_mask_mode: TreeMaskMode = TreeMaskMode.FULL_MASK,
    tree_mask_buf: Optional[torch.Tensor] = None,
    fill_prefix_mask: bool = True,
):
    draft_tokens = torch.cat((bonus_tokens.unsqueeze(1), draft_tokens), dim=1).flatten()

    # seq_lens_sum == sum(seq_lens); seq_lens: sequence length without draft tokens
    bs = seq_lens.numel()
    device = seq_lens.device
    # e.g. for bs=1, tree_mask: num_draft_token, seq_lens_sum + num_draft_token (flattened)
    # where each row indicates the attending pattern of each draft token
    # if use_partial_packed_tree_mask is True, tree_mask: num_draft_token (flattened, packed)
    ...
    elif tree_mask_mode == TreeMaskMode.FULL_MASK:
        mask_shape = (
            seq_lens_sum * num_verify_tokens
            + num_verify_tokens * num_verify_tokens * bs,
        )
        # Same reasoning as the preallocated branch above.
        tree_mask = (
            torch.full(mask_shape, True, dtype=torch.bool, device=device)
            if fill_prefix_mask
            else torch.empty(mask_shape, dtype=torch.bool, device=device)
        )
    ...
    # position: where each token belongs to
    # e.g. if depth of each draft token is [0, 1, 1, 2] and the prompt length is 7
    # then, positions = [7, 8, 8, 9]
    positions = torch.empty((bs * num_verify_tokens,), device=device, dtype=torch.long)

    build_tree_kernel_efficient_func(
        parent_list, top_scores_index, seq_lens, tree_mask, positions,
        retrieve_index, retrieve_next_token, retrieve_next_sibling,
        topk, spec_steps, num_verify_tokens, tree_mask_mode,
    )
    return (
        tree_mask, positions, retrieve_index, retrieve_next_token,
        retrieve_next_sibling, draft_tokens,
    )
```

**mask 形状的公式**（笔记里可以直接写）：

$$\text{mask\_numel} = \underbrace{S_{\text{seqlen}}}_{\text{prefix 列}} \cdot N_{\text{verify}} + \underbrace{N_{\text{verify}}^2 \cdot B}_{\text{tree 块}}$$

其中 $S_{\text{seqlen}}=\sum_i \text{seq\_len}_i$，$N_{\text{verify}}$ = 每请求 verify token 数（= draft token 数 + 1 bonus），$B$ = batch size。
这就是 `eagle_utils.py:252-255` 与 `eagle_info.py:137-140` 里同一个表达式。

**三种 TreeMaskMode**：

| mode | 形状 | 用途（源码注释） |
|---|---|---|
| `FULL_MASK` | 展平 `seq_lens_sum*N + N*N*bs` 的 bool | GPU verify kernel（默认） |
| `QLEN_ONLY` | `N*bs*N` 全 True | CPU verify kernel（intel_amx）直接吃 qlen×qlen |
| `QLEN_ONLY_BITPACKING` | `N*bs` 个 uint8/16/32 打包位 | 位压缩版（`packed_dtypes`，`eagle_utils.py:243-250`） |

> `TreeMaskMode` 这个枚举的**定义文件我没定位到**（`grep -n 'class TreeMaskMode' eagle_utils.py` 命中 0，说明它是 import 进来的，
> 可能在 `sgl_kernel` 或 `spec_info`）。**未取到**，但三个成员的语义从 `eagle_utils.py:222-263` 的分支可以完全确定。

### 4.2 树 → 指针（`retrieve_*`）与「path 压缩」

树用三个同形状数组表示，全部由内核一次写完：

- `retrieve_index`：节点 → 该节点在 flatten 后的 slot 位置
- `retrieve_next_token`：节点 → 第一个子节点（`-1` 无）
- `retrieve_next_sibling`：节点 → 下一个兄弟（`-1` 无）

NGRAM 侧有一份**纯 host numpy 版**的等价实现，读它就懂树的编码方式：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/ngram_worker.py:54-79
def _derive_tree_links(
    mask: np.ndarray, bs: int, draft_token_num: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host-side (retrive_next_token, retrive_next_sibling), matching what
    reconstruct_indices_from_tree_mask produces on device.

    ``mask[b, i, j]`` marks node j as an ancestor of node i, so i's immediate parent
    is the largest such j < i, and both links follow from the parents alone.
    """
    tree = mask.reshape(bs, draft_token_num, draft_token_num)
    node_order = np.arange(draft_token_num)
    ancestors = tree & (node_order < node_order[:, None])
    parents = np.where(ancestors.any(-1), (ancestors * node_order).argmax(-1), -1)
```

**path 压缩**（tree drafting 后把接受的路径压到每请求块的最前面）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/eagle_worker_common.py:701-730
def _finalize_accept_tree_path(
    ...
    """Tree drafting (topk > 1): move the accepted path -- KV slots, predict,
    hidden_states -- to the contiguous front of each per-req block, which the
    downstream chain-layout code (draft-extend select_index, committed-KV reads)
    assumes. Returns compacted predict; mutates logits_output.hidden_states
    (moved only when present)."""
    move_accept_tokens_to_target_kvcache(
        batch, accept_index, accept_lens - 1, token_to_kv_pool_allocator
    )
    predict = _compact_accept_to_front(
        predict, accept_index, bs, num_draft_tokens=num_draft_tokens
    )
```

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/eagle_worker_common.py:740-753
    """Gather the accepted tree path to the front of each per-req block.

    ``x`` is node-indexed over the whole tree (``[bs * num_draft_tokens, ...]``),
    ``accept_index`` is ``[bs, spec_steps + 1]`` global node indices (-1 padded).
    Padded entries clamp to node 0 but land past accept_lens (never read);
    trailing unaccepted slots stay and are freed as overshoot.
    """
    nd = num_draft_tokens
    s1 = accept_index.shape[1]  # spec_steps + 1
    safe = accept_index.to(torch.int64).clamp(min=0).reshape(-1)
    gathered = x[safe]
    out = x.clone()
    out.view(bs, nd, *x.shape[1:])[:, :s1] = gathered.view(bs, s1, *x.shape[1:])
    return out
```

### 4.3 verify 的 attention 参数（树 attention 的实际入参）

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/eagle_info.py:102-140（节选）
        """CSR verify args. ``paged_kernel_lens`` excludes the verify tokens and
        is widened here; the `RunnerIds` packs the read ids straight into
        ``kv_indices``. Under a ``window`` read, the mask carries the window."""
        qo_indptr = torch.arange(
            0,
            (1 + batch_size) * self.draft_token_num,
            step=self.draft_token_num,
            dtype=torch.int32,
            device=device,
        )
        ...
        paged_kernel_lens = paged_kernel_lens + self.draft_token_num
        ...
        mask_numel = (
            paged_kernel_lens_sum * self.draft_token_num
            + (self.draft_token_num**2) * batch_size
        )
        if self.custom_mask.numel() < mask_numel:
            # FIXME(attn): temporary fix for custom mask padding with cuda graph
            self.custom_mask = torch.cat([...])
```

要点：

- verify 被组织成**定长 CSR**：每请求固定 `draft_token_num` 行（`qo_indptr` 步长恒定）→ 所以它天然适合 CUDA Graph（呼应 `cudagraph-decode.md` 的 `ForwardMode.TARGET_VERIFY`）。
- `custom_mask` 就是 4.1 造的 `tree_mask`；**开 CUDA Graph 时 mask 必须 padding 到 `mask_numel`**（上面那条 `FIXME(attn)` 注释）。

## 5. 与 RadixAttention 的交互：draft KV 怎么丢弃 / 回滚

**核心机制：`kv_allocated_len` 与 `kv_committed_len` 分离。**

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/managers/schedule_batch.py:263-270
    # The request's own KV is [cache_protected_len, kv_allocated_len). Only the
    # methods below write the lengths.
    cache_protected_len: int = 0  # Tree cache owns [0, here) (matched or inserted)
    # This request already inserted [0, here) into the tree; later inserts count
    # a hit only on the nodes past it, so a request counts each node once.
    cache_inserted_len: int = 0
    kv_committed_len: int = 0  # KV content committed up to here, <= kv_allocated_len
    kv_allocated_len: int = 0
```

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/managers/schedule_batch.py:349-371
    def allocate_decode(self, num_tokens: int) -> None:
        """A decode step holds num_tokens more slots and commits them at
        allocation, before the step runs."""
        self.kv_allocated_len += num_tokens
        self.kv_committed_len += num_tokens

    def allocate_spec_decode(self, end: int) -> None:
        """A speculative step holds at least [0, end) and commits nothing; a
        reservation an earlier step left past end stays."""
        self.kv_allocated_len = max(self.kv_allocated_len, end)
    ...
    def commit_decode(self, num_tokens: int) -> None:
        """num_tokens more decode tokens (a verify's accepted run) are committed."""
        self.kv_committed_len += num_tokens
```

这就是「投机解码的 KV 为什么能白算又不出错」的答案：

| 阶段 | 调用 | 效果 |
|---|---|---|
| 正常 decode（1 token） | `allocate_decode(1)` | allocated +1，committed +1（立刻可用） |
| 投机 decode（draft 树，N 个候选） | `allocate_spec_decode(end)` | **只扩 allocated，不 commit** → 树的 KV 写入这些 slot，但 radix/前缀缓存不承认它们 |
| verify 后 | `commit_decode(num_correct_drafts + 1)` | 只把 **accepted 链长**（含 bonus）计入 committed |
| 跨请求复用 | `cache_protected_len` / `protect_prefix()` | radix tree 只保护前缀，剩下的 slot 仍归请求 |

**把 accepted 的 KV 搬到 target pool 的正确位置**（tree 布局 → 连续 chain 布局）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/spec_utils.py:1010-1061（节选）
def move_accept_tokens_to_target_kvcache(
    batch: ScheduleBatch,
    accept_index: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
):
    """
    Move accepted tokens (drafts + bonus) to the target KV cache.
    ...
        accept_index: The index of the accepted tokens (incl. bonus).
        num_correct_drafts: Per-req count of correct drafts (excludes bonus);
            seq_lens is advanced by ``num_correct_drafts + 1`` to cover the bonus slot.
    """
    ...
    # The targets lead each request's verify window. Read them from that window,
    # not req_to_token: after verify's read-done the scheduler may hand a finished
    # request's row to a new request.
    fill_front_out_cache_loc_func(num_correct_drafts + 1, batch.out_cache_loc, tgt_cache_loc)
    fill_accept_out_cache_loc_func(accept_index, batch.out_cache_loc, accept_out_cache_loc, size)
    token_to_kv_pool_allocator.get_kvcache().move_kv_cache(
        tgt_cache_loc, accept_out_cache_loc
    )
```

**每请求的统计字段**（Task6 要报的「接受长度 / 命中率」直接对应这些）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/managers/schedule_batch.py:760-773
        # Per-request count of verification forward passes.
        self.spec_verify_ct = 0

        # Per-request count of accepted draft tokens (excludes the bonus token).
        self.spec_num_correct_drafts = 0
        ...
        # Acceptance histogram for speculative decoding.
        # List index = number of accepted tokens in a step, List value = count of steps with that many accepted tokens.
        # Example: histogram[0] = 5 means 5 steps with 0 accepted tokens, histogram[3] = 10 means 3.
        self.spec_correct_drafts_histogram: List[int] = []
```

注意 **`spec_verify_ct` 是「verify forward 的次数」而不是接受数**；平均接受长度 = `(总 accepted drafts + spec_verify_ct) / spec_verify_ct`
（+1 是 bonus token）。Task6 写公平对照时要写清楚分子分母怎么取。

**NGRAM 的特殊性**（没有 draft KV，树只存在于 mask 里）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/spec_info.py:173-177
    def has_draft_kv(self) -> bool:
        """Whether the draft phase writes KV chains. NGRAM does not (its tree
        lives only in the verify mask), so per-decode KV sizing needs no
        per-topk page rounding; see get_alloc_len_per_decode."""
        return not self.is_ngram()
```

## 6. 官方文档（可直接引用）

- 文档页：**Speculative Decoding** — `https://docs.sglang.ai/advanced_features/speculative_decoding.html`
  源码：`docs/docs/advanced_features/speculative_decoding.mdx`（本 SHA 1216 行）
- 关键原文（`docs .../speculative_decoding.mdx:6`）：
  > "SGLang provides several speculative decoding options, including EAGLE-2/EAGLE-3, MTP, UNO, DFLASH, classic draft-model decoding, and an NGRAM-based variant. Our implementation aims to maximize speed and efficiency and is considered to be among the fastest in open-source LLM engines."
- Quick guidance 原文（:30-38，可直接当「怎么选」的官方说法）：
  > - **Best speed/quality (recommended)**: Use **EAGLE-3** with `--speculative-algorithm EAGLE3`.
  > - **Strong default / broad compatibility**: Use **EAGLE-2** with `--speculative-algorithm EAGLE`.
  > - **Model is MTP-enabled**: Use **MTP via speculative decoding** (often with small `speculative_num_steps/topk/num_draft_tokens`...)
  > - **No extra model available**: Use **NGRAM** (`--speculative-algorithm NGRAM`, CUDA-only).
- 文档里的 Method comparison 表（:40-120）逐行给了 Draft source / Separate draft model? / How to enable / Notes，可与我 §0 的表交叉核对。
- 另有 `docs/docs/advanced_features/adaptive_speculative_decoding.mdx`（自适应 num_steps）。

## 7. 对 Task6 4.1 实验的直接可操作结论

1. **能在 RTX 4090 D 单卡上跑的最小组合**：`--speculative-algorithm NGRAM`（不需要 draft 模型，CUDA-only）
   或 `STANDALONE` + 一个同 tokenizer 的小 draft 模型。EAGLE/EAGLE3 需要**匹配的 EAGLE draft checkpoint**（Qwen3-0.6B 没有现成的），
   4090 D 上也不该为了打卡去训一个。
2. **不引入 draft 模型就无法验证「树」**：NGRAM 也造树（`_derive_tree_links`），所以 NGRAM 是被低估的验证路径——
   它能验证 tree mask / accept 路径 / KV 回滚，只是 draft 来源换成 n-gram 匹配。
3. **投机 + CUDA Graph 的耦合是硬的**：verify 的 `num_tokens_per_req` 必须等于捕获宽度，否则掉回 eager
   （`decode_cuda_graph_runner.py:983-989`，见 `cudagraph-decode.md` §6）。**改 `--speculative-num-steps/topk/num-draft-tokens` 必须重启 server**。

## 8. 未取到 / 待补

| 点 | 状态 | 已尝试 |
|---|---|---|
| `TreeMaskMode` 枚举定义位置 | **未取到** | `grep 'class TreeMaskMode'` 在 `eagle_utils.py` 命中 0；未遍历 73 个文件逐个抓 |
| `--speculative-num-steps` 等 None 的实际兜底值 | **未取到具体数字** | 需读 `handle_server_args`(`spec_info.py:234`) / `EAGLEWorkerV2.__init__`(`eagle_worker_v2.py:1388`) 全文；本次只取符号表 |
| `build_tree_kernel_efficient_func` 的 CUDA 实现 | 未取 | 在 `sgl_kernel`（C++/CUDA），未抓 |
| EAGLE-3 的 `LlamaForCausalLMEagle3` 模型侧实现 | 未取 | 需抓 `python/sglang/srt/models/llama_eagle3.py` |
