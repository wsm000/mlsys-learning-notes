# SGLang CUDA Graph（Decode 专用）源码简报 · Task6 2.4 / 4.2 用

> 全部引用来自 **sgl-project/sglang@a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2**（2026-11-15T12:12:21Z）。
> 行号由 `grep -n` / `sed -n` 在该 SHA 的实际文件上生成，抽取快照见 `_raw/x1.txt`、`x3.txt`、`x6.txt`、`x8.txt`、`x9.txt`。
> 链接模板：`https://github.com/sgl-project/sglang/blob/a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2/<path>#L<a>-L<b>`

## 0. 六条硬结论（先给答案）

1. **本 SHA 里没有 `model_executor/cuda_graph_runner.py`**。decode / prefill 拆成两个 runner：
   `model_executor/runner/decode_cuda_graph_runner.py`（2267 行，`class DecodeCudaGraphRunner`）与
   `model_executor/runner/prefill_cuda_graph_runner.py`（独立文件），公共基类 `runner/base_cuda_graph_runner.py`。
2. **`ForwardMode` 只有 8 个取值，没有 `TC_PIECEWISE`**；`TC_PIECEWISE` 是 **CUDA-graph backend 名**，而它在本 SHA 已被**从允许列表删除**（解析即报错）。
3. `--cuda-graph-max-bs` 已拆成 `--cuda-graph-max-bs-decode` / `--cuda-graph-max-bs-prefill`，**两者默认值都是 `None`**（= 不显式给上限，由 bs 列表生成函数决定）。
4. capture bs 列表由 **两个生成函数**产出（`generate_decode_cuda_graph_batch_sizes` / `generate_prefill_cuda_graph_batch_sizes`），再过一道
   `get_batch_sizes_to_capture()` 做 TP/CP 对齐与 `max_running_requests` 截断。
5. Decode graph 的**静态输入输出缓冲**由三部分组成：runner 自己的 `self.buffers`（类型 `DecodeInputBuffers`）、
   `graph_shared_output`（logits 等输出，跨 graph 复用）、以及 attention backend 在 `init_cuda_graph_state(max_bs, max_num_token)` 里分配的 metadata buffer。
6. **prefill 默认不再是 piecewise，而是 `breakable`**；`full`（整段 forward 一张图）对 prefill 仍标 experimental，只在显式指定时启用。

## 1. 代码结构（相对旧版的最大变化）

| 角色 | 文件（该 SHA） |
|---|---|
| 抽象基类 / capture bs 过滤 | `python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py` (208 行) |
| Decode 图 | `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` (2267 行) |
| Prefill 图 | `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` |
| 后端插件（full / tc_piecewise / breakable） | `python/sglang/srt/model_executor/runner_backend/{full,tc_piecewise,breakable}_cuda_graph_backend.py` |
| 配置数据类 | `python/sglang/srt/model_executor/cuda_graph_config.py` (284 行) |
| CLI 参数 | `python/sglang/srt/arg_groups/fields/exec_.py`（`class ExecGraph`）+ `arg_groups/cuda_graph_hook.py` |
| 装配入口 | `python/sglang/srt/model_executor/model_runner_components/cuda_graph_setup.py` (857 行) |

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py:131-135
class BaseCudaGraphRunner(BaseRunner):
    """Abstract base for phase-specific cuda-graph runners.

    A subclass (DecodeCudaGraphRunner / PrefillCudaGraphRunner) owns one
    phase and plugs in a BaseGraphBackend that handles the
```

## 2. `ForwardMode` 枚举原文（Task6 4.2 直接抄这张表）

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/forward_mode.py:20-41
class ForwardMode(IntEnum):
    # Extend a sequence. The KV cache of the beginning part of the sequence is already computed (e.g., system prompt).
    # It is also called "prefill" in common terminology.
    EXTEND = auto()
    # Decode one token.
    DECODE = auto()
    # Contains both EXTEND and DECODE when doing chunked prefill.
    MIXED = auto()
    # No sequence to forward. For data parallel attention, some workers will be IDLE if no sequence are allocated.
    IDLE = auto()

    # Used in speculative decoding: verify a batch in the target model.
    TARGET_VERIFY = auto()
    # Used in speculative decoding: extend a batch in the draft model.
    DRAFT_EXTEND_V2 = auto()

    # Used in disaggregated decode worker
    # Represent a batch of requests having their KV cache ready to start decoding
    PREBUILT = auto()

    # Used in dLLM
    DLLM_EXTEND = auto()
```

**哪些 mode 允许走 CUDA graph**——这是全仓库唯一的判据函数：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/forward_mode.py:92-104
    def is_cuda_graph(self):
        return (
            self == ForwardMode.DECODE
            or self == ForwardMode.TARGET_VERIFY
            or self == ForwardMode.IDLE
            or self == ForwardMode.DLLM_EXTEND
        )

    def is_cpu_graph(self):
        return self == ForwardMode.DECODE

    def is_extend_without_speculative(self):
        return self.is_extend() and not self.is_target_verify()
```

要点（3 条，写笔记时可直接引用）：

- **`EXTEND` / `MIXED` 不在 `is_cuda_graph()` 里**：普通 prefill 走的是 prefill runner 的另一套 shape 键（token 桶），不是这里列的 4 个 mode。
- **`TARGET_VERIFY` 在列**：投机解码的 verify 因为「每请求固定 `num_draft_tokens` 宽」而被当成定长 extend，可以整体进图（`spec_registry.py:154-162` 的 FIXME 注释说得很直白："Target verify is essentially a fixed sequence length prefill/extend with full cuda graph support"）。
- **`DRAFT_EXTEND_V2` 不在列**：draft 模型的 extend 用**它自己的** `eagle_draft_extend_cuda_graph_runner.py` / `eagle_draft_cuda_graph_runner.py`，不走 target 这套。

> 更正一个常见误解：**没有 `ForwardMode.TC_PIECEWISE`**。旧笔记若写 "ForwardMode.TC_PIECEWISE" 是错的；
> `tc_piecewise` 只作为 `Backend` 的字符串常量存在，且本 SHA 已废弃（下节）。

## 3. CUDA-graph 后端三选一：`full` / `breakable` / `disabled`（`tc_piecewise` 已删）

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/cuda_graph_config.py:32-48
class Phase:
    """The two phases of model forward."""

    DECODE = "decode"
    PREFILL = "prefill"
    ALL = (DECODE, PREFILL)


class Backend:
    """CUDA graph capture backends a phase can use."""

    # Temporary internal name while unreachable legacy branches are removed.
    TC_PIECEWISE = "tc_piecewise"
    FULL = "full"
    BREAKABLE = "breakable"
    DISABLED = "disabled"
    ALL = (FULL, BREAKABLE, DISABLED)
```

注意 `Backend.ALL` 里 **没有 `TC_PIECEWISE`**（那是它自己的注释说的 "Temporary internal name while unreachable legacy branches are removed"）。
用户显式传 `tc_piecewise` 会被直接拒绝：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/cuda_graph_config.py:237-243
def parse_cuda_graph_backend_arg(raw: str) -> str:
    """Reject the retired backend before argparse checks supported choices."""
    if raw == "tc_piecewise":
        raise argparse.ArgumentTypeError(
            "tc_piecewise was removed; select breakable, full, or disabled"
        )
    return raw
```

同一句话在 `CudaGraphConfig.from_dict()` 里出现第二次（`cuda_graph_config.py:183-188`）：
`if phase_settings.get("backend") == "tc_piecewise": raise ValueError("tc_piecewise was removed; select breakable, full, or disabled")`。
（`tc_piecewise_cuda_graph_backend.py` 这个**文件仍然存在**（275 行，`class TcPiecewiseCudaGraphBackend`，`cuda_graph_config.py:14-21` 自述 torch.compile 驱动的分段捕获），
`decode_cuda_graph_runner.py:22` 的 docstring 还写着 "- "tc_piecewise" — not implemented for decode; logs a one-shot warning"。
**结论：文件是遗留代码，用户路径不可达**——Task6 写"我们用不上 piecewise"时要引用 `cuda_graph_config.py:239-242` 这个报错，而不是引用那个文件本身。）

**prefill 默认后端 = breakable**：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/cuda_graph_config.py:119-123
def default_prefill_backend() -> str:
    """Enable BCG by default on CUDA; other platforms remain opt-in."""
    from sglang.srt.utils import is_cuda

    return Backend.BREAKABLE if is_cuda() else Backend.DISABLED
```

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/cuda_graph_config.py:145-154
@dataclass
class CudaGraphConfig:
    """Top-level CUDA graph config: one PhaseConfig per phase."""

    decode: PhaseConfig = field(
        default_factory=lambda: PhaseConfig(backend=Backend.FULL)
    )
    prefill: PhaseConfig = field(
        default_factory=lambda: PhaseConfig(backend=default_prefill_backend())
    )
```

即：**decode 默认 full（一张整图），prefill 默认 breakable（分段图，CUDA 上）**。
prefill 用 `full` 会被警告为 experimental：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/arg_groups/cuda_graph_hook.py:437-441
    if cfg.cuda_graph_config.prefill.backend == Backend.FULL:
        logger.warning(
            "cuda_graph_config[prefill].backend='full' is experimental. "
            "Use breakable for production workloads."
        )
```

以及 PP>1 时 breakable prefill 会被关掉（`cuda_graph_hook.py:150-161`，条件行原文
`if cfg.pp_size > 1 and cfg.cuda_graph_config.prefill.backend == Backend.BREAKABLE:`，
随后 `with_phase(..., Phase.PREFILL, backend=Backend.DISABLED)`，并提示
`"parallelism. Set --cuda-graph-backend-prefill=breakable to opt in."`）。

## 4. CLI 参数与默认值（原文，Task6 4.2 用）

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/arg_groups/fields/exec_.py:697-715
    cuda_graph_max_bs_decode: A[
        Optional[int], "Maximum batch size captured for the decode cuda graph."
    ] = None
    cuda_graph_max_bs_prefill: A[
        Optional[int], "Maximum batch size captured for the prefill cuda graph."
    ] = None
    cuda_graph_max_seq_len_prefill: A[
        Optional[int],
        "Longest sequence a prefill cuda graph replay admits; longer batches "
        "run eager prefill. Folds into cuda_graph_config[prefill].max_seq_len.",
    ] = None
    cuda_graph_bs_decode: A[
        Optional[List[int]],
        "Explicit list of batch sizes to capture for the decode cuda graph.",
    ] = None
    cuda_graph_bs_prefill: A[
        Optional[List[int]],
        "Explicit list of batch sizes to capture for the prefill cuda graph.",
    ] = None
```

| CLI flag（实际拼写） | 本 SHA 默认值 | 原文位置 |
|---|---|---|
| `--cuda-graph-max-bs-decode` | `None`（不设上限，由生成函数决定） | `fields/exec_.py:697-699` |
| `--cuda-graph-max-bs-prefill` | `None`（DeepEP 分支里取 `max_bs or 2048`，注释 "2048 = documented prefill default"） | `fields/exec_.py:700-702`；`cuda_graph_hook.py:326-327` |
| `--cuda-graph-bs-decode` | `None` → 走生成函数 | `fields/exec_.py:708-711` |
| `--cuda-graph-bs-prefill` | `None` → 走生成函数 | `fields/exec_.py:712-715` |
| `--cuda-graph-backend-decode` | `None` → 解析成 `full` | `fields/exec_.py:681-688` |
| `--cuda-graph-backend-prefill` | `None` → 解析成 `breakable`（CUDA） | `fields/exec_.py:689-696` |
| `--disable-decode-cuda-graph` / `--disable-prefill-cuda-graph` | `False` | `fields/exec_.py:730-737` |
| `--disable-cuda-graph` | **deprecated 但仍可用**：`DeprecatedStoreTrueAction` → `--cuda-graph-backend-{decode,prefill}=disabled` | `server_args.py:416-424` |
| `--disable-cuda-graph-padding` | `False`（开了就为**每个** bs 1..max 各抓一张图） | `fields/exec_.py:739-742` |
| `--enable-profile-cuda-graph` | `False` | `fields/exec_.py:743-746` |
| `--cuda-graph-config` | `None`（JSON，优先级最高） | `fields/exec_.py:674-680` |

参数优先级（从低到高）在 `cuda_graph_hook.py:41-101` 里写得非常清楚：
defaults → 旧全局旗标 `disable_cuda_graph` → 每阶段布尔开关 → `--cuda-graph-{backend,max-bs,bs}-<phase>` → `--cuda-graph-config` JSON。
（原文 55-57 行：`if cfg.disable_cuda_graph: _set(Phase.DECODE, "backend", Backend.DISABLED); _set(Phase.PREFILL, "backend", Backend.DISABLED)`；
89 行注释 `# ---- Explicit JSON config (highest precedence) ----`。）

## 5. capture bs 列表怎么生成（Lead 明确要的两段原文）

### 5.1 decode 侧生成函数

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/arg_groups/cuda_graph_hook.py:534-566
def generate_decode_cuda_graph_batch_sizes(server_args: Any, max_bs: int):
    """
    Generate the list of batch sizes for CUDA graph capture based on max_bs.
    This integrates the logic from cuda_graph_runner.py.
    """
    cfg = resolving_view(server_args)
    # Handle disable_cuda_graph_padding as the first condition for both spec and non-spec
    if cfg.disable_cuda_graph_padding:
        capture_bs = list(range(1, max_bs + 1))
    elif cfg.speculative_algorithm is None:
        # Normal case:
        capture_bs = (
            [1, 2, 4, 8, 12]
            + list(range(16, 257, 8))
            + list(range(272, 512, 16))
            + list(range(512, max_bs + 1, 32))
        )
    else:
        # Spec decoding case: less padding for smaller batch sizes
        capture_bs = (
            list(range(1, 9, 1))
            + list(range(10, 33, 2))
            + list(range(40, 65, 4))
            + list(range(72, 257, 8))
            + list(range(272, max_bs + 1, 16))
        )

    capture_bs = [bs for bs in capture_bs if bs <= max_bs]

    if max_bs not in capture_bs:
        capture_bs.append(max_bs)

    return capture_bs
```

三个分支的差别（直接可写成笔记里的表）：

| 条件 | 抓的 bs | 密度 |
|---|---|---|
| `--disable-cuda-graph-padding` | `1..max_bs` **每一个** | 最密，显存最贵（每 bs 一张图） |
| 无投机解码 | `1,2,4,8,12` + `16..256 step 8` + `272..496 step 16` + `512..max step 32` | 稀疏 |
| 有投机解码 | `1..8 step 1` + `10..32 step 2` + `40..64 step 4` + `72..256 step 8` + `272..max step 16` | **小 bs 更密**（投机时小 batch 更常见，padding 浪费更敏感） |

### 5.2 prefill 侧生成函数（`bs` 语义是 **token 数**，不是请求数）

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/arg_groups/cuda_graph_hook.py:514-531
def generate_prefill_cuda_graph_batch_sizes(max_bs: int):
    """
    Generate the list of batch sizes for prefill CUDA graph capture
    based on max_bs. For prefill, bs carries the
    captured token count (one shape knob per phase).
    """
    capture_sizes = (
        list(range(4, 33, 4))
        + list(range(48, 257, 16))
        + list(range(288, 513, 32))
        + list(range(576, 1024 + 1, 64))
        + list(range(1280, 4096 + 1, 256))
        + list(range(4608, max_bs + 1, 512))
    )

    capture_sizes = [s for s in capture_sizes if s <= max_bs]

    return capture_sizes
```

### 5.3 生成完还要过一道「对齐 + 截断」

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py:71-128（节选）
def get_batch_sizes_to_capture(
    model_runner: ModelRunner,
    captured_req_width: int = 1,
    *,
    gathered_buffer_required: Optional[bool] = None,
) -> Tuple[List[int], List[int]]:
    """Build the (capture_bs, compile_bs) lists for the decode runner.

    Filters cuda_graph_config[decode].bs by attention-tp/cp alignment
    constraints and clamps to req_to_token_pool.size.
    """

    capture_bs = list(get_exec().graph.cuda_graph_config.decode.bs)
    num_max_requests = model_runner.req_to_token_pool.size
    ...
    num_max_requests = ceil_align(num_max_requests, mul_base)
    if max(capture_bs) > num_max_requests:
        # In some cases (e.g., with a small GPU or --max-running-requests), the #max-running-requests
        # is very small. We add more values here to make sure we capture the maximum bs.
        capture_bs += [num_max_requests]

    # Model input token count = bs * alignment_width; must be a multiple of attn_tp_size.
    capture_bs = [bs for bs in capture_bs if bs * alignment_width % mul_base == 0]
    capture_bs = [bs for bs in capture_bs if bs <= num_max_requests]
    capture_bs = list(sorted(set(capture_bs)))

    assert len(capture_bs) > 0 and capture_bs[0] > 0, f"{capture_bs=}"
    ...
    return capture_bs, compile_bs
```

注意：**输入是 `cuda_graph_config[decode].bs`（已经解析好的 list），不是 max_bs**。

> ⚠️ **诚实边界**：`generate_decode_cuda_graph_batch_sizes()` 的**调用点不在我抓取的 60 个文件里**
> （`grep -rn 'generate_decode_cuda_graph_batch_sizes'` 只命中定义本身；prefill 版的调用点在 `cuda_graph_hook.py:328`）。
> 所以「`None` → 实际 max_bs 取值（是否 = `max_running_requests`）」这一步我**未取到确切行**，
> 复核入口：`cuda_graph_hook.py:426 handle_cuda_graph_config()` 之后的 resolution 阶段。
> 需要这个数字的话建议在 4090 D 上直接看启动日志（`Capture cuda graph bs=[...]`）。

## 6. `DecodeCudaGraphRunner`：类、缓冲、replay

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:265-271
class DecodeCudaGraphRunner(BaseCudaGraphRunner):
    """Decode-phase CUDA graph runner.

    Owns: static input buffers (DecodeInputBuffers), capture-bs list,
    attention backend, two-batch-overlap plugin, DeepEP adapter, and the
    pluggable self.backend that handles the actual capture/replay.
    """
```

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:421-426
        self.capture_bs, self.compile_bs = get_batch_sizes_to_capture(
            ...
        )
        self.max_bs = max(self.capture_bs)
```

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:487
        self.attn_backend.init_cuda_graph_state(self.max_bs, self.max_num_token)
```

这一行是 **CUDA Graph 与 attention backend 的耦合点**：backend 按 `(max_bs, max_num_token)` 一次性分配
「所有 bs 共用的 metadata 缓冲」，capture 时填进图、replay 时原地改内容（细节见 `attn-backend-cudagraph.md`）。

replay 时的 bucket 压缩与 padding：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:771
        buckets = sorted({bs * self.captured_req_width for bs in self.capture_bs})
# ref: .../decode_cuda_graph_runner.py:1682-1684
                bs = self._pad_to_bucket(max_batch_size, self.capture_bs)
            else:
                bs = self._pad_to_bucket(raw_bs, self.capture_bs)
```

capture 循环从**大 bs 到小 bs**（省显存，图 pool 复用）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:1368-1370
            tqdm.tqdm(list(reversed(self.capture_bs)))
            else reversed(self.capture_bs)
```

`can_run_graph()` 决定「这一步能不能 replay、要不要 fallback 到 eager」：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:967-1010（节选）
    def can_run_graph(self, forward_batch: ForwardBatch):
        # Disable for token embedding overrides (dynamic per-request)
        if forward_batch.replace_embeds is not None:
            return False
        ...
        # Uniform-width replay invariant: the batch's actual per-request width
        # must match this runner's capture width; anything else falls back to
        # eager. (Unset widths pass: not every path fills the field yet.)
        spec_info = forward_batch.spec_info
        if (
            spec_info is not None
            and spec_info.num_tokens_per_req > 0
            and spec_info.num_tokens_per_req != self.captured_req_width
        ):
            return False
        ...
        is_bs_supported = (
            self.backend.can_run(forward_batch, graph_key)
```

> **这条对 Task6 的投机解码实验很关键**：verify 阶段的「每请求宽度」必须与捕获宽度**完全相等**，否则整批掉回 eager。
> 所以「开 CUDA graph + 开投机解码」时，`--speculative-num-steps` / `--speculative-num-draft-tokens` 会改变
> 捕获宽度，跑 benchmark 时不要中途改这些参数。

## 7. 与 attention backend 的耦合深度（mini-sglang 只有 3 个 hook，这里是一整套）

mini-sglang（本项目快照）的 attention 与图交互只有 3 个点：`init_capture_graph` / `prepare_for_capture` / `prepare_for_replay`：

```python
# ref: 本项目 mini-sglang/python/minisgl/engine/graph.py:110
        self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list)
# ref: .../graph.py:136
            self.attn_backend.prepare_for_capture(batch)
# ref: .../graph.py:156
        self.attn_backend.prepare_for_replay(batch)
```

SGLang 这边同一件事被拆成：`init_cuda_graph_state()`（一次性分配）+ capture 期 metadata 初始化 + replay 期 metadata 原地改写，
且 runner 还要处理 **attention variant**（同一个 bs 因 attention 元数据不同而需要多张图）：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:282-288
    # The attention variants, captured at attention_variant_sizes (None: every batch
    # size); class defaults, since runners built without __init__ set neither
    attention_graph_variants: Optional[AttentionGraphVariants] = None
    attention_variant_sizes: Optional[frozenset[int]] = None
    # The target-verify logits formats, (None,) unless the target shards its verify
    logits_graph_variants: tuple = (None,)
```

## 8. 与 mini-sglang `GraphRunner` 的对照（Task6 4.2「动机 + 耦合深度」）

| 维度 | mini-sglang `GraphRunner`（本项目快照） | SGLang `DecodeCudaGraphRunner`（@a51b0e2） |
|---|---|---|
| 覆盖阶段 | **只有 decode**（`batch.is_decode` 才用，`graph.py:149-150`） | decode + prefill + target-verify + draft-extend 各一套 runner |
| capture bs 列表 | `[1,2,4] + range(8, max+1, 8)`，max 默认 160（>80 GB 显存 256）`graph.py:49-67` | 三种分支的细粒度列表（§5.1），且按 spec/非 spec 分叉 |
| 上限从哪来 | `--cuda-graph-max-bs` / `--cuda-graph-bs`；`None` 时按**空闲显存**猜（80 GB 判据） | `--cuda-graph-max-bs-{decode,prefill}` 默认 `None`，由 phase-config 解析，**不按显存猜** |
| 静态输入 | 一个 `GraphCaptureBuffer(input_ids, out_loc, positions, logits)`，按 `max_graph_bs` 分配、按 slice 复用（`graph.py:20-46`） | `DecodeInputBuffers` + `graph_shared_output`（输出跨图复用）+ 每 backend 的 graph metadata |
| 图句柄复用 | `pool = graph.pool()`，后续图共享同一 memory pool（`graph.py:142-143`） | 同样从大到小捕获并复用 pool，但多了 breakable/full 两种 backend 的差别 |
| attention 耦合 | 3 个 hook（`init_capture_graph/prepare_for_capture/prepare_for_replay`） | `init_cuda_graph_state(max_bs, max_num_token)` + capture/replay 期 metadata + attention/logits/LoRA 多 variant |
| 投机解码 | 无（mini 无投机解码） | `TARGET_VERIFY` 走同一套图，另有 draft 专用图 runner |
| 代码量 | 171 行单文件 | decode runner 单文件 2267 行 |

**为什么 decode 要专门做 CUDA Graph（可直接写进笔记的动机链条）**：

1. decode 每步只算 `bs` 个 token，kernel 大量是 **memory-bound**，GPU 利用率本来就低；
2. 每步要下发几百次 kernel launch，**CPU launch 开销会直接暴露**（launch 时间 ≫ kernel 时间时 GPU 空转）；
3. decode 的**形状**天然固定（每请求 1 个 token），是最适合整图捕获的形态；prefill 的 token 数每次都可能不同，只能按桶捕获或分段（breakable）；
4. 所以「decode 专用图」= 用固定形状换掉全部 launch 开销，把 decode TPOT 从 CPU-bound 拉回 GPU-bound —— 这正是 Task6 2.4 要实测的假设。

## 9. 未取到 / 待补

| 想核实的点 | 状态 | 已尝试 |
|---|---|---|
| `None` → decode `max_bs` 实际取值 | **未取到** | grep 全部 60 个已抓文件，仅见定义 `cuda_graph_hook.py:534`，无调用点；`arg_groups/pipeline.py`、`resolution_hooks.py` 两次 curl 返回 0 字节 |
| `cuda_graph_setup.py` 里 capture 的完整装配流程 | 部分（247-274、426-441 已取） | 只抓了关键片段，未读全 857 行 |
| `breakable_cuda_graph_backend.py` 细节 | 已下载未细读 | `src/python__sglang__srt__model_executor__runner_backend__breakable_cuda_graph_backend.py` |
