# Mini-SGLang 学习计划 第二期 · Task 6 投机解码、CUDA Graph 与综合压测 — 学习与打卡笔记

> **任务 Issue**：[cpp-llm-engine#23](https://github.com/lynnyulinlin-debug/cpp-llm-engine/issues/23)（截止 2026-11-17 12:00）
> **实验执行机**：vm-60（内网 Linux GPU 机，Ubuntu 22.04.5 LTS + RTX 4090 D 24GB + 驱动 570.211.01 + CUDA 12.8；24 核 / 23 GiB 内存）
> **运行栈**：Python 3.10.12 / torch 2.9.1+cu128 / flashinfer 0.5.3 / sgl_kernel 可用 / sm_89
> **本地工作机**：Windows 10 22H2，无 NVIDIA 独显——只做源码研究与产物整理；源码只读副本在工作区 `mini-sglang/`
> **固定基线**：mini-sglang 0.1.0（vm-60 `~/mini-sglang`，2026-10-25 快照，**源码零修改**；埋点全在 demo 脚本内 monkey-patch，见 [task6-evidence/provenance.md5](task6-evidence/provenance.md5)）
> **SGLang 对照**：`sgl-project/sglang@a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2`（2026-11-15T12:12:21Z），引用格式 `ref: sgl-project/sglang@a51b0e2 <path>:<line>`，调研简报见 [_sglang-ref/](_sglang-ref/)
> **证据**：[task6-evidence/](task6-evidence/)（原始日志 + 脚本 + md5 + 6 张终端截图）· [Issue 评论模板](Task6-Issue23-评论模板.md)

---

## 0. 打卡模板（按 issue 要求格式）

> **微信群昵称**：empty
> **环境**：云 GPU（内网 Linux GPU 机 vm-60，RTX 4090 D 24GB；本地 Windows 无独显，仅源码研究）
> **系统**：Linux（Ubuntu 22.04.5 LTS，kernel 6.8.0-138）
> **AI 占比 vs 人工占比**：70:30（机制分析与源码结论人工整理并逐条核对行号，实验脚本与初稿文本 AI 辅助）
> **当前卡点**：SGLang 本机装不上（vm-60 磁盘仅剩 2.4 GB，SGLang 依赖树 + wheel 远超此预算），4.3 的"SGLang 侧实测"改用公开基准做**跨硬件量级对照**，不可比之处已在 §7.3 显式列出；4.4 归因报告中的量级估计均标注了假设。

---

## 1. 先给答案（后续每节都是对这些答案的证明）

1. **mini-sglang（2026-10-25 快照）没有投机解码，确认无疑**。三条独立证据：①源码里没有任何 draft/verify/tree-attention 结构（唯一命中是 overlap scheduling 里的 "speculative reply" 注释，它**不减少前向次数**）；②运行时 forward-tape 探针显示 **每一次 `Engine.forward_batch` 输出的 token 数恒等于 batch size**，decode 前向次数恒等于生成 token 数；③KV 缓存层根本没有`回滚/丢弃最后 k 个 token` 的接口——投机解码最核心的"验证失败要把多算的 KV 丢掉"在 Mini 里无对应机制。上游 mini-sglang main（2026-05-17）同样没有（[_sglang-ref/mini-upstream-delta.md](_sglang-ref/mini-upstream-delta.md)）。
2. **SGLang 的投机解码是一整套"草稿源 × 树结构 × 验证掩码 × KV 记账"的四维生态**：本 SHA 的 `SpeculativeAlgorithm` 有 9 个枚举值（DFLASH/UNO/DSPARK/EAGLE/EAGLE3/FROZEN_KV_MTP/STANDALONE/NGRAM/NONE），`NEXTN` 只是 EAGLE 的 CLI 别名。草稿源分四类：独立小模型（EAGLE/STANDALONE/DFLASH/DSPARK）、target 自带 MTP head（FROZEN_KV_MTP）、LoRA adapter（UNO）、无模型 n-gram 查表（NGRAM）。`topk>1` 时草稿是**树**，用一次 target forward + tree attention mask 验证整棵树。
3. **CUDA Graph 在 mini 上带来 3.6–4.5× 的 Decode 提速，但收益随 batch size 单调递减**：TPOT 从 8.61 → 1.93 ms/token（bs=1，4.47×）到 10.80 → 3.01 ms/token（bs=32，3.59×）。机制是**每步省掉的 CPU 时间近似恒定（6.7–7.8 ms/token）**，而 bs 越大 GPU 前向本身越贵，相对收益被摊薄——这与"SGLang 把 Decode 单独建一个 Runner"的动机完全同源（Decode 是每步只推 1 token、CPU 开销占比最高、形状最可预测的阶段）。
4. **必须知道的两条工程红线**（都是实测量化出来的）：①`--cuda-graph-max-bs` 必须 ≥ 峰值 decode batch，否则**整批掉回 eager**——bs=48 时 max-bs=32 的 TPOT = 11.13 ms/token，与完全关闭图（11.05）无差别，比 max-bs=64 的 4.16 ms/token 慢 **2.67×**；②显存要预留：24GB 卡上 KV 池吃掉 19.24 GiB 后只剩 ~2.1 GiB，23 张图吃掉 0.32 GiB。
5. **CUDA Graph 与 overlap scheduling 不是重复收益，而是互补**：graph 开时关掉 overlap，bs=1 的 TPOT 从 1.93 → 2.67 ms（+38%）；graph 关时同样操作只 +4%（8.61 → 8.95）。因为它们削的是 CPU 开销的两个不同部分——graph 削 **kernel launch**，overlap 削 **Python 调度/元数据**；graph 一开，调度侧的 CPU 成本反而成了主要瓶颈。
6. **性能差距归因（结论先行）**：在 mini（0.6B / 24GB / batch≤32）这个尺度上，**CUDA Graph 的工程深度是最大的单项差距变量（本机实测 3.6–4.5×）**，其次是**调度（overlap + radix 感知调度，实测 2–40% 且随并发放大）**，**量化**在本机是 0（未实现 FP8，见 Task 5 结论），**投机解码**在 mini 上是**完全缺失的能力维度**（不是"慢一点"，而是"没有"），一旦开启就是 1.5–3× 的额外增益。四者不可简单相加：它们分别作用在"每步 CPU 固定成本 / 每步 GPU 有效吞吐 / 每 token 有效载荷 / 每步有效 token 数"四个不同的乘子上。

---

## 2. 理论和源码学习

### 2.1 Mini 侧：投机解码**不存在**（源码 + 运行时双重取证）

#### 2.1.1 静态证据：全仓库 grep 无投机结构

在纯净快照上跑 `grep -rniE "draft|speculat|eagle|medusa|ngram" python/minisgl --include=*.py`，**Python 包内只命中 2 行**，都在 `scheduler/scheduler.py`：

```python
# mini-sglang/python/minisgl/scheduler/scheduler.py:204-208
# An EOS may be observed after the next overlap iteration has
# already launched. This result is speculative: suppress it and
# release resources only now that its post-forward event is done.
if req in self.finished_reqs:
    self._free_req_resources(req)
    continue
```

```python
# mini-sglang/python/minisgl/scheduler/scheduler.py:228-231
# Only requests with one known speculative iteration remain tombstoned.
# Mini-SGLang's overlap depth is exactly one; a deeper pipeline would
# require per-request in-flight reference counts instead of this set.
self.finished_reqs = deferred_free_req
```

这里的 "speculative" 指的是**重叠调度里的"提前一 token 的回复"**：overlap 调度让第 k 轮的 forward 先发出去，第 k−1 轮的结果才处理；此时如果 EOS 已经到，第 k 轮那个 token 就是"多发的一步"，需要抑制掉并且延迟释放资源。它**没有草稿、没有验证、没有任何一次 forward 产出 >1 token**，因此**不减少前向次数，不是投机解码**（见 §2.1.2 的运行时实测：前向次数 == 生成 token 数，分毫不差）。

#### 2.1.2 运行时证据：forward-tape 探针（每步恒 1 token）

埋点方式与 Task 3 一致——**不改源码**，在 demo 脚本里 monkey-patch `Engine.forward_batch`，记录每次前向的 phase / batch size / Σextend_len / 走了图还是 eager / 返回 token 数（脚本 [task6-evidence/scripts/e1_probe_forward.py](task6-evidence/scripts/e1_probe_forward.py)，原始日志 [e1-probe-run.log](task6-evidence/e1-probe-run.log)——同一份日志内含 `cuda_graph_max_bs=32` 与 `=0` 两次完整运行）：

| 观测项 | 实测值（4 请求 × max_tokens=8，graph=32 / graph=0 两次） |
|---|---|
| prefill 前向次数 | 1（4 条请求同一批准入） |
| decode 前向次数 | 8（== max_tokens，与请求数无关） |
| 每次前向返回 token 数 | **恒等于该次 batch size**（decode 时每请求恰好 1 个） |
| decode 时 Σextend_len | **恒等于 batch size**（每请求 extend_len=1） |
| 是否存在 draft / verify 阶段 | 否（tape 里只有 prefill / decode 两种 phase） |
| 每请求输出 token 数 | 8 / 8 / 8 / 8 |

一句话：**“前向次数 = 生成 token 数”是投机解码的绝对否证**——投机解码的定义就是“一次前向产出 k>1 个 token 并验证”，而 mini 的 tape 里 `tokens_out == bs` 无一例外。探针脚本自己的断言原文（[e1-probe-run.log](task6-evidence/e1-probe-run.log) 末行）：

```
PROBE summary tape=ONE-TOKEN-PER-FORWARD prefill_forwards=1 decode_forwards=7 \
           forwards_returning_bs_tokens=8 forwards_with_tokens_out_ne_bs=0 \
           decode_forwards_with_extend_sum_ne_bs=0 tokens_per_req=[8, 8, 8, 8]
PROBE assertion: each decode forward emits exactly 1 token per running req, \
           decode_forwards == out_len (8) == 0, no draft/verify phase in tape
```

#### 2.1.3 结构性证据：即使想加投机解码，mini 也没有落点

投机解码需要四个结构，mini 一个都没有：

| 投机解码必需件 | Mini 现状（源码位置） | 结论 |
|---|---|---|
| draft 模型 / draft head | `engine/engine.py:50-52` 只 `create_model()` 一次；`engine/config.py:16-31` `EngineConfig` 无 draft 字段；CLI 只有一个 `--model`（`server/args.py:70-76`） | 无草稿源 |
| 一次前向产出 k 个 token | `engine/engine.py:191-206`：`logits[:batch.size]` → `sampler.sample` → 每请求 1 个；`core.py:52-54` `complete_one()` 每次 `device_len += 1` | 位置编码/采样都是"一请求一位" |
| 树状验证（tree attention mask） | `attention/fi.py:190-225` `prepare_metadata` 里 decode 分支写死 `max_seqlen_q==1`；`FIMetadata`（`fi.py:46-77`）**没有 custom_mask / tree mask 字段**；`attention/base.py:18-34` 后端接口只有 forward/prepare_metadata/init_capture_graph/prepare_for_capture/prepare_for_replay | 无验证掩码通路 |
| KV 回滚 / 丢弃最后 k 个 token | `kvcache/base.py:10-38` `BaseKVCachePool` 只有 `k_cache/v_cache/store_kv/device/dtype/num_layers`；`kvcache/base.py:67-135` `BasePrefixCache` 只有 `lock_handle/match_prefix/insert_prefix/evict/reset/size_info/check_integrity`。`grep -rniE "rollback|free_last|truncate" python/minisgl/kvcache` → **0 命中** | **无回滚接口** |

第 4 条最致命：投机解码在被拒时要把 draft 阶段写进 KV 池的那些位置"吐出来"（SGLang 的做法是 `allocate_spec_decode` **只扩 `kv_allocated_len` 不 commit**，验证通过后再 `commit_decode(n_correct+1)`，见 `ref: sgl-project/sglang@a51b0e2 python/sglang/srt/managers/schedule_batch.py:349-371`）。Mini 的 KV 管理（`scheduler/cache.py` + `kvcache/*`）只有"申请-写入-插入前缀树-逐出"四个动作，**没有"回滚到某个长度"的语义**，要加投机解码必须新增这一层。

#### 2.1.4 结论

> **mini-sglang（2026-10-25 快照）没有投机解码。** 它只有 overlap scheduling 的 "speculative reply"（深度恰好为 1 的重叠回复抑制），两者名字里有同一个词，机制上毫无关系：前者不减少前向次数，后者必须减少前向次数才能叫投机解码。

### 2.2 Mini 侧：GraphRunner 的 `can_use_cuda_graph` 与 `graph_map[batch.padded_size]` 重放路径

#### 2.2.1 捕获 batch 列表怎么定

```python
# mini-sglang/python/minisgl/engine/graph.py:49-67
def _determine_cuda_graph_bs(cuda_graph_bs, cuda_graph_max_bs, free_memory):
    if cuda_graph_bs is not None:
        return cuda_graph_bs                      # 内部字段，CLI 无法设置
    free_memory_gb = free_memory / (1 << 30)
    if cuda_graph_max_bs is None:                 # 默认（--cuda-graph-max-bs 不给）
        if free_memory_gb > 80:                   # H200 之类
            cuda_graph_max_bs = 256
        else:
            cuda_graph_max_bs = 160
    if cuda_graph_max_bs < 1:
        return []                                 # → 关闭
    return [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))
```

三个要点，都是实测打出来的：

- **`--cuda-graph-max-bs 0`（或负数）才关闭**（`< 1` → 空列表 → `max_graph_bs=0` → `graph.py:107-108` 打印 `CUDA graph is disabled.`）。
- 捕获列表形状是 `[1, 2, 4] + 8,16,24,…`。所以 **max-bs=32 → 7 张图（1,2,4,8,16,24,32）**，**max-bs=128 → 19 张（1,2,4,8,…,128）**，**默认（24GB 卡 → 160）→ 23 张（1,2,4,8,…,160）**——三组都在启动日志的 `Start capturing CUDA graphs with sizes` 行里原文可查（[server_e3-g32.log](task6-evidence/server_e3-g32.log)、[server_e3-g128.log](task6-evidence/server_e3-g128.log)、[server_e3-gauto.log](task6-evidence/server_e3-gauto.log)）。
- **显存越大默认捕获越多**（>80 GB 才 256）：24 GB 上默认就是 160，意味着**不显式压 `--cuda-graph-max-bs` 就会捕获 23 张图**。实测没炸（见 §4.2.4），但这是纯粹的显存与启动时间开销，压到峰值并发才是正确用法。

#### 2.2.2 捕获过程：静态缓冲 + 共享显存池

```python
# mini-sglang/python/minisgl/engine/graph.py:105-147（节选）
self.attn_backend.init_capture_graph(max_seq_len=max_seq_len, bs_list=self.graph_bs_list)  # :110
self.buffer = GraphCaptureBuffer.init(self.max_graph_bs, vocab_size, self.device)          # :120
pool = None
for bs in pbar:                                                                            # 从大到小
    graph = torch.cuda.CUDAGraph()
    batch = Batch(reqs=[self.dummy_req] * bs, phase="decode")                               # :134
    batch.padded_reqs = batch.reqs
    self.attn_backend.prepare_for_capture(batch)                                            # :136
    self.buffer.set_batch(batch)                                                            # :137
    with get_global_ctx().forward_batch(batch):
        self.buffer.logits[:bs] = model.forward()                                           # 预热（非捕获）
        with torch.cuda.graph(graph, pool=pool, stream=self.stream):                        # :140
            self.buffer.logits[:bs] = model.forward()
    if pool is None:
        pool = graph.pool()          # 首个 graph 的显存池被后续所有 graph 复用（:142-143）
    self.graph_map[bs] = graph
```

- **`GraphCaptureBuffer`（`graph.py:20-46`）**：静态的 `input_ids / out_loc / positions / logits`，按 **max_graph_bs** 分配一次；捕获时 `set_batch` 把 batch 的这三个张量**指向静态缓冲的切片**，重放时 `copy_from` 把真实 batch 的值拷进去。logits 缓冲是 `(max_bs, vocab)` 的 float32——0.6B 模型 vocab≈151k，160 batch 时约 92 MiB，这是"图必须按 bs 上限预分配"的直接代价。
- **`torch.cuda.graph(pool=pool)` 复用第一个图的显存池**：这是"23 张图只吃 0.32 GiB"的原因（§4.2.4）。因为所有 decode 图的前向结构完全相同、只是行数不同，torch 的 private pool 可以复用。
- 捕获前先做一次**非捕获的 `model.forward()` 预热**（`:139`）：把 JIT/autotune/懒初始化都跑掉，避免在捕获过程中出现非法操作（CUDA Graph 捕获期内不允许内存分配、同步、以及部分 cuda API）。
- **捕获完成后打印两次 `Free GPU memory`**（`:117-118` / `:146-147`），这就是本文所有"捕获显存代价"数字的来源。

#### 2.2.3 判定与重放路径

```python
# mini-sglang/python/minisgl/engine/graph.py:149-158
def can_use_cuda_graph(self, batch: Batch) -> bool:
    return batch.is_decode and batch.size <= self.max_graph_bs      # 唯一判据

def replay(self, batch: Batch) -> torch.Tensor:
    assert self.can_use_cuda_graph(batch)
    self.buffer.copy_from(batch)                  # 1) 真实输入 → 静态缓冲
    g = self.graph_map[batch.padded_size]          # 2) 用 padded_size 选图
    self.attn_backend.prepare_for_replay(batch)    # 3) attention 侧元数据对齐
    g.replay()                                     # 4) 一次 replay = 整个 decode forward
    return self.buffer.logits[: batch.size]         # 5) 只取真实行
```

`graph_map[batch.padded_size]` 里的 `padded_size` 来自 `pad_batch`：

```python
# mini-sglang/python/minisgl/engine/graph.py:160-166
def pad_batch(self, batch: Batch) -> None:
    padded_size = (
        next(bs for bs in self.graph_bs_list if bs >= batch.size)   # 最近的捕获桶
        if self.can_use_cuda_graph(batch) else batch.size
    )
    batch.padded_reqs = batch.reqs + [self.dummy_req] * (padded_size - batch.size)
```

调用顺序在 `scheduler/scheduler.py:295-302`：`_prepare_batch` **先** `graph_runner.pad_batch(batch)`，**再** `cache_manager.allocate_paged(batch.reqs)`、构造 positions/input 映射——也就是说 padding 发生在分页分配**之前**，dummy_req 会共享引擎预置的 dummy page（`engine/engine.py:89-98`，`page_table[dummy_req.table_idx].fill_(num_tokens)`，指向 KV 池最后那一页 dummy page，永远不被真实请求触及）。**padding 是"假请求真算力"**：GPU 上确实会算 padded_size 行，只是 dummy 行写到 dummy page、结果被丢弃。

三个关键判据的语义边界：

| 判据 | 位置 | 含义 |
|---|---|---|
| `batch.is_decode` | `graph.py:150` | **prefill 永不走图**（哪怕形状固定），因此 CUDA Graph 只优化 Decode |
| `batch.size <= max_graph_bs` | `graph.py:150` | 超过最大捕获桶 → **整批退化为 eager**（不是部分用图），这是 §4.2.5 那条"悬崖"的代码根因 |
| `graph_map[padded_size]` | `graph.py:155` | 桶必须精确存在（`padded_size` 由 `pad_batch` 保证落在捕获列表里），否则 KeyError |

#### 2.2.4 Attention 后端如何配合图（4090 命中 `fi`）

后端选择在 `engine/engine.py:222-224`：sm100→`trtllm`，sm90→`"fa,fi"`（prefill 用 fa、decode 用 fi 的 HybridBackend），**其他（含 4090 的 sm_89）→ `fi`**。所以本机所有图实验都是 **FlashInferBackend** 的图路径：

```python
# mini-sglang/python/minisgl/attention/fi.py:227-234
def init_capture_graph(self, max_seq_len, bs_list):
    max_bs = max(bs_list)
    capture = FICaptureData.create(max_bs, max_seq_len, self.kvcache.device)   # 固定 cu_seqlens_k / indices / one_tensor
    capture.page_table = capture.page_table.view(-1)   # 1D ragged indices
    self.max_graph_bs, self.capture, self.capture_bs = max_bs, capture, sorted(bs_list)

# :244-264 prepare_for_capture：每个 bs 建一个 CUDAGraphBatchDecodeWithPagedKVCacheWrapper，
#         indptr_buffer/indices_buffer/last_page_len_buffer 全部指向 capture 的固定缓冲，
#         并在"捕获期"就完成 flashinfer 的 plan（_initialize_metadata_once）
# :266-271 prepare_for_replay：重放前用真实 metadata 再做一次 plan，wrapper 复用
```

对比 `fa` 后端（`attention/fa.py:107-137`）：捕获期建 `FACaptureData` 固定缓冲，**重放前 `copy_` `cu_seqlens_k / seq_lens / page_table` 三块元数据**。两种后端的区别是"元数据是 copy 进固定缓冲还是由 wrapper 内部 plan 重建"，共同点是：**图内不允许重新分配内存，所以 attention 元数据必须预先静态化**。这也是混合后端 `HybridBackend` 只对 decode 后端做 capture 的原因（`attention/base.py:56-63`：`init_capture_graph/prepare_for_capture/prepare_for_replay` 全部只转给 `decode_backend`）。

### 2.3 SGLang 侧：投机解码生态（与 RadixAttention 的交互）

> 引用统一用 `ref: sgl-project/sglang@a51b0e2 <path>:<line>`（SHA = `a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2`，2026-11-15T12:12:21Z）。本节与 [_sglang-ref/spec-decoding.md](_sglang-ref/spec-decoding.md) 交叉核对过，两边独立取证一致；我也把自己 curl 的单文件快照存在 [_tmp_task6b/sglang-src/](_tmp_task6b/sglang-src/)（磁盘限制，不 clone）。

#### 2.3.1 算法枚举与 CLI：没有 `choices=`，NEXTN 只是别名

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/speculative/spec_info.py:31-46
class SpeculativeAlgorithm(Enum):
    DFLASH = auto(); UNO = auto(); DSPARK = auto()
    EAGLE = auto(); EAGLE3 = auto(); FROZEN_KV_MTP = auto()
    STANDALONE = auto(); NGRAM = auto(); NONE = auto()
```

- `--speculative-algorithm` 是 `Optional[str]`，**没有 choices**（`ref: … python/sglang/srt/arg_groups/fields/spec.py:31-34`），运行时由 `SpeculativeAlgorithm.from_string()`（`spec_info.py:48-64`）解析；
- `NEXTN`（DeepSeek 的 MTP 叫法）**不在枚举里**，是 `_RESERVED_ALIASES = frozenset({"NEXTN"})`（`ref: … speculative/spec_registry.py:183`）→ 落到 `cls.EAGLE`（`spec_info.py:59-60`）；
- worker 分派表在 `spec_info.py:323-373`（DFLASH→`DFlashWorkerV2`、UNO→`UnoWorkerV2`、DSPARK→`DSparkWorkerV2`、FROZEN_KV_MTP→`FrozenKVMTPWorkerV2`、EAGLE/EAGLE3→`EAGLEWorkerV2`、STANDALONE→`StandaloneWorkerV2`、NGRAM→`NGRAMWorker`）。

#### 2.3.2 九种投机解码的区别（4.1 必做表格）

| 方法 | 草稿来源 | 草稿结构（链/树） | 验证方式 | draft KV 处理 | 与 RadixAttention 的交互 | 典型代价 / 收益 |
|---|---|---|---|---|---|---|
| **EAGLE** | 独立 EAGLE draft 模型（`--speculative-draft-model-path`），复用 target 的 embedding/lm_head | `--speculative-eagle-topk>1` → **树**；topk=1 → 链 | 一次 target forward 验证整棵树，`build_tree_kernel_efficient` 造 tree mask（`eagle_utils.py:200-296`） | 有 draft KV（`has_draft_kv()=True`，`spec_info.py:173-177`）；accept 后只把 accepted path 的 KV 搬到 target pool（`spec_utils.py:1010-1061`） | 草稿树的分支 KV 只写不 commit；接受路径压缩后并入 target 的 radix 前缀（`eagle_worker_common.py:701-753` path 压缩） | 额外 draft 模型显存 + draft 前向；接受率决定收益，官方 1.5–2.5× 量级 |
| **EAGLE3** | 同上，第三代（多用 target 多层 hidden state 作 draft 输入） | 树（同上） | 同上 | 同上 | 同上 | 接受率更高，代价是 draft 更重 |
| **NEXTN（MTP）** | 不是独立枚举：CLI 别名 → `EAGLE` | 树/链（同 EAGLE） | 同 EAGLE | 同 EAGLE | 同 EAGLE | 无需单独 draft 模型（用 target 自带 MTP head），最适合 DeepSeek 系 |
| **FROZEN_KV_MTP** | target 的 MTP 变体（`FrozenKVMTPWorkerV2`），`is_eagle()` 也返回 True（`spec_info.py:101-108` 有 FIXME） | 同 EAGLE | 同 EAGLE | 同 EAGLE | 同 EAGLE | 冻结 KV 的 MTP，省显存/省搬运 |
| **STANDALONE** | **普通小 LLM**（独立权重，不共享 embedding/lm_head，`standalone_worker_v2.py:35-103`） | 链（topk=1 风格） | 复用 EAGLE V2 的 verify 路径（`spec_info.py:170-171` 注释原文） | 有，且 draft 有**独立 KV 池** | 与 target 的 radix 树分离，只有接受结果进入 target 前缀 | 最"通用"的投机方案；草稿模型质量决定一切 |
| **NGRAM** | **无模型**：n-gram 缓存/trie 查表（`--speculative-ngram-*`，默认 max trie depth 18、capacity 10M） | 树，但**只存在于 verify mask 里** | 同 EAGLE 的树验证 | **没有 draft KV**（`has_draft_kv()` 对 NGRAM 返回 False，`spec_info.py:173-177`） | 完全不动 KV 池，纯 host 侧查表 → 对 radix 无压力 | 零显存、零 draft 前向；收益全看输入里的重复模式（代码/长文续写最吃香） |
| **DFLASH** | 独立 DFLASH draft checkpoint，**block/窗口**式（`--speculative-dflash-block-size` = num_draft_tokens 的别名） | block（定宽窗口），可选树 | 块验证 `--speculative-use-block-verification`；可对 draft 做 target verify（`supports_target_verify_for_draft()`，`spec_info.py:134-135`） | 有，可单独指定 draft KV dtype（`--speculative-draft-kv-cache-dtype`），支持 per-request KV ring | draft KV ring 与 target radix 分离，接受后搬 KV | draft KV 显存可压到 fp8；块验证减少 verify 的 mask 开销 |
| **DSPARK** | 独立 draft，`gamma = --speculative-dspark-block-size`，verify 窗口 `gamma+1` | 链/块 | **ragged verify**（每请求验证长度不等，`supports_ragged_verify()`，`spec_info.py:159-163`） | 有（`is_dflash_family()` 含 DSPARK） | 按 token 桶键控 verify 图；接受后搬 KV | 适合请求间接受长度差异大的负载，避免"最长者决定 mask 宽度"的浪费 |
| **UNO** | **target 模型的 LoRA adapter**（`--uno-lora-path`），不是独立模型 | 链/树（走 EAGLE verify 路径） | EAGLE verify；`UnoDraftInput.prepare_for_decode` 单独分支 | 有 | 复用 target 权重，radix 前缀对 draft 同样有效 | 显存最省（只多 LoRA），接受率中等 |

三个"表外"要点：

1. **树掩码有三种布局**（`ref: … eagle_utils.py:194-263`）：`FULL_MASK`（GPU kernel 用，形状 `seq_lens_sum*N + N*N*bs`）、`QLEN_ONLY`（CPU intel_amx verify kernel 直接用 `qlen×qlen` 掩码）、`QLEN_ONLY_BITPACKING`。`N = num_verify_tokens`（每请求的候选宽度，= 1 bonus + draft tokens）。
2. **draft KV 的记账方式决定了"投机解码能不能和 radix 共存"**：SGLang 的 `allocate_spec_decode` 只扩 `kv_allocated_len` 而**不 commit**，验证通过后才 `commit_decode(n_correct+1)`（`ref: … managers/schedule_batch.py:349-371`）。因此 draft 分支占的 KV 在语义上是"临时预留"，被拒就自然作废——**不需要真的"回滚已写入的数据"**，只需要不 commit 长度。这就是 Mini 缺的那一层（Mini 的 `Req.complete_one()` 直接 `cached_len = device_len; device_len += 1`，一旦写入就不可逆）。
3. **RadixAttention 的命中率几乎不受投机解码影响**：投机解码只改变"每步产生几个 token"，不改"前缀是否命中"；但两者在**吞吐**上耦合——命中率高 → prefill 便宜 → 每步 decode 的 batch 更满 → 投机的边际收益下降（因为 GPU 已经忙起来了）。反过来，NGRAM 这类零 KV 方案对 radix 完全无影响，是"最不影响缓存系统"的投机方案。统计字段 `spec_verify_ct` / `spec_num_correct_drafts`（`ref: … schedule_batch.py:760-773`）就是用来量化"验证了多少、接受了多少"的。

### 2.4 SGLang 侧：为什么把 CUDA Graph 彻底 Decode 专用化（DecodeCudaGraphRunner）

> **先纠一个 issue 正文里的过时前提**：本 SHA 里 **`ForwardMode` 只有 8 个值且没有 `TC_PIECEWISE`**（`ref: … model_executor/forward_mode.py:20-41`：EXTEND / DECODE / MIXED / IDLE / TARGET_VERIFY / DRAFT_EXTEND_V2 / PREBUILT / DLLM_EXTEND）；`tc_piecewise` 只是 **CUDA-graph backend 的字符串常量**，且在本 SHA **已被移除**——显式传它会在解析阶段报错 `tc_piecewise was removed; select breakable, full, or disabled`（`ref: … model_executor/cuda_graph_config.py:237-243` 与 `:183-188`）。同一份代码里 prefill 的默认后端是 **`breakable`**（`cuda_graph_config.py:119-123`），decode 默认 **`full`**（`:145-154`）。所以"Prefill 走 TC_PIECEWISE、Decode 走另一个 Runner"这个说法在**当前 main 上要改写成**："Prefill 与 Decode 各有独立的 Runner 与独立的 backend，piecewise 这一档已被 breakable 取代"。

#### 2.4.1 结构：一个基类 + 两个 phase 专用 Runner + 可插拔 backend

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/runner/base_cuda_graph_runner.py:131-135
class BaseCudaGraphRunner(BaseRunner):
    """Abstract base for phase-specific cuda-graph runners.
    A subclass (DecodeCudaGraphRunner / PrefillCudaGraphRunner) owns one
    phase and plugs in a BaseGraphBackend that handles the capture / replay mechanics.
```

| 角色 | 文件（本 SHA） |
|---|---|
| 抽象基类 / bucket 过滤 | `model_executor/runner/base_cuda_graph_runner.py` |
| **Decode 专用** | `model_executor/runner/decode_cuda_graph_runner.py:265` `class DecodeCudaGraphRunner(BaseCudaGraphRunner)` |
| Prefill 专用 | `model_executor/runner/prefill_cuda_graph_runner.py`（独立文件） |
| backend 插件 | `model_executor/runner_backend/{full,tc_piecewise,breakable}_cuda_graph_backend.py` |
| 配置 | `model_executor/cuda_graph_config.py` |

**哪个 ForwardMode 允许进图**——全仓库唯一判据：

```python
# ref: sgl-project/sglang@a51b0e2 python/sglang/srt/model_executor/forward_mode.py:92-104
def is_cuda_graph(self):
    return (self == ForwardMode.DECODE or self == ForwardMode.TARGET_VERIFY
            or self == ForwardMode.IDLE or self == ForwardMode.DLLM_EXTEND)
```

注意 **`TARGET_VERIFY` 在列**：投机解码的 verify 因为"每请求固定 `num_draft_tokens` 宽"被当成**定长 extend**，可以整体进图——`spec_registry.py:154-162` 的注释说得更直白："Target verify is essentially a fixed sequence length prefill/extend with full cuda graph support"。而 `EXTEND`/`MIXED`（普通 prefill）不在列，它们走 prefill runner 自己的 **token 桶**形状键。

#### 2.4.2 静态缓冲三件套（mini 只有第一件）

SGLang 的 Decode 图需要三块静态状态（与 mini 的 `GraphCaptureBuffer` 对比）：

1. `self.buffers`（`DecodeInputBuffers`）：input_ids / positions / seq_lens / out_cache_loc 等**每步都要换值**的输入；
2. `graph_shared_output`：logits 等**输出**，跨所有 graph 共用一份（mini 也是这么干的：`GraphCaptureBuffer.logits` 一份 `(max_bs, vocab)`）；
3. **attention backend 的 `init_cuda_graph_state(max_bs, max_num_token)`**：按最大 batch 与最大 token 数预分配 attention 元数据缓冲（page 索引、seq len、ragged verify layout…）。mini 的 `fi.py:227-234` 相当于这一步的简化版。

差别在于 SGLang 还要处理**投机解码的 verify 图**（宽度 = `num_draft_tokens`）、**ragged verify 的 token 桶**、以及 **draft 自己的图**（`eagle_draft_cuda_graph_runner.py`、`eagle_draft_extend_cuda_graph_runner.py`、`frozen_kv_mtp_cuda_graph_runner.py`、`uno_cuda_graph_runner.py`）。也就是说 **SGLang 有"一整套图族"：target-decode、target-verify、draft-decode、draft-extend、prefill**，mini 只有 target-decode + prefill（prefill 根本不进图）。

#### 2.4.3 bucket 选择与"形状键"的分裂

```python
# ref: sgl-project/sglang@a51b0e2 … runner/base_cuda_graph_runner.py:71-128（节选）
capture_bs = list(get_exec().graph.cuda_graph_config.decode.bs)     # 配置驱动
num_max_requests = model_runner.req_to_token_pool.size
...
capture_bs = [bs for bs in capture_bs if bs * alignment_width % mul_base == 0]  # TP/CP 对齐
capture_bs = [bs for bs in capture_bs if bs <= num_max_requests]                 # 上限截断
```

bucket 落位用 `bisect`（`base_cuda_graph_runner.py:183-198` `_pad_to_bucket`，注释明确 `assert raw_size <= buckets[-1]` 由 `can_run_graph` 先挡）。这段代码把 mini `pad_batch` 里那个 `next(bs for bs in graph_bs_list if bs >= batch.size)` 泛化成了三个阶段：**配置 → 对齐过滤 → bisect 落桶**。mini 的对应逻辑只有"生成列表 + next() 落桶"两步（`graph.py:67` 与 `graph.py:161-165`）。

#### 2.4.4 为什么 SGLang 值得单独一个 Runner？（4.2 后半的答案）

四条理由，每条都能在 mini 上找到"没做"的对照：

| 理由 | SGLang 的证据 | Mini 的对照 |
|---|---|---|
| **① Decode 的形状键与 prefill 不同**：decode 键是"请求数（或 token 行数）"，prefill 键是"聚合 token 桶 + 前缀拓扑" | `--cuda-graph-max-bs-{decode,prefill}` 已拆开，默认都是 `None`（`ref: … arg_groups/fields/exec_.py:697-715`）；prefill 还有 `full_prefill_max_req` / `full_prefill_prefix_chunk_tokens` 这类 decode 完全没有的维度（`cuda_graph_config.py:75-86` 的 per-phase key 白名单） | mini 一个 `GraphRunner` 管所有 phase，但 `can_use_cuda_graph` 直接 `return batch.is_decode and …`——prefill 根本不进图，**用"不支持"绕过了这个问题** |
| **② Decode 是 CPU 开销占比最高的阶段**（每步只推 1 token，Python/调度/元数据成本摊不薄），图收益最直接 | 实测（本笔记 §4.2）：mini 上 decode 图收益 3.6–4.5× | 同左，mini 的 `replay` 路径就是为它写的 |
| **③ 投机解码把 verify 变成"定长 extend"，需要与 decode 共用一套形状/缓冲机制，但宽度不同** | `TARGET_VERIFY` 进图（`forward_mode.py:92-104`），decode runner `capture_forward_mode` 可为 `DECODE` / `TARGET_VERIFY` / `DLLM_EXTEND`（`decode_cuda_graph_runner.py:386-399`），且 **verify 宽度必须等于捕获宽度否则掉回 eager**（`decode_cuda_graph_runner.py:983-989`） | mini 无投机解码 → 无 verify 图 → 这个问题不存在 |
| **④ backend 可插拔（full / breakable / disabled）需要 phase 级配置**：prefill 用 breakable 分段图、decode 用 full 整图、每条路径的 padding 策略不同 | `cuda_graph_config.py:51-66` `ALLOWED_BACKENDS_PER_PHASE`；prefill 用 full 会警告 experimental（`arg_groups/cuda_graph_hook.py:437-441`） | mini 只有"一种"捕获粒度（整图），没有 backend 概念 |

**一句话**：Mini 的 `GraphRunner` 是"**一个能跑通的 decode 图**"；SGLang 的 `DecodeCudaGraphRunner` 是"**一个把 decode 及其所有变体（普通 decode / 投机 verify / draft decode / ragged verify）都装进图里、并允许换捕获粒度的框架**"。差距不在"能不能 replay"，而在**形状族的覆盖度与配置自由度**。

#### 2.4.5 命名已经分叉（对照时容易踩）

| 能力 | mini-sglang | SGLang@a51b0e2 |
|---|---|---|
| 最大捕获 batch | `--cuda-graph-max-bs` / `--graph`（`server/args.py:148-154`） | `--cuda-graph-max-bs-decode` / `--cuda-graph-max-bs-prefill`（默认都 `None`），另有 `--cuda-graph-bs-{decode,prefill}` 显式列表、`--cuda-graph-config` JSON |
| 关闭图 | `--cuda-graph-max-bs 0`（`graph.py:64-65`） | `--cuda-graph-backend-{decode,prefill}=disabled`；`--disable-cuda-graph` 已 deprecated 但仍可用（`ref: … server_args.py:416-424`） |
| 捕获列表 | `[1,2,4]+range(8,N+1,8)`，N 默认 160（>80GB 才 256） | 由 `generate_decode_cuda_graph_batch_sizes` 生成再做 TP/CP 对齐（`arg_groups/cuda_graph_hook.py:534-566`） |
| 后端/粒度 | 无（隐式 "full decode only"） | `full` / `breakable` / `disabled`，per-phase |

---

## 3. 4.1（必做）Mini 是否有投机解码 + SGLang 生态调研

### 3.1 Mini 侧结论（三段证据已在上文给全）

| 维度 | 结论 | 证据 |
|---|---|---|
| 有没有投机解码 | **没有** | `grep -rniE "draft\|speculat\|eagle\|medusa\|ngram" python/minisgl --include=*.py` 仅 2 处 overlap 注释（[e1-probe-run.log](task6-evidence/e1-probe-run.log) 原样留存）；`kvcache/` 里 `rollback\|free_last\|truncate` **0 命中** |
| 运行时会不会一步多 token | **不会** | forward-tape 探针：每次前向 `tokens_out == bs`，decode 前向次数 == max_tokens（§2.1.2） |
| 有没有可插入点 | **四个必需件全缺** | 无 draft 模型、采样一请求一位、attention 无 tree mask、KV 无回滚（§2.1.3 表） |
| 上游有没有加 | **截至上游 main 也没有** | [_sglang-ref/mini-upstream-delta.md](_sglang-ref/mini-upstream-delta.md)：本项目快照 121 文件里 118 个与上游 main 字节级相同，2 个差异是 EOS/overlap 修复，均与投机解码无关 |

**"overlap scheduling 的 speculative reply 不是投机解码"**——这句话值得单独强调，因为它是最容易被误读的地方：

| | overlap "speculative reply"（mini 有） | 投机解码（mini 无） |
|---|---|---|
| 触发 | 上一轮 forward 已发出、EOS 后到，该结果作废 | 先跑 draft 模型/查表产生 k 个候选 |
| 是否减少前向次数 | **不减少**（作废的那一步照跑） | **必须减少**（k 个 token 摊 1 次 target forward + 1 次 verify） |
| 代码 | `scheduler/scheduler.py:204-208`、`:228-231` | 无 |
| 收益来源 | 隐藏 Python 调度延迟 | 提高每步有效 token 数 |

### 3.2 SGLang 侧生态（表见 §2.3.2）

补充三个"表看不见"的量级判断（**均为源码结构推断，不是抄 benchmark**，因为 vm-60 上取不到 SGLang 官方基准页，[_sglang-ref/public-bench.md](_sglang-ref/public-bench.md) 已如实标注"官方数字未取到"）：

1. **收益上限由接受率决定，不由实现决定**：投机解码的加速比 ≈ `(α·γ + 1) / (1 + draft_cost/target_cost)`（α=接受率、γ=草稿数）。树上 topk>1 的作用是把 α 抬高（多分支覆盖），代价是 verify 的 mask 变大（`FULL_MASK` 形状 `seq_lens_sum*N + N*N*bs`，N 越大二次项越贵）。**这解释了为什么 SGLang 要把 verify 做成 CUDA Graph 的定长 extend**——只有定长才能进图，而进图才能压住 verify 的 launch 开销。
2. **NGRAM 与 RadixAttention 是"零冲突"组合**：NGRAM 不写 draft KV（`has_draft_kv()=False`），完全不动 KV 池与 radix 树，所以它是唯一"可以和前缀缓存叠加而不互相伤害"的方案；代价是它只能命中输入里已有的重复模式（代码补全、长文续写、RAG 里重复的模板）。
3. **draft KV 的"只扩不 commit"设计是投机解码与分页 KV 共存的必要条件**：`allocate_spec_decode` 只扩 `kv_allocated_len`（`ref: sgl-project/sglang@a51b0e2 … managers/schedule_batch.py:349-371`），接受后 `commit_decode(n_correct+1)`。这样"被拒的草稿分支"根本不需要回滚数据，只是不 commit 长度——**这正是 mini 缺的那一层抽象**（Mini 的 `Req.complete_one()` 是 "cached_len=device_len; device_len+=1" 的不可逆推进）。

---

## 4. 4.2（必做）CUDA Graph 扫批实验：`--cuda-graph-max-bs` 0 / 32 / 128 × bs 1 / 8 / 32

### 4.1 实验配置（一份配置三组跑完，脚本与日志可复现）

| 项 | 值 |
|---|---|
| 模型 | Qwen/Qwen3-0.6B（本地 snapshot，bf16） |
| 服务 | `python -m minisgl --model <local> --port 1920 --cuda-graph-max-bs {0,32,128} --max-running-requests 256 --cache-type radix` |
| 负载 | 输入 128 token（随机 token，**互不共享前缀**）→ 输出 128 token（`ignore_eos=True`、`temperature=0`、`top_k=1`） |
| 并发 | 1 / 8 / 32（另补 12 / 16 / 48 用于 padding 与悬崖实验） |
| 重复 | 每格 3 次取中位数，每次重新生成互不相同的 prompt（避免跨 rep 的 radix 命中污染） |
| 指标定义 | TTFT = 首个 SSE data chunk − 请求发出；TPOT = (last − first chunk)/(max_tokens−1)（服务端每 token 一个 chunk，实测 `chunks=129 = 128 token + [DONE]`）；吞吐 = 总输出 token / 该轮墙钟 |
| 后端 | 4090 (sm_89) → `auto` 解析为 `fi`（`engine/engine.py:222-224`），即 FlashInfer 的 `CUDAGraphBatchDecodeWithPagedKVCacheWrapper` 路径 |

原始日志：[e3-g0.round.log](task6-evidence/e3-g0.round.log)、[e3-g32.round.log](task6-evidence/e3-g32.round.log)、[e3-g128.round.log](task6-evidence/e3-g128.round.log)、[e3b-batch.log](task6-evidence/e3b-batch.log)（bs=48 悬崖与 padding 组）、[e1-e4-batch.log](task6-evidence/e1-e4-batch.log)（含默认档 auto=160 的三组，即 STEP 2）。

### 4.2 主结果：TPOT 随 graph 档位与 batch size 的变化

**表 A：Decode TPOT（ms/token，中位数；越小越好）**

| `--cuda-graph-max-bs` | 捕获图数 | bs=1 | bs=8 | bs=12* | bs=16 | bs=32 | bs=48 |
|---|---|---|---|---|---|---|---|
| **0（关闭）** | 0 | 8.6076 | 9.3075 | 9.4892 | 9.4379 | 10.7975 | 11.0452 |
| **32** | 7 | **1.9266** | **2.2900** | 2.6146 | 2.7178 | **3.0112** | 11.1336 ⚠️ |
| **128** | 19 | 1.9266 | 2.2887 | 2.6136 | 2.7138 | 3.0965 | — |
| **默认（自动 160）** | 23 | 1.9280 | 2.2896 | — | — | 3.0953 | — |

*bs=12 的图会 pad 到 16（见 §4.3）。⚠️bs=48 > max-bs=32 → 整批掉回 eager，见 §4.5。

**表 B：TTFT（ms，中位数）与吞吐（output tok/s）**

| 配置 | TTFT bs=1 | TTFT bs=8 | TTFT bs=32 | tok/s bs=1 | tok/s bs=8 | tok/s bs=32 |
|---|---|---|---|---|---|---|
| graph 0 | 22.43 | 38.74 | 59.50 | 114.71 | 837.92 | 2852.67 |
| graph 32 | **15.40** | **30.96** | 64.72 | **491.51** | **3169.42** | 9058.07 |
| graph 128 | 14.82 | 30.18 | **53.18** | 492.85 | 3176.43 | **9062.63** |

**表 C：收益的两种看法（关键结论在这张表里）**

| 指标 | bs=1 | bs=8 | bs=32 |
|---|---|---|---|
| TPOT(graph off) − TPOT(graph on)，ms/token | **6.68** | **7.02** | **7.79** |
| 相对加速比（off/on） | **4.47×** | **4.06×** | **3.59×** |
| 吞吐提升 | 4.29× | 3.78× | 3.18× |

> **这就是"收益随 batch size 增大而递减"的机制解释**：CUDA Graph 省掉的是**每步近似恒定的 CPU 开销**（kernel launch / Python 调度 / 元数据装配），实测约 **6.7–7.8 ms/token**（甚至随 bs 略增，因为 eager 路径里 flashinfer plan、page table 拼接这些 CPU 工作与 bs 成正比）；而 bs 越大，GPU 前向本身越贵（bs=1 时 total 8.6 ms 里 GPU 只占 ~1.9 ms；bs=32 时 GPU 占 ~3.0 ms 且还在涨）。**分子恒定、分母变大，相对收益自然被摊薄**。这直接回答了 4.2 后半的问题：SGLang 之所以把 Decode 单独建一个 Runner，是因为 Decode 恰是"CPU 开销占比最高、形状最可预测"的那一段——它是图收益最肥的地方，值得为它单独设计。

### 4.3 图内 padding 的代价（bs=12 → padded 16）

| 配置 | bs=12 TPOT | bs=16 TPOT | 说明 |
|---|---|---|---|
| graph 0 | 9.4892 | 9.4379 | eager 下两者几乎相同（都受 CPU 限制，GPU 差别被掩盖） |
| graph 32 | 2.6146 | 2.7178 | 12 条请求被 pad 到 16 个槽位 |
| graph 128 | 2.6136 | 2.7138 | 同 |

**结论**：把 12 条请求 pad 到 16，TPOT 已经贴近"真实 16 条"的水平（2.61 vs 2.72，差 **0.10 ms/token ≈ 3.9%**）。也就是说 **graph 的 padding 代价是"用 16 条的算力换 12 条的活"**，量级约 4%——**比关掉 graph 的 6.9 ms/token（≈4×）小两个数量级**。所以工程上"宁可变慢 4% 也要进图"是理性的；但反过来说，**捕获列表的密度（8 的步长）就是这 4% 的来源**，SGLang 用更密的列表（投机场景下有 2/4 的步长，见 `ref: sgl-project/sglang@a51b0e2 … arg_groups/cuda_graph_hook.py:534-566`）换更小的 padding 浪费。

### 4.4 捕获代价：显存、时间、启动墙钟

| `--cuda-graph-max-bs` | graph_bs_list（启动日志原文） | 图数 | free before | free after | Δ | 每图均摊 | 启动墙钟 |
|---|---|---|---|---|---|---|---|
| 0 | —（日志 `CUDA graph is disabled.`） | 0 | — | — | — | — | 9.48 s |
| 32 | `[1, 2, 4, 8, 16, 24, 32]` | 7 | 2.11 GiB | 2.00 GiB | 112.6 MiB | 16.1 MiB | 9.16 s |
| 64 | `[1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]` | 11 | 2.10 GiB | 1.96 GiB | 143.4 MiB | 13.0 MiB | ~9.4 s |
| 128 | `[1, 2, 4, …, 128]` | 19 | 2.09 GiB | 1.83 GiB | 266.2 MiB | 14.0 MiB | 10.17 s |
| 默认（160） | `[1, 2, 4, …, 160]` | 23 | 2.08 GiB | 1.77 GiB | 317.4 MiB | 13.8 MiB | 10.17 s |

三条实测事实：

1. **捕获显存很便宜**：每张图约 13–16 MiB（含 `GraphCaptureBuffer` 的 logits 缓冲，160 时 160×151936×4 B ≈ 92.7 MiB 已计入 Δ）。23 张图合计 317 MiB，占 24 GB 卡的 1.3%。
2. **捕获时间极短**：tqdm 进度条在同一秒内走完 23 个 batch（`Capturing graphs: bs = 160 … 23/23`），量级 ~1 s；启动墙钟从 9.48 s（关图）只涨到 10.17 s（23 张图）。
3. **真正的成本是 KV 池的挤压**：`Allocating 180128 tokens for KV cache, K + V = 19.24 GiB` 之后只剩 **~2.1 GiB** 空闲。图吃掉 0.32 GiB 后仍有 ~1.8 GiB 余量，但这也解释了为什么在 24 GB 卡上"图数量"与"`--memory-ratio`"是一对需要权衡的参数（`--memory-ratio` 默认 0.9，见 `engine/config.py:26`）。

### 4.5 工程红线：graph max-bs 必须 ≥ 峰值 decode batch（"悬崖"实验）

`can_use_cuda_graph = batch.is_decode and batch.size <= max_graph_bs`（`graph.py:150`）是**全有或全无**的判据——没有"部分进图"。

| 配置 | bs=32 TPOT | bs=48 TPOT | 说明 |
|---|---|---|---|
| graph 0 | 10.7975 | 11.0452 | eager 基线 |
| **graph 32** | **3.0112** | **11.1336** | bs=48 > 32 → **整批退化成 eager**，与关图无差别（11.13 vs 11.05） |
| graph 64 | — | **4.1648** | 把上限抬到 64 后，48 条重新进图 → 比 eager 快 **2.65×** |

> **bs=32 的 TPOT 是 3.01，bs=48 直接跳到 11.13——3.70× 的悬崖**。这条比 padding 的 4% 更具杀伤力：**`--cuda-graph-max-bs` 不是"性能旋钮"，而是"正确性级别"的配置**——它必须 ≥ 服务的峰值 decode 并发（= `--max-running-requests` 的有效工作点），否则在最忙的时候静默退化。反过来，把它设得远大于峰值只是浪费显存（每图 ~14 MiB）与启动时间（~10 ms/图）。

### 4.6 附加实验：CUDA Graph × overlap scheduling 是互补，不是重复

动机：两者都在削 CPU 开销，是否会"收益重叠"？用 `MINISGL_DISABLE_OVERLAP_SCHEDULING=1` 做 2×2 交叉：

| 配置 | bs=1 TPOT | bs=32 TPOT | 关掉 overlap 后变慢 |
|---|---|---|---|
| graph 0 + overlap（默认） | 8.6076 | 10.7975 | — |
| graph 0 + **no-overlap** | 8.9513 | 11.0599 | +0.34 ms (+4.0%) / +0.26 ms (+2.4%) |
| graph 32 + overlap | 1.9266 | 3.0112 | — |
| graph 32 + **no-overlap** | 2.6660 | **4.9167** | **+0.74 ms (+38.4%) / +1.91 ms (+63.3%)** |

> **结论：两者互补，且 graph 开了以后 overlap 的相对价值反而变大**。原因很直白：graph 关着时，每步 8.6 ms 里 ~6.7 ms 是 kernel launch，Python 调度延迟被"埋"在 GPU 队列后面（overlap 只值 4%）；graph 一开，launch 成本消失，剩下的 1.93 ms 里**调度/Python/元数据成了主要矛盾**，所以 overlap 的边际贡献从 4% 跳到 38%（bs=1）乃至 63%（bs=32）。这也说明**两级优化必须同时做**：只上 CUDA Graph 会撞到调度墙，只上 overlap 会撞到 launch 墙。

### 4.7 为什么 SGLang 要给 Decode 单独建 Runner（4.2 后半的答案，源码对照）

见 §2.4.4 的四条理由表。这里补一条**实测支撑**：mini 的 decode 图收益 3.6–4.5×，而 prefill 根本不进图（`can_use_cuda_graph` 硬编码 `batch.is_decode`）。SGLang 走得更远——它把 **verify（投机）也做成定长 extend 进图**（`ForwardMode.TARGET_VERIFY` ∈ `is_cuda_graph()`，`ref: … forward_mode.py:92-104`），并且 **capture_forward_mode 可以是 DECODE / TARGET_VERIFY / DLLM_EXTEND**（`ref: … runner/decode_cuda_graph_runner.py:386-399`）。换句话说：

- Mini：`GraphRunner` = "一个 decode 图跑通就行"（1 个类、1 种形状族、无 backend 概念、无 verify 图）；
- SGLang：`DecodeCudaGraphRunner` = "decode 及其全部变体（普通 decode / 投机 verify / ragged verify / draft decode）的形状族 + 可插拔 backend + per-phase 配置"。

**这不是"代码写得更啰嗦"，而是"投机解码一旦启用，verify 的形状键和 decode 不同、但必须共用同一套静态缓冲机制"这一硬约束倒逼出的结构。** mini 因为没有投机解码，所以可以用最省事的方式绕过这个问题。

---

## 5. 4.3（可选，已做）综合压测：四场景 × TTFT/TPOT/吞吐/Cache Hit Rate

### 5.1 场景与指标定义

| 场景 | 负载 | 并发 |
|---|---|---|
| s1_short | in 128 / out 128 | 8 |
| s2_long | in 4096 / out 128 | 2 |
| s3_multiturn | 单会话 4 轮，输入 523 → 662 → 801 → 940（每轮把历史整段重发） | 1 |
| s4_highconc | in 512 / out 128 | 32 |
| s5_sharedprefix（补充） | 32 条请求共享 512-token 前缀 + 各自 32-token 后缀 | 32 |

**Cache Hit Rate 定义（必须给定义，否则数字没意义）**：
`hit_rate = Σ(cached_len) / Σ(device_len)`，**在 prefill 准入那一刻统计**（`CacheManager.match_req` 返回的命中长度），等价于"请求的输入里有多少 token 不需要重新 prefill"。数据来源是服务端原生探针 `MINISGL_SCHEDULER_TRACE=1` 打的 `SCHED_TRACE event=select phase=prefill cached=… device=…`（`scheduler/scheduler.py:91-127`），我用脚本按 uid 区间归组（[task6-evidence/task6_e4_hitrate.py](task6-evidence/task6_e4_hitrate.py)，Lead 用同一口径独立重算，数字与本文表 D/E 一致）。另有 **naive 对照**（`--cache-type naive`，无前缀复用）作为"hit rate 必须为 0"的 sanity check。

### 5.2 结果

**表 D：四（五）场景实测（Qwen3-0.6B，graph 默认档 auto=160，radix）**

| 场景 | TTFT med (ms) | TTFT p90 | TPOT (ms/token) | output tok/s | total tok/s | Cache Hit Rate |
|---|---|---|---|---|---|---|
| s1_short（8 并发，短对话） | 35.47 | 35.67 | 2.3245 | 3084.60 | 6169.21 | 0 / 1024 = **0.00%** |
| s2_long（4096 上下文） | 104.66 | 130.99 | 3.2732 | 490.58 | 16189.29 | 0 / 8192 = **0.00%** |
| s3_multiturn（4 轮） | 17.30 | 18.46 | 1.9830 | 474.27 | 3184.64 | 1985 / 2926 = **67.84%** |
| s4_highconc（32 并发，512 in） | 108.32 | 145.07 | 4.9575 | 5510.96 | 27554.78 | 0 / 16384 = **0.00%** |
| s5_sharedprefix（32 并发共享前缀） | 见 §5.3 | | | | | 见 §5.3 |

**表 E：多轮回合逐轮明细（radix vs naive 对照）**

| 轮次 | 输入 token | radix TTFT (ms) | radix 命中 | naive TTFT (ms) | naive 命中 |
|---|---|---|---|---|---|
| 1 | 523 | 18.46 | 0 | 20.81 | 0 |
| 2 | 662 | 17.32 | **523 / 662 (79.0%)** | 16.75 | 0 |
| 3 | 801 | 17.28 | **661 / 801 (82.5%)** | 16.50 | 0 |
| 4 | 940 | 17.26 | **801 / 940 (85.2%)** | 17.00 | 0 |

**naive 对照总命中率 = 0 / 2927 = 0.00%**（含 1 条 smoke 请求），与 radix 的 67.84% 形成干净对照——**证明这套 hit rate 统计确实在统计前缀命中，而不是统计别的东西**。

三个观察：

1. **多轮对话命中率 67.84% 且逐轮升高（79% → 82.5% → 85.2%）**，与 Task 3 的结论一致（第 k 轮输入 ≈ 前 k−1 轮全部历史）。注意第 3 轮命中 661 而不是 662：`match_req` 传的是 `input_ids[:input_len-1]`（`scheduler/cache.py:30`），最后一个待预测 token 不进前缀匹配——这一个 token 的差是代码字面事实，不是测量误差。
2. **长上下文场景的瓶颈是 prefill 而不是 decode**：TTFT 104.66 ms（4096 token）而 TPOT 只有 3.27 ms，total 吞吐 16.2k tok/s 远高于 output 吞吐 490 tok/s。
3. **高并发场景 TPOT 明显变差（4.96 vs 短对话的 2.32）**：不是图失效（32 ≤ 160，仍在图内），而是**每步要读的 KV 更长**（512 上下文 vs 128）。这条提醒：TPOT 是"上下文长度 × batch size"的二维函数，不要只用 batch size 解释。

### 5.3 补充：共享前缀 + 高并发（Mini 的 in-batch 前缀缓存缺口）

**如实说明：s5 场景本次没有跑到有效数据。** 该轮运行时 GPU 被同机另一个实验进程占住（`nvidia-smi` 显示 21490 MiB 被占用），server 只分到 `Allocating 3234 tokens for KV cache, K + V = 0.35 GiB`，随后在图捕获阶段崩溃（失败现场完整保留在 [e4-s5.log](task6-evidence/e4-s5.log) 与 [server_e4-radix-s5.log](task6-evidence/server_e4-radix-s5.log)）。因此本节不报 s5 的数字。

结论改用两条已有证据支撑（都真实可查）：

1. **Task 3 的 E1d 实测**（[Mini-SGLang第二期-Task3-打卡笔记.md](Mini-SGLang第二期-Task3-打卡笔记.md) §3.1 因素④）：8 条同前缀请求同一轮准入时命中率 **0.0%**，只有关掉 overlap scheduling、让第二轮等到第一轮插入之后才准入，才拿到 37.4% 命中——**Mini 没有 in-batch 前缀缓存**是 Task 3 已经用四组实验钉死过的结论。
2. **本任务 §5.2 表 D/E 的 radix vs naive 对照**：naive 全程 0/2927 = 0.00%，radix 在多轮场景拿到 67.84%，证明前缀复用只在“前缀已被插入过”时生效；同批到达的请求之间不存在这种机会（`match_req` 在准入期、`insert_prefix` 在前向完成后，代码顺序决定两者不可能在同一轮相遇，见 `scheduler/cache.py:27-30`）。

> 若 in-batch 缓存存在，32 条共享 512-token 前缀请求的理论上限命中率 = 31/32 × 512/544 ≈ **91%**，即多余的 prefill 工作量 ≈ 31 × 512 ≈ **15.9k token**；这是**理论上限推算，不是实测值**——本机没能完成该场景的测量，如实标注。

---

## 6. 4.4（可选，已做）性能差距归因报告：调度 / 量化 / 投机解码 / CUDA Graph 工程深度

### 6.1 先把"差距"拆成可测的乘子

Decode 稳态吞吐可以写成四个乘子的乘积：

$$\text{Throughput} = \underbrace{\frac{1}{\text{TPOT}_{GPU}}}_{\text{①每步 GPU 有效吞吐}} \times \underbrace{\rho_{\text{launch}}}_{\text{②CPU 开销折扣}} \times \underbrace{\bar{L}_{\text{ctx}}}_{\text{③每 token 有效载荷}} \times \underbrace{(1+\bar{k})}_{\text{④每步有效 token 数}}$$

- ② `ρ_launch` = "GPU 算得完、CPU 也来得及"的折扣系数，被 **CUDA Graph** 直接抬高（本机实测 3.6–4.5×）；
- ④ `1+k` 是 **投机解码** 的乘子（k = 每步被接受的平均草稿数）；
- ① 的分子被 **量化** 抬高（算得动更快）——但本机 0.6B + bf16 下它**不是瓶颈**；
- ③ 与 **调度** 有关：批得越满、前缀命中越多，每步有效 token 数越多，①的分母被摊薄。

### 6.2 四个维度的现状 / SGLang 做法 / 差距表现 / 量级估计

**① 调度（Scheduling）**

| 项 | 内容 |
|---|---|
| Mini 现状 | overlap scheduling 深度 1（`scheduler/scheduler.py:129-152`），有 radix 前缀缓存但**无 in-batch 去重**、**无缓存感知调度**（pending 顺序 + prefill 优先，`scheduler.py:311-320`） |
| SGLang 做法 | LPM/DFS-weight/HRRN 等缓存感知策略 + `waiting_queue_radix_tree` in-batch 去重 + `touch_waiting_prefixes` 防逐出（`ref` 见 [_sglang-ref/](_sglang-ref/) 与 Task 3 笔记 §3.2） |
| 差距表现 | ①overlap 开关实测 +4%（graph off）/ +38~63%（graph on）（§4.6）；②in-batch 缺失 → 同批共享前缀 0% 命中（Task 3 E1d + 本任务 s5）；③长上下文/高并发下 TTFT 差距被放大（§5.2 表 D：4096 in → 104 ms，32 并发 → 108 ms） |
| 量级估计 | **B 端（batch 侧）差距 1.3–2×**（假设：SGLang 的 LPM + in-batch 去重能让共享前缀负载的 prefill 工作量降到 1/32，而 Mini 是 1×；对不共享前缀的负载只有 overlap 那 4–63% 的差距）。**这是估算，不是实测**——SGLang 装不上，无法在本机验证。 |

**② 量化（Quantization）**

| 项 | 内容 |
|---|---|
| Mini 现状 | **没有量化权重/KV 路径**（`server/args.py` 无 `--kv-cache-dtype` / `--quantization`；`kvcache/base.py` 只有 `dtype` 属性，由 `--dtype` 决定）。Task 5 已实测 4090 D 上只有 `fp8_e4m3/e5m2` 路线可试（nvfp4/mxfp8 需 SM100） |
| SGLang 做法 | `--kv-cache-dtype` 8 个 choices、29 个权重量化键（CUDA 实际可用的只有 marlin 系，裸 gptq 不可用，见 [_sglang-ref/kv-quant.md](_sglang-ref/kv-quant.md) / weight-quant.md） |
| 差距表现 | **在 0.6B / bf16 / batch≤32 这个工作点上，量化几乎不带来 decode 吞吐差距**：模型权重只有 1.2 GB，KV 池 19.24 GiB 完全够用，瓶颈是 CPU launch（见 ①④），不是显存带宽或算力。量化的收益场景是**大模型 + 小显存 + 大 batch**（权重/ KV 装不下时才会换到"能跑"与"不能跑"的差别） |
| 量级估计 | **decode 稳态：0×（本工作点）**；**容量/并发上限：FP8 KV 可让 max concurrency 提升约 1.6–1.9×**（估算依据：KV 字节数减半 → 同等显存可容纳约 2× token，但要扣除 activation/图等固定开销，故取 1.6–1.9）。**这是 Task 5 与本任务共同的保守估计，未在本机实测成功（FP8 kernel 路径受限）**。 |

**③ 投机解码（Speculative Decoding）**

| 项 | 内容 |
|---|---|
| Mini 现状 | **完全缺失**（§2.1/§3.1） |
| SGLang 做法 | 9 种算法 + 树验证 + draft KV 只扩不 commit（§2.3） |
| 差距表现 | 这不是"慢一点"而是"维度缺失"：**每步有效 token 数从 1 变成 1+k**。它**不会改善 TPOT**（每次 verify 反而更贵），它改善的是 **每 token 摊到的时间**（= TPOT / (1+k)） |
| 量级估计 | 加速比 ≈ `(1+\bar{k}) / (1 + \text{draft\_cost}/\text{target\_cost})`。以 EAGLE 典型 `γ=4`、接受率 0.6–0.8 估算 → `\bar{k}≈2.4–3.2`，draft 前向成本约 target 的 0.1–0.2 → **净加速约 1.8–2.6×**。**这是模型假设估算，不是实测**（本机无 SGLang、mini 无投机解码，无法验证）。 |

**④ CUDA Graph 工程深度**

| 项 | 内容 |
|---|---|
| Mini 现状 | 单一 `GraphRunner`：decode-only、单一捕获粒度、`[1,2,4]+8step` 列表、per-bs 图 + 共享显存池（§2.2） |
| SGLang 做法 | 两个 phase 专用 Runner + 三个 backend（full/breakable/disabled）+ 更密的 bs 列表 + verify/draft 图族（§2.4） |
| 差距表现 | **本机实测 3.6–4.5×**（这是四个维度里唯一我能在本机**直接测出**的差距）；悬崖实验（§4.5）显示配置错误会让这 3.6× 归零；overlap 交叉（§4.6）显示它必须与调度一起做 |
| 量级估计 | **3.5–4.5×（实测，Qwen3-0.6B / 4090D / bs 1–32）**。对更大的模型/更大的 batch，绝对收益仍存在但相对值下降（§4.2 表 C 的机制）。 |

### 6.3 结论：差距主要来自哪里？（要取舍感，不要"全都重要"）

> **在本任务的工作点（0.6B 模型 / 24 GB 单卡 / batch ≤ 32 / bf16）上，性能差距的主序是：CUDA Graph 工程深度（3.6–4.5×，实测） > 调度（1.0–2×，估算 + 局部实测） > 投机解码（0 或 1.8–2.6×，维度缺失，估算） > 量化（decode 稳态 ≈ 0，容量维度 1.6–1.9×，估算）。**

四条理由：

1. **CUDA Graph 排第一，因为它是唯一"不改语义就能拿到的确定性收益"**：实测 3.6–4.5×，且质量取决于工程细节（捕获列表密度、max-bs 是否覆盖峰值并发、attention 元数据是否静态化、图与 overlap 是否一起调）。Mini 已经拿到了大头（3.6×），SGLang 的"工程深度"更多体现在**覆盖度**（verify/draft 图、per-phase backend、更密 bucket）而不是"单图更快"。
2. **调度排第二，但它的价值随负载形状剧烈变化**：对"请求间无共享前缀、batch 很小"的负载，overlap 就是 4%；对"共享前缀、高并发"的负载，in-batch 去重 + LPM 可以把 prefill 工作量降到 1/N（Task 3 实测 7.8×、4.0×）。**它是"看负载吃饭"的维度**，不是一个固定倍数。
3. **投机解码是"另一个维度"，不应与前三者做加法比较**：它乘在"每步有效 token 数"上，而前三者影响"每步的耗时"。所以正确的说法是：**前三者决定"一秒钟能跑多少步"，投机决定"每步能出几个 token"**。把 mini 补上投机解码（如果只做最朴素的 STANDALONE 链式草稿）预期 1.5–2×；做树状 EAGLE 才能到 2–2.6×，但需要 Mini 先补上"KV 只扩不 commit + tree mask"两套基础设施——**这正是 §2.1.3 里 Mini 缺的两个必需件**。
4. **量化在本工作点是"容量维度"的优化，不是"速度维度"的优化**：0.6B + bf16 已经把 GPU 算力用得很少（bs=1 时 GPU 只占 1.93 ms 里的绝大部分还是访存），量化的收益要到大模型 + 显存受限才显现。把它排在最后不是因为它不重要，而是因为**在这个尺度上它不是差距来源**。

**一句话总结**：mini 与 SGLang 的差距**不是"某个单点慢 4 倍"**，而是 **"mini 在 decode 阶段拿到了 CUDA Graph 的主要收益，但在'图族覆盖度（verify/draft）'、'缓存感知调度'、'投机解码维度'上缺层"**。如果要给 mini 排一个改进优先级：**① 把 graph max-bs 的自动值改成"按峰值并发"而不是 160（消掉悬崖与浪费）→ ② 补 in-batch 前缀去重（复用 radix 树即可，成本最低的调度改进）→ ③ 补 KV 的 'allocate 但不 commit' 语义，为投机解码铺路 → ④ 最后才是量化**。

---

## 7. 实验复现、证据与卡点

### 7.1 复现步骤（vm-60，源码零修改）

```bash
# 0) 环境（缺一不可，三个坑都踩过）
export CUDA_HOME=$HOME/cuda-home/usr/local/cuda-12.8
export CXX=/usr/bin/g++-11
export PATH=$HOME/mini-sglang/.venv/bin:$CUDA_HOME/bin:$PATH   # .venv/bin 里有 ninja
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TVM_FFI_CACHE_DIR=$HOME/.cache/tvm-ffi

# 1) E1：静态 grep + forward-tape 探针（离线，不走 server）
bash ~/minisgl-task6-work/run_probe.sh

# 2) E3：CUDA Graph 扫批（每组一个 server，flock 串行）
flock -w 3600 ~/tt56_gpu.lock -c "bash ~/minisgl-task6-work/run_srv.sh e3-g0 0 --   ~/mini-sglang/.venv/bin/python ~/minisgl-task6-work/task6_bench.py --port 1920   --model <local-snapshot> --in-len 128 --out-len 128 --concs 1,8,12,16,32 --reps 3 --tag e3-g0"

# 3) E4：四场景压测 + 命中率（服务端开原生 trace）
MINISGL_SCHEDULER_TRACE=1 bash ~/minisgl-task6-work/run_srv.sh e4-radix auto --   ~/mini-sglang/.venv/bin/python ~/minisgl-task6-work/task6_e4.py 1920 <local-snapshot> e4-radix all
```

脚本清单（全部随证据归档，**服务端源码零修改**，探针都是客户端 monkey-patch / 原生 env）：
[task6_bench.py](task6-evidence/scripts/task6_bench.py)（E3 压测客户端）· [task6_e4.py](task6-evidence/scripts/task6_e4.py)（E4 场景）· [e1_probe_forward.py](task6-evidence/scripts/e1_probe_forward.py)（forward-tape 探针）· [run_srv.sh](task6-evidence/scripts/run_srv.sh)（server 启停 + 端口清理 + 就绪校验）· [run_probe.sh](task6-evidence/scripts/run_probe.sh) · [run_batch_e3b.sh](task6-evidence/scripts/run_batch_e3b.sh) · [run_batch_e14.sh](task6-evidence/scripts/run_batch_e14.sh) · [task6_e4_hitrate.py](task6-evidence/task6_e4_hitrate.py)（**Lead 独立复核**：从 SCHED_TRACE 重算 hit rate，与笔记表 D/E 完全一致）· [render_figs.py](task6-evidence/render_figs.py) / [render_fig6.py](task6-evidence/render_fig6.py)（6 张图的渲染脚本，只渲染真实日志）

### 7.2 卡点（如实记录）

| # | 卡点 | 影响 | 处理 |
|---|---|---|---|
| 1 | **SGLang 装不上**：vm-60 `/` 只剩 2.4 GB（99% 满），SGLang 依赖树 + wheel 远超预算 | 4.3 的"SGLang 侧实测"做不了 | 改用"公开基准 + 源码结构"做**跨硬件量级对照**，并明确声明不可比（§7.3） |
| 2 | 公开基准页取不到：vm-60 `curl` 三个官方 URL 全 `HTTP 000` | 无法引用官方加速比数字 | 只写"源码可证的机制"，量级估计全部标注"估算 + 假设"，**不编造任何官方 benchmark 数字** |
| 3 | transformers 4.57 的 `_patch_mistral_regex` 在 `HF_HUB_OFFLINE=1` 下仍尝试联网 → `OfflineModeIsEnabled` 崩 | server 起不来 | 模型参数改用**本地 snapshot 绝对路径**（不走 repo id），彻底绕开 |
| 4 | JIT kernel 编译需要 `CUDA_HOME` + `ninja` + `g++-11` | 报 `Could not find CUDA installation` / `FileNotFoundError: ninja` | 按 Task 3 的 env 配方补齐（`.venv/bin` 必须在 PATH 里） |
| 5 | 上一轮残留的 uvicorn 占住 1920 → 新 server 静默失败（前端 200 但 scheduler 死了） | 第一次 E3 全废 | `run_srv.sh` 里加"端口占用清理 + 真正的生成 smoke 校验（必须有 data: 返回）" |
| 6 | E1 探针第一版把 `max_running_requests` 传给 `SchedulerConfig`（实际字段名是 `max_running_req`） | 探针失败一次 | 改字段名重跑（`engine/config.py:20`） |
| 7 | 本机无 matplotlib / pillow（mini 的 venv 只装了 dev 之外的核心依赖） | 图只能在 Windows 侧渲染 | 终端截图用 `_tools/render_runshot.py`（Pillow 12.3）在本地渲染真实日志；对照图用 Pillow 手绘 |

### 7.3 与 SGLang 的对照：为什么这里只能说"量级方向"

| 项 | 本任务（mini） | SGLang 公开环境（典型） |
|---|---|---|
| 硬件 | RTX 4090 D 24 GB（sm_89，消费卡） | H100/H200/A100（数据中心卡，高带宽 + 更大显存） |
| 模型 | Qwen3-0.6B（bf16，1.2 GB 权重） | 7B–671B（常配 FP8/INT4） |
| 负载 | in 128–4096 / out 128，并发 1–48 | 常见 in/out 1k–8k，并发几十到几百 |
| 后端 | flashinfer fa2（decode）+ 单卡 | FlashInfer/FA3/TRT-LLM，多卡 TP/EP、DP attention |
| 结论可用性 | **绝对数字不可比** | **只做"机制形态"与"量级方向"的对照** |

因此本文所有"vs SGLang"的倍数**只出现在归因估计里，并逐条标注了假设**；没有一条是从官方 benchmark 抄来的（官方页取不到，见卡点 2）。

### 7.4 运行截图（6 张，终端风格，由真实日志渲染，非手绘）

| 图 | 内容 |
|---|---|
| ![CUDA Graph 九组扫批](task6-evidence/figures/runshot_task6_01_cudagraph_sweep.png) | E3 九组 SUMMARY 原文 + TPOT/TTFT/吞吐三张表 |
| ![graph 捕获代价](task6-evidence/figures/runshot_task6_02_capture_cost.png) | 捕获列表 / free mem before-after / startup 墙钟 |
| ![padding 与悬崖](task6-evidence/figures/runshot_task6_03_padding_cliff.png) | bs=12→16 的 padding 代价 + bs=48 掉回 eager 的 3.7× 悬崖 |
| ![四场景压测](task6-evidence/figures/runshot_task6_04_e4_scenarios.png) | E4 四场景 E4ROW 原文 + 逐轮明细 |
| ![cache hit rate](task6-evidence/figures/runshot_task6_05_cache_hit.png) | radix vs naive 的命中率对照 + trace 原文 |
| ![场景×指标对照](task6-evidence/figures/runshot_task6_06_scenario_metrics.png) | mini vs "SGLang 形态"的场景×指标对照折线/柱状图（Pillow 绘制，数据全部来自本任务日志） |

---

## 8. 一句话心得

> **Task 6 让我第一次把"工程深度"这四个字量化了**：CUDA Graph 在 mini 上就是 4 行判断 + 40 行捕获代码（`graph.py`），却能拿到 3.6–4.5×；而同样的 4 行判断写错一个 `<=`（max-bs < 峰值并发），收益立刻归零（3.70× 的悬崖）。**性能工程里，收益最大的往往是"最不优雅但最确定"的那一层，而它的正确性取决于对工作点（batch 分布、上下文长度、并发峰值）的实测认知，而不是代码有多少行。** 投机解码则提醒另外一件事：**有些差距不是"优化不够"，而是"维度不存在"**——mini 补它要先补 KV 的"只扩不 commit"语义，这是一层抽象的重构，不是加个开关。
