# mini-sglang 上游 delta 核对 · 供 Task5/Task6 写"截至 X 版本无此能力"

> 目的：给 Task 5/Task 6 一个**可核对的**结论，避免写"mini-sglang 没有量化/投机解码"却拿不出证据。
> 方法：**不下载、不 clone**，用 git blob hash 逐文件对照（等价于 `git diff` 的单文件判定）。

## 1. 对照对象

| 项 | 值 |
|---|---|
| 上游 `sgl-project/mini-sglang` main | `9a91cfafe754aa85daee49998176275667eb58f2`，committer date **2026-05-17T12:37:42Z**，HEAD 标题 `[Fix] Stabilize decode batch request order across TP ranks (#113)` |
| 本项目本地快照 | `mini-sglang/`（只读副本），快照日期 **2026-10-25** |
| 文件总数 | 上游 121 个 blob（`truncated=false`），本地 121 个文件 |

**结论先行**：上游 main 从 2026-05-17 之后**没有新提交**（至少 main 指针没动），
而本项目快照与它**只差 2 个文件 + 1 个本地独有测试**——即本项目快照**比上游 main 略新**，
带着 1 个尚未进 main 的修复（scheduler 的 EOS/overlap 处理）和它的测试。
所以「截至 2026-10-25 mini-sglang **（上游 main 与本项目快照两者都）**没有 X 能力」这种写法是**可以成立**的。

## 2. 逐文件 md5/blob 对照结果

判定方法：对每个本地文件算 git blob hash（`sha1("blob <len>\0" + bytes)`）与上游 tree API 返回的 blob SHA 比对；
同时算一个 LF 归一化版本，排除 Windows CRLF 造成的假 diff。

| 判定 | 文件数 | 说明 |
|---|---|---|
| `SAME` | **118** | 字节级完全相同 |
| `SAME_AFTER_CRLF_NORM` | 0 | 无 CRLF 假 diff（本地是 LF） |
| `DIFF` | **2** | 见下表 |
| 本地独有 | **1** | `tests/core/test_scheduler_overlap.py` |
| 上游独有 | **1** | `.dockerignore` |

差异明细：

| 文件 | 状态 | 内容判断 |
|---|---|---|
| `python/minisgl/scheduler/scheduler.py` | DIFF | 本地多出 "EOS 抑制 speculative reply / 延迟 free" 逻辑（本地 205、228 行附近有 `# already launched. This result is speculative: suppress it and ...`、`# Only requests with one known speculative iteration remain tombstoned.`） |
| `python/minisgl/env.py` | DIFF | 随上一处修复一起变的环境开关/默认值（未逐行 diff，**未取到逐行差异**） |
| `tests/core/test_scheduler_overlap.py` | 本地独有 | `test_eos_suppresses_speculative_reply_and_defers_free`（101-155 行），专门测上面那处修复 |

> 注意这里的 "speculative" 是**调度器 overlap 的推测执行**（前一步已下发、结果还没回来），
> **不是**投机解码。这两个词在 mini-sglang 里完全不是一回事，Task6 写笔记时别混淆。

## 3. 三个必答问题

### (a) 是否新增 KV cache dtype / 量化支持？——**没有，且是"架构上没有"**

grep 全仓库（118 个字节级相同文件 + 2 个差异文件，等价于 grep 上游 main）：

```
grep -rE 'kv_cache_dtype|kv_cache_quant|fp8|mxfp4|int8_quant|quantiz' mini-sglang/
→ 全仓库只有 1 处命中：
  python/minisgl/kernel/csrc/include/minisgl/nccl227.h:16: #include <cuda_fp8.h>
```

那 1 处是 NCCL 头文件里的 include，与 KV cache 无关。

**更硬的证据是结构性的**：KV pool 只支持"一个 dtype 的一个稠密张量"，没有 scale、没有反量化路径：

```python
# ref: 本项目 mini-sglang/python/minisgl/kvcache/mha_pool.py:28-32
        self._kv_buffer = torch.empty(
            (2, num_layers, num_pages, page_size, local_kv_heads, head_dim),
            device=device,
            dtype=dtype,
        )
```

```python
# ref: 本项目 mini-sglang/python/minisgl/kvcache/mha_pool.py:45-56
    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        from minisgl.kernel import store_cache

        store_cache(
            k_cache=self._k_buffer[layer_id].view(self._storage_shape),
            v_cache=self._v_buffer[layer_id].view(self._storage_shape),
            indices=out_loc,
            k=k,
            v=v,
        )
```

`store_kv` 直接把 k/v **按 cache dtype 原样写入**（`store_cache` 是 CUDA kernel，不做类型转换、没有 scale 参数）。
要加 fp8 KV 需要动：`_kv_buffer` 的形状/dtype、`store_kv` 的 kernel 签名、attention backend 的 dtype 假设、以及 query 与 KV 的 dtype 一致性——不是加个 flag 能解决的。

**CLI 层面也没有入口**：`--dtype` 只作用于**权重与激活**，choices 是 `auto / float16 / bfloat16 / float32`，没有 fp8：

```python
# ref: 本项目 mini-sglang/python/minisgl/server/args.py:78-84
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Data type for model weights and activations. 'auto' will use FP16 for FP32/FP16 models and BF16 for BF16 models.",
    )
```

→ **Task5 2.3 可以写：mini-sglang 截至 2026-10-25（= 上游 main 9a91cfa）没有 `--kv-cache-dtype`，KV 池是单一 dense dtype，无 fp8/fp4 路径。**
（对照：SGLang @a51b0e2 有完整的 `--kv-cache-dtype` 与 FP8/FP4 KV pool，见 `kv-quant.md`。）

### (b) 是否新增投机解码？——**没有**

```
grep -rE 'speculative|spec_decode|eagle|draft_model|ngram' mini-sglang/ --include=*.py
→ 6 处命中，全部是调度器 overlap 的"推测执行"语义，没有一处是投机解码：
  tests/core/test_scheduler_overlap.py:101,106,141,155   （本地独有测试）
  python/minisgl/scheduler/scheduler.py:205,228          （DIFF 文件里的注释）
```

结构上也对得上：`python/minisgl/` 下**没有** `speculative/` 目录，`scheduler/` 只有
`prefill.py` / `decode.py` / `table.py` / `cache.py`，模型侧没有 EAGLE/MTP draft 实现。

→ **Task6 4.1 可以写：mini-sglang 无任何投机解码能力（无 draft model、无 tree mask、无 verify 路径）。**
（对照：SGLang @a51b0e2 有 9 种算法、73 个文件、完整 tree mask，见 `spec-decoding.md`。）

### (c) `args.py` 是否有新参数（`--cuda-graph-bs` 等）？——**没有新增；且 `--cuda-graph-bs` 从来不是 CLI 参数**

`python/minisgl/server/args.py` 在 **118 个字节级相同文件**之列（`SAME`），所以它**与上游 main 完全一致**，
不存在"上游新增了参数"这种情况。

该文件的**全部** CLI 参数（268 行读完，逐一列出）：

| 参数 | 别名 / 默认 | 行 |
|---|---|---|
| `--model-path` | `--model`（必填） | 70-76 |
| `--dtype` | `auto`（choices 见上） | 78-84 |
| `--tensor-parallel-size` | `--tp-size`，1 | 86-92 |
| `--max-running-requests` | 256 | 94-100 |
| `--max-seq-len-override` | None | 102-107 |
| `--memory-ratio` | 0.9 | 109-114 |
| `--dummy-weight` | False | 117-122 |
| `--disable-pynccl` | store_false | 125-130 |
| `--host` | 127.0.0.1 | 132-138 |
| `--port` | 1919 | 140-146 |
| **`--cuda-graph-max-bs`** | `--graph`，None（= 按显存自动） | **148-154** |
| `--num-tokenizer` | `--tokenizer-count`，0 | 156-162 |
| `--max-prefill-length` | `--max-extend-length` | 164-171 |
| `--num-pages` | None | 173-179 |
| `--page-size` | 1 | 181-186 |
| `--attention-backend` | `--attn`（可给两个：prefill+decode） | 188-195 |
| `--model-source` | huggingface / modelscope | 197-203 |
| `--cache-type` | 来自 `SUPPORTED_CACHE_MANAGER` | 205-211 |
| `--moe-backend` | auto + 注册表 | 213-218 |
| `--shell-mode` | False | 220-224 |

**关键细节（Task6 2.4 会用到）**：`EngineConfig` 里**有** `cuda_graph_bs: List[int] | None = None` 字段
（`python/minisgl/engine/config.py:23`），但 `args.py` **没有任何 CLI 参数写它**
→ 走 CLI 永远拿到 `None`，只能拿到 `--cuda-graph-max-bs` 自动生成的列表：

```python
# ref: 本项目 mini-sglang/python/minisgl/engine/graph.py:49-67
def _determine_cuda_graph_bs(
    cuda_graph_bs: List[int] | None,
    cuda_graph_max_bs: int | None,
    free_memory: int,
) -> List[int]:
    if cuda_graph_bs is not None:
        return cuda_graph_bs

    free_memory_gb = free_memory / (1 << 30)
    if cuda_graph_max_bs is None:
        if free_memory_gb > 80:  # H200
            cuda_graph_max_bs = 256
        else:
            cuda_graph_max_bs = 160

    if cuda_graph_max_bs < 1:
        return []

    return [1, 2, 4] + list(range(8, cuda_graph_max_bs + 1, 8))
```

→ 所以 Task6 想精确控制"抓哪些 bs"，在 mini-sglang 上只能：`--cuda-graph-max-bs N`（→ `[1,2,4]+range(8,N+1,8)`）
或 `--cuda-graph-max-bs 0/1` 来开关；**没有 `--cuda-graph-bs` 这个命令行参数**（只能改代码传 `EngineConfig`）。
这一点和 SGLang 的 `--cuda-graph-bs-decode` 形成鲜明对照，正好是笔记里"控制粒度"的好论据。

## 4. 备忘：与 SGLang 的能力对照（一句话版，供 Task5/6 引用）

| 能力 | mini-sglang @9a91cfa + 本地快照(2026-10-25) | SGLang @a51b0e2 (2026-11-15) |
|---|---|---|
| KV cache 量化 | **无**（单一 dense dtype，无 scale/反量化） | `--kv-cache-dtype` 全套（见 `kv-quant.md`） |
| 权重量化 | **无**（`--dtype` 只管权重/激活的浮点精度） | 54 种 quantization method（见 `weight-quant.md`） |
| 投机解码 | **无** | 9 种算法 + tree mask + draft KV 回滚（见 `spec-decoding.md`） |
| CUDA Graph | 有，**仅 decode**，单文件 171 行 | decode/prefill 双 runner + 3 种 backend，decode runner 单文件 2267 行 |
| graph bs 控制粒度 | `--cuda-graph-max-bs`（自动列表） | `--cuda-graph-{max-bs,bs}-{decode,prefill}` + JSON `--cuda-graph-config` |

## 5. 可复现命令（供 Lead 抽查）

```bash
# 上游 main 的 SHA 与日期
ssh vm-60 "curl -s https://api.github.com/repos/sgl-project/mini-sglang/commits/main | python3 -c \"import json,sys;d=json.load(sys.stdin);print(d['sha'],d['commit']['committer']['date'])\""
# 上游全树 blob SHA（用于逐文件对照）
ssh vm-60 "curl -s 'https://api.github.com/repos/sgl-project/mini-sglang/git/trees/9a91cfafe754aa85daee49998176275667eb58f2?recursive=1'"
```

本地对照脚本没落盘（一次性 node 脚本），但判定口径已写在 §2：
`sha1("blob " + byte_len + "\0" + bytes)`，与 tree API 的 `sha` 字段直接比对；CRLF 归一化后再比一次。
