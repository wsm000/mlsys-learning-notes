# Mini-SGLang 学习计划 第二期 · Task 5 量化推理与 Attention 后端优化 — 学习与打卡笔记

> **任务 Issue**：[cpp-llm-engine#22](https://github.com/lynnyulinlin-debug/cpp-llm-engine/issues/22)（截止 2026-11-14 12:00，已过期，补交）
> **实验执行机**：vm-60（内网 Linux GPU 机，Ubuntu 22.04.5 LTS + RTX 4090 D 24 GB，驱动 570.211.01 / CUDA 12.8，torch 2.9.1+cu128，flashinfer 0.5.3，Python 3.10.12）
> **本地工作机**：Windows 10 22H2，无 NVIDIA 独显——只做源码研究与文件中转（源码只读副本 `mini-sglang/`，与 vm-60 运行版本逐文件一致，md5 见 [task5-evidence/provenance.md5](task5-evidence/provenance.md5)）
> **实验方式**：E1（BF16 基线）+ E2（FP8 e4m3 KV Cache，自研最小补丁，未融合反量化）+ E2b（反量化微基准）+ E3（精度对照）+ E4-lite（后端 × CUDA Graph 矩阵）。E1/E2/E2b/E3 全部 vm-60 实测；**`~/mini-sglang` 源码零修改**，FP8 路径跑在源码副本 `~/minisgl-task5-work/python`（`PYTHONPATH` 覆盖）+ 补丁 [kv_fp8.patch](task5-evidence/kv_fp8.patch) 上
> **证据**：[8 份原始日志](task5-evidence/) · [2 组结果 JSON](task5-evidence/) · [12 个脚本](task5-evidence/scripts/) · [provenance.md5](task5-evidence/provenance.md5) · [Issue 评论模板](Task5-Issue22-评论模板.md)
> **SGLang 侧引用源**：[_sglang-ref/](_sglang-ref/)（9 份简报，全部引用钉在 `sgl-project/sglang@a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2`，行号来自实抓文件）

---

## 0. 打卡模板（按 issue 要求格式）

> **微信群昵称**：empty
> **环境**：云 GPU（内网 Linux GPU 机 vm-60，RTX 4090 D 24 GB；本地 Windows 无独显，仅源码研究与文件中转）
> **系统**：Linux（Ubuntu 22.04.5 LTS，kernel 6.8.0-138），Python 3.10.12 / torch 2.9.1+cu128 / flashinfer 0.5.3
> **AI 占比 vs 人工占比**：70:30（机制分析、源码逐行核对、补丁设计与结论人工整理；实验脚本与初稿文本 AI 辅助）
> **任务项编号**：4.1（BF16 vs FP8 实测）、4.2（20+ 量化方法 vs 简单路径）、4.3（KV16→KV8 节省归因）、4.4（后端 × CUDA Graph 对照表）、4.5（AWQ/GPTQ 设计方案）
> **当前卡点**：①mini 原生不支持 FP8 KV，本任务的 FP8 数据来自**自研最小补丁**（未融合反量化），不是官方路径；②补丁路径**无法与 CUDA Graph 共存**（实测见 §3.6），所以 FP8 的 TPOT 惩罚里含“失去 CUDA Graph”这一项；③SGLang 本机装不上（磁盘仅剩 2.4 GB），公开基准页网络不可达，SGLang 侧只做源码机制对照，未引用跨硬件公开数字。

---

## 1. 先给答案（后续每节都是对这些答案的证明）

1. **mini-sglang 完全没有量化**：无 `--kv-cache-dtype`（`--dtype` 只有 auto/float16/bfloat16/float32）、无任何 fp8/int8/int4/awq/gptq 代码路径（全仓库 Python 层 0 命中）、KV 池是一块单一 dtype 的 dense buffer（`kvcache/mha_pool.py:28-32`）。issue 3.1 要求的“BF16 与 FP8 两档”在 mini 上**只有 BF16 一档**。
2. **本任务自己实现了 FP8（e4m3）KV Cache 最小补丁**（per-(token, kv_head) 动态 scale + 未融合反量化 + 800 MiB bf16 staging 池），并用与 BF16 **完全同参**的口径实测：
   - **省显存是真的**：同样 10.13 GiB 预算下 KV 池从 94,886 → 184,021 tokens（**1.94×**）；4096 上下文最大并发 **23 → 44**（实测值恰好等于池容量除以 4096 后向下取整，容量墙被精确认证）。
   - **省时间是假的**：TTFT@4096 **74.06 → 97.53 ms（+31.7%）**，TPOT **8.79 → 25.85 ms（2.94×）**，conc=32 吞吐 267 → 98 tok/s（**0.37×**）。
   - **精度也掉了**：20 条 prompt greedy 续写，逐序列完全一致仅 **2/20（10%）**，token 级一致率 **123/640（19.2%）**，首 token 一致率 **17/20（85%）**。
   - **并且 CUDA Graph 直接失效**（补丁在 `init_capture_graph` 显式 raise），叠加 Task 6 实测的 3.6–4.5× 图收益，**未融合 FP8 在 decode 上是净亏**。
3. **20+ 种量化方法的差距在“能不能跑”的边界上是数量级（无穷大），在“跑得动”的工作点是系数级**：0.6B + bf16 + batch<=32 这个工作点上，瓶颈是 CPU launch 与 KV 容量，不是权重带宽——量化在这里几乎不改善 decode 稳态吞吐，只改善容量上限。
4. **Attention 后端 × CUDA Graph 矩阵 4 格全部实跑**（§6）：`fa` 与 `fa,fi` 在 sm89 上都能进图（TPOT 4.19× / 4.47×），且 hybrid 的 decode 数字与纯 `fi` 一致——证明 `HybridBackend` 只把 decode 交给 FlashInfer、`fa` 单后端 decode 慢约 10%（"Decode 友好选 fi"的实测依据）。SGLang 侧已演进出 24 个 backend choices + 3 个 CUDA Graph backend（full/breakable/disabled）+ per-phase 的 `--cuda-graph-max-bs-{decode,prefill}`：耦合深度差一个数量级，但**在 sm89 单卡 0.6B 这个工作点上，多出来的深度大部分用不上**。

---

## 2. 理论和源码学习

### 2.1 Mini 侧（KV Cache 量化）：一个开关都没有

| 证据 | 位置 | 说明 |
|---|---|---|
| `--dtype` 的 choices | `server/args.py:78-84` | 只有 `auto / float16 / bfloat16 / float32`，**没有 kv-cache-dtype** |
| KV 池 dtype 来源 | `engine/engine.py:57-63` → `kvcache/__init__.py:27-43` | `create_kvcache_pool(..., dtype=self.dtype)`，`self.dtype = config.dtype`（`engine.py:40`）——**KV dtype 永远等于权重 dtype** |
| 池子结构 | `kvcache/mha_pool.py:28-32` | 单一 `torch.empty((2, num_layers, num_pages, page_size, local_kv_heads, head_dim), dtype=dtype)`，**无 scale / zero-point / 元数据张量** |
| 写入路径 | `kvcache/mha_pool.py:45-56` | `store_kv` → `minisgl.kernel.store_cache` 原样写入，**无量化** |
| 全仓 grep | `python/` | `fp8`/`float8`/`e4m3`/`e5m2` **0 命中**；`int8`/`int4`/`awq`/`gptq`/`quant` 只命中 `attention/fi.py:91` 与 `attention/trtllm.py:46` 的 `torch.uint8` workspace 缓冲 |

上游对照（[_sglang-ref/mini-upstream-delta.md](_sglang-ref/mini-upstream-delta.md)）：mini-sglang 上游 main 停在 `9a91cfa`（2026-05-17），与本项目快照 121 个文件里 118 个字节级相同，**同样没有任何 KV 量化**。所以“截至上游 main 与本项目快照均无此能力”是有据的。

### 2.2 Mini 侧（权重量化）：加载即 `.to(dtype)`，GEMM 走原生 `F.linear`

加载链路：`engine/engine.py:52` `load_state_dict(self._load_weight_state_dict(config))` → `engine.py:139-146`：

```python
def _load_weight_state_dict(self, config: EngineConfig) -> Dict[str, torch.Tensor]:
    if config.use_dummy_weight:
        return {k: torch.randn_like(v, device=self.device) for k, v in self.model.state_dict().items()}
    else:
        return {k: v.to(self.dtype) for k, v in load_weight(config.model_path, self.device)}
```

- `models/weight.py:75-124` 的 `load_weight` 只做 **safetensors 流式读取 + TP 切分 + qkv/gate_up 合并 + MoE 专家堆叠**，没有任何反量化步骤；
- GEMM 路径 `layers/linear.py:31-32`：`F.linear(x, self.weight, self.bias)`，weight 恒为 bf16/fp16 稠密矩阵；
- **结论**：加载 AWQ/GPTQ 的 INT4 checkpoint 会在 `v.to(self.dtype)` 阶段把 int32 打包的权重做数值转换（语义完全错误，且不报错），或在 dtype 相关断言处失败。mini **不支持预量化权重**，也没有为它留任何接口。
### 2.3 SGLang 侧（KV Cache 量化）：8 个 dtype + 一条明确的性能警告

引自 [_sglang-ref/kv-quant.md](_sglang-ref/kv-quant.md)（`sgl-project/sglang@a51b0e2`）：

- `--kv-cache-dtype` 有 **8 个取值**（auto/fp8_e4m3/fp8_e5m2/fp4_e2m1 等），KV Pool 按 dtype 分派到不同底层类（含 scale 的分配与 `store_kv` 反量化路径，`mem_cache/memory_pool.py`）；
- **官方原文**（`docs/docs/advanced_features/quantized_kv_cache.mdx:11`）：
  > “performance can be extremely slow if dequantization is not fused with the attention kernel”
- 慢路径的代码证据：`mem_cache/memory_pool.py:2944-2976` 的 `dequantize_kv_tensor` 先把 FP8 反量化到 `dq_k`/`dq_v` workspace，再交给 attention——**这正是本任务 E2 补丁实现的形态**，SGLang 明确警告它会 extremely slow。

> **本任务的价值就在这里**：issue 只要求“读源码理解支持哪些格式”，而 mini 一种都不支持。所以我们把 SGLang 警告的那条慢路径**在 mini 上真实实现并测量**，用数字回答“到底慢多少、为什么慢、省下的显存能不能补回来”。

### 2.4 SGLang 侧（权重量化）：28 个注册键 + 三层抽象

引自 [_sglang-ref/weight-quant.md](_sglang-ref/weight-quant.md)：

- `layers/quantization/__init__.py` 的 `QUANTIZATION_METHODS` 有 **28 个 base 键**（CUDA 后端实际可用 29 键），FP8/INT8/AWQ/GPTQ/MXFP4/NVFP4/Marlin 系等；
- 三层抽象：`QuantizationConfig`（解析 checkpoint 的 `quantization_config`）→ `QuantizeMethodBase`（方法协议）→ 具体 GEMM 内核（`create_weights` / `apply` / `process_weights_after_loading`）；
- **AWQ/GPTQ 的演进**：issue 正文说“`awq_dequantize` 与 `gptq_gemm` 在 sgl_kernel 中有专门优化实现”。在本 SHA 上，`awq`/`gptq` 已**重构成 `layers/quantization/{awq,gptq}` 包**，内核调用点与旧教程里的单体函数名不同（详见简报），且**裸 `gptq` 在 CUDA 后端不可用**。写 4.5 时以简报为准，不照抄旧说法。

### 2.5 Mini 侧（Attention 后端）：`HybridBackend` 按 phase 分派，graph 钩子只给 decode

- 注册表 `attention/__init__.py:19-40`：`trtllm` / `fi` / `fa` 三个后端；
- 混合语法 `attention/__init__.py:57-64`：`--attn fa,fi` → `HybridBackend(prefill=fa, decode=fi)`；auto 分派在 `engine/engine.py:222-224`：sm100→`trtllm`，sm90→`fa,fi`，其余→`fi`（**4090 是 sm_89，命中 `fi`**）；`trtllm` 强制 page_size 属于 {16,32,64}（`engine.py:227`）；
- `HybridBackend`（`attention/base.py:36-63`）的 `forward`/`prepare_metadata` 按 `batch.is_prefill` 分派，而 **`init_capture_graph` / `prepare_for_capture` / `prepare_for_replay` 三个钩子只委托 `decode_backend`**——这是“CUDA Graph 只服务 decode”的结构性证据；
- 各后端如何参与捕获：
  - `fi`（`attention/fi.py:244-271`）：每个 bs 建一个 `CUDAGraphBatchDecodeWithPagedKVCacheWrapper`，`indptr_buffer`/`indices_buffer`/`last_page_len_buffer` 全部指向捕获期固定缓冲，**flashinfer 的 `plan` 在捕获期就做完**，重放前再用真实 metadata plan 一次；
  - `fa`（`attention/fa.py:139-171`）：用固定 `FACaptureData`，重放前把 `cu_seqlens_k`/`cache_seqlens`/`page_table` copy 进捕获缓冲；
  - 两者都要求 **metadata 是“静态缓冲 + 原地更新”**，这正是 Task 5 的 FP8 补丁（每步重算 page table + 重新 plan）**无法进图**的根本原因（§3.6）。

---

## 3. 4.1（必做）BF16 vs FP8 KV Cache：容量、TTFT、TPOT、并发、精度

### 3.1 实验口径（两组只有 KV 路径不同，其余逐项相同）

| 项 | 值 |
|---|---|
| 模型 | `Qwen/Qwen3-0.6B` 本地 snapshot `c1899de2…`（28 层 / 8 KV heads / head_dim 128 / vocab 151936） |
| 服务 flags（两组完全相同） | `--dtype bfloat16 --cache-type naive --memory-ratio 0.5 --cuda-graph-max-bs 0` |
| FP8 组额外环境变量 | `MINISGL_KV_FP8=1 MINISGL_KV_FP8_STAGING_TOKENS=204800` |
| 单请求 | in 4096 / out 128（`ignore_eos=True`、greedy、temperature=0），5 次取中位 |
| 并发 | in 4096 / out 16，level 1→64 递增，记录 `max_overlap` 与吞吐 |
| 客户端 | `/generate` SSE + requests 线程池（venv 无 httpx），TTFT=首个 data chunk，TPOT=相邻 chunk 间隔中位 |
| 复现脚本 | [e1_bf16.sh](task5-evidence/scripts/e1_bf16.sh) / [e2_fp8.sh](task5-evidence/scripts/e2_fp8.sh) / [t5_bench.py](task5-evidence/scripts/t5_bench.py) / [t5_lib.sh](task5-evidence/scripts/t5_lib.sh) |

> 选 `--cache-type naive` 是为了让容量完全由 `--memory-ratio` 决定、可复现；选 `--cuda-graph-max-bs 0` 是因为 FP8 路径进不了图（§3.6），两组必须同档才可比。

### 3.2 容量与显存：1.94× 是真的

| 口径 | BF16 | FP8(e4m3) | 比值 |
|---|---|---|---|
| 启动日志原文 | `Allocating 94886 tokens for KV cache, K + V = 10.13 GiB` | `Allocating 184021 tokens for KV cache, K + V = 10.13 GiB` | — |
| 每 token KV 字节 | 114,688 B（=2×28×8×128×2） | 59,136 B（=57,344 fp8 载荷 + 1,792 fp32 scale） | 1.9406× |
| KV 池容量（tokens） | 94,886 | 184,021 | **1.9406×** |
| staging 池（额外） | — | 800.0 MiB bf16（单层复用） | — |
| 服务进程显存（after_load） | 12,653 MiB | 13,495 MiB | 1.066× |
| **含 staging 的 tokens/GiB** | 9,366 | 16,867 | **1.80×** |

关键恒等式（**这是 4.1 最硬的结论**）：

```
BF16: 94886 / 4096 = 23.16  ->  实测最大并发 23
FP8 : 184021 / 4096 = 44.92  ->  实测最大并发 44
```

并发扫描（in 4096 / out 16，level 一直加到 64）里，两组都**在各自的理论容量处饱和**：BF16 从 level 24 起 `max_overlap` 卡在 23，FP8 从 level 48 起卡在 44（[e1-bf16-conc.json](task5-evidence/e1-bf16-conc.json) / [e2-fp8-conc.json](task5-evidence/e2-fp8-conc.json)）。也就是说：**最大并发 = KV 池容量除以单请求上下文后向下取整，一分不多**——量化直接把并发上限乘 1.94。

### 3.3 延迟与吞吐：省下的显存是用时间换的

| 指标（in 4096） | BF16 | FP8 | 变化 |
|---|---|---|---|
| TTFT 中位 | **74.06 ms** | **97.53 ms** | **+31.7%** |
| TPOT 中位（bs=1） | **8.79 ms** | **25.85 ms** | **2.94×** |
| 端到端延迟（out 128） | 1,190 ms | 3,381 ms | 2.84× |
| conc=32 吞吐 | 267.1 tok/s | 97.9 tok/s | **0.37×** |
| conc=1 吞吐 | 79.6 tok/s | 34.2 tok/s | 0.43× |

注意 **TTFT 也涨了 31.7%**：prefill 阶段每层都要把新写的 KV 量化一遍、再整段反量化进 staging 才能算 attention——**4096 token 的 prefill 每层多两次全量 KV 搬运**。
### 3.4 反量化到底贵在哪（E2b 微基准）

用 [t5_dequant_bench.py](task5-evidence/scripts/t5_dequant_bench.py) 单独量 `FP8MHAKVCache.dequant_to()`（一层、K+V 一起）：

| 每层处理的 slot 数 | 每层耗时 | 折算整步（×28 层） | 有效带宽 | 读/写字节 |
|---|---|---|---|---|
| 1,024 | 0.284 ms | 7.94 ms | 22.4 GB/s | 2.2 / 4.2 MB |
| 4,096 | 0.306 ms | 8.56 ms | 83.1 GB/s | 8.7 / 16.8 MB |
| 16,384 | 0.668 ms | 18.70 ms | 152.3 GB/s | 34.6 / 67.1 MB |
| 65,536 | 3.693 ms | 103.4 ms | 110.2 GB/s | 138.4 / 268.4 MB |

三个事实：

1. **未融合反量化的整步成本 7.9–8.6 ms**（4096 上下文），而 bf16 的 decode 前向本身只有约 2 ms（Task 6 实测 graph on 时 TPOT 1.93 ms，其中 GPU 占大部分）——**光反量化就比原前向还贵**；
2. **有效带宽只有 22–152 GB/s**，而 4090 D 峰值 1008 GB/s。gather（`buf[src]` 高级索引）+ fp32 scale 广播 + fp8→bf16 cast 这条纯 PyTorch 路径既不做向量化也不合并访存，**带宽利用率 2%–15%**；
3. 它还带来 **56 个额外 kernel/step**（28 层 × K/V）和每步一次 `torch.unique` + `int()` **设备同步**（`attention/fp8kv.py` 的 `prepare_metadata`）——在 graph 关闭时这些 CPU 成本直接暴露在 TPOT 里。

### 3.5 精度：e4m3 KV 不是免费的（E3 实测）

[t5_acc.py](task5-evidence/scripts/t5_acc.py)（离线 `LLM` API，20 条 prompt：8×128 + 6×1024 + 6×3072，greedy 续写 32 token）逐 token 对比 BF16 与 FP8：

| 指标 | 值 |
|---|---|
| 逐序列完全一致 | **2 / 20（10.0%）**（两条都是高度重复的输出） |
| token 级一致率 | **123 / 640（19.2%）** |
| 首 token 一致率 | **17 / 20（85%）** |
| 按输入长度分组的 token 一致率 | 128: 24/256（9.4%）；1024: 21/192（10.9%）；3072: 78/192（40.6%，含 2 条完全一致） |

解读（重要，别读成“FP8 完全不能用”）：greedy 解码是**混沌**的——一个 token 翻转后整条序列的发散会让后续一致率趋 0，所以 token 级一致率被发散效应压低；**首 token 一致率 85%** 才是更公平的“单步质量”度量。结合早期测得的 round-trip 相对 L2 误差（per-head scale 2.58%、无 scale 2.66%），e4m3 的 3 位尾数（单元素最大相对误差 6.25%）足以在 0.6B 这种小模型上翻转约 15% 的首 token。

### 3.6 未融合路径与 CUDA Graph 互斥（补丁的硬限制）

`attention/fp8kv.py` 在三个 graph 钩子上**直接 raise**：

```python
def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
    raise RuntimeError(
        "FP8KVBackend: the unfused gather/dequant/remap path rewrites the page table "
        "and the flashinfer plan every step, so it cannot be captured into a CUDA graph; "
        "re-run with --cuda-graph-max-bs 0")
```

原因是结构性的：`fi` 后端的图捕获要求 metadata 是静态缓冲 + 原地更新（§2.5），而 FP8 路径每步都要 `torch.unique(phys)` 重算页表重映射、重建 staging page table、对每个 bs 的 wrapper 重新 `plan`——**捕获期固定的 indices/indptr 每步都在变**。

把 Task 6 的图收益数据接上来：

| 配置 | Decode TPOT（bs=1） |
|---|---|
| BF16 + graph off（本任务） | 8.79 ms |
| BF16 + graph 32（Task 6 实测） | 1.93 ms |
| FP8 + graph off（本任务） | 25.85 ms |
| FP8 + graph 32 | **不可能**（补丁 raise） |

**结论：未融合 FP8 的净惩罚约等于 2.94×（反量化）串联失去 4.47× 的图收益，合计约 13×**（两个乘子是串联关系，不是相加；这是本工作点上 FP8 KV 的真实账单）。

---

## 4. 4.2（必做）20+ 种量化方法 vs mini 的简单路径：何时差出数量级

| 场景 | mini 现状 | SGLang | 差距性质 |
|---|---|---|---|
| 24 GB 卡跑 70B 级模型 | 加载即 OOM，**无法运行** | AWQ/GPTQ INT4 权重显存除以 4，可跑 | **数量级（0 vs 可用）** |
| 长上下文 + 高并发（KV 占满） | KV 只能 bf16，并发封顶在池容量除以 ctx | FP8 KV → 容量 1.8–1.94×，且 kernel 内融合反量化不掉速 | **系数级（约 2× 容量）** |
| 新硬件/新格式（NVFP4、MXFP8、FP4 block scale） | 无路径，等上游 | 注册表直接挂新内核 + `QuantizationConfig` 分派 | **有/无之差** |
| 小模型 + 短上下文 + 低并发（本任务 0.6B） | bf16 足够 | 量化收益小，反量化开销可能倒亏（本任务实测 2.94×） | **几乎无差距，甚至为负** |

**机制上的分界**：SGLang 的 28 个注册键不是“功能列表”，而是**“每一个（格式 × 硬件 × kernel）组合都有专门实现”**。当某个组合的最优内核不存在时（mini 的全部组合），量化就从“加速手段”退化成“显存换算手段”，而且换算本身还要付反量化的过路费。数量级差距只出现在**显存墙边界**（能不能跑）；在墙内，差距是系数级，且可能被反量化开销吃掉。

---

## 5. 4.3（可选，已做）KV16→KV8：50% 理论值 vs mini 实测值的差距归因

| 层级 | 数值 | 损失来源 |
|---|---|---|
| 理论（仅载荷减半） | **2.00×** | — |
| 加 fp32 scale（per-token per-kv-head） | **1.9406×** | scale = 2×28×8×4 B = 1,792 B/token，把“省下的 57,344 B”吃掉 3.1% |
| 加 staging 池（未融合读路径，800 MiB） | **1.80×** | 读路径要把整个工作集的**一层** bf16 KV 物化出来；它随“并发 × 上下文”线性涨，不随层数涨 |
| 实测最大并发 | **23 → 44 = 1.913×** | 与 1.9406× 差在页粒度取整 |

**答案：差距主要来自反量化融合缺失，但不止一项。** 拆开说：

1. **显存侧的 3.1% 损失来自 scale 精度选择**（fp32 per-head）。换成 per-tensor 或 fp16 scale 可以再抠回一半，但会进一步压精度（§3.5 显示精度本来就已经吃紧）；
2. **速度侧的损失 100% 来自融合缺失**：SGLang 的 fp8 attention kernel 直接在 kernel 内读 fp8 并用 scale 反量化，**不落地 bf16**；mini 的补丁必须落地，于是多出 8.6 ms/step 的搬运（§3.4）和 800 MiB 常驻 staging；
3. **额外损失来自 CUDA Graph 断裂**（§3.6）：这是“未融合”的间接后果——重算页表破坏了捕获前提，代价 4.47×，比反量化本身的 2.94× 还大；
4. 若按 SGLang 文档的“约 50%”指**整卡**显存：本机 KV 19.24 GiB（memory-ratio 0.9 时）→ 9.62 GiB，但权重 + 运行时约 2.1 GiB 不变，整卡节省约 **9.6/21.3 ≈ 45%**（`--memory-ratio 0.5` 口径下 KV 10.13 → 5.2 GiB，整卡节省约 37%）。**“50%”是 KV 分量口径，不是整卡口径**，引用时要说清。
---

## 6. 4.4（可选，已做）后端选择 × CUDA Graph 策略对照表

E4 实测（[e4bench-run.log](task5-evidence/e4bench-run.log)，脚本 [_run_e4bench.sh](task5-evidence/scripts/_run_e4bench.sh)）+ 源码分析。所有单元格都是 vm-60 实跑（`--attn {fa, fa,fi}` × `--cuda-graph-max-bs {0,32}`，in 128 / out 64 / reps 3 / conc 1,8，`--cache-type naive --memory-ratio 0.5`）：

| 后端 | graph 档 | server | 图捕获 | TTFT bs=1 | **TPOT bs=1** | **TPOT bs=8** | tok/s bs=1 | tok/s bs=8 |
|---|---|---|---|---|---|---|---|---|
| `fa` | 0 | 起 | — | 23.41 ms | 8.93 ms | 9.85 ms | 106.8 | 768.1 |
| `fa` | 32 | 起 | 7 张 `[1,2,4,8,16,24,32]` | 15.38 ms | **2.13 ms** | **2.60 ms** | 410.3 | 2544.5 |
| `fa,fi` | 0 | 起 | — | 23.14 ms | 8.61 ms | 9.46 ms | 111.3 | 797.0 |
| `fa,fi` | 32 | 起 | 7 张 | 15.50 ms | **1.93 ms** | **2.25 ms** | 449.9 | 2843.0 |
| `fi`（Task 6 同机实测，auto 默认） | 0 / 32 | 起 | 7 / 19 张 | 22.43 / 15.40 ms | 8.61 / **1.93 ms** | 9.31 / 2.29 ms | 114.7 / 491.5 | 837.9 / 3169.4 |
| `trtllm` | — | 未测 | — | — | — | — | — |

三条从矩阵里读出来的结论：

1. **FA 后端在 sm89 上完全可以进 CUDA Graph**：`fa + graph32` 捕获 7 张图、冒烟通过、TPOT 从 8.93 → 2.13 ms（**4.19×**）——它靠的是固定 `FACaptureData` + 重放前 copy `cu_seqlens_k`/`cache_seqlens`/`page_table`（`attention/fa.py:139-171`）。所以"后端选择"与"能否用图"在 mini 里是**解耦**的，这与 SGLang 把二者绑成 backend 属性（full/breakable/disabled）是两种设计。
2. **hybrid 的 decode 就是 fi**：`fa,fi + graph32` 的 TPOT（1.93/2.25 ms）与纯 `fi + graph32`（Task 6 实测 1.93/2.29 ms）**几乎一致**，证明 `HybridBackend` 只把 decode 交给 fi（`base.py:36-63`），prefill 换 FA 不改变 decode 数字；反过来 `fa` 单后端的 decode（2.13 ms）比 fi 的 paged decode（1.93 ms）慢约 10%——**这就是"Decode 友好选 FlashInfer"的实测依据**。
3. **prefill 侧 FA vs fi 的差别在短输入下很小**（TTFT 23.4 vs 23.1 ms，in 128）；FA 的优势要在长 prefill 才显现，本矩阵未覆盖（留作后续）。

> 踩坑记录（值得写进卡点）：E4-lite 第一版四个配置共用一个端口，`distributed_addr = tcp://127.0.0.1:{port+1}`（`engine/config.py`）在下一组启动时 **EADDRINUSE**，导致 `fa + graph32` 那格假失败。改成每配置独立端口后才拿到真实结果——**“失败”先查端口，再查内核**。

**mini 与 SGLang 的耦合深度差异**（引 [_sglang-ref/attn-backend-cudagraph.md](_sglang-ref/attn-backend-cudagraph.md)）：

| 维度 | mini | SGLang@a51b0e2 |
|---|---|---|
| backend 数量 | 3（fa/fi/trtllm） | **24 个 choices** |
| prefill/decode 分离 | `--attn fa,fi` 一个参数 | `--prefill-attention-backend` / `--decode-attention-backend` 独立 |
| CUDA Graph 与后端的关系 | 6 个钩子方法 | 3 个专用 graph hook + 可插拔 backend（full / breakable / disabled） |
| graph 粒度 | 一个全局 `GraphRunner`，bs 列表 `[1,2,4]+range(8,N+1,8)` | per-phase Runner，capture bs 生成函数 `cuda_graph_hook.py:534-566`（decode 三分支，投机场景更密） |
| max-bs 配置 | `--cuda-graph-max-bs`（默认按显存 160/256） | `--cuda-graph-max-bs-{decode,prefill}`（默认 None → 按实际 batch 自动） |
| prefill 是否进图 | 否（`can_use_cuda_graph` 硬编码 `is_decode`） | 是（`breakable` backend + piecewise 语义；旧 `tc_piecewise` 已删除） |

**读法**：mini 的耦合是“**一个 decode 图跑通就行**”，SGLang 是“**每种 phase × 每种 backend 都有图策略**”。差距在覆盖度不在单图性能——本机实测 mini 的 fi 图已经拿到 3.6–4.5×，SGLang 多出来的深度（verify/draft 图族、piecewise prefill、更密 bucket）要等投机解码与更大 batch 才兑现。

---

## 7. 4.5（可选，已做）mini 支持 AWQ/GPTQ 的话，怎么设计实现

mini 现状（§2.2）：`load_weight` 只认 safetensors 稠密权重，`.to(dtype)` 之后直接进 `F.linear`。要支持 AWQ/GPTQ，最小改动集如下（按代价排序）：

### 7.1 权重加载层：认识 INT4 checkpoint

| 步骤 | 内容 | 落点 |
|---|---|---|
| 读量化配置 | `config.json` 的 `quantization_config`（`quant_method: awq`/`gptq`、`bits`、`group_size`、`zero_point`、`version`） | `models/weight.py:75` 之前加分派 |
| 解 int32 打包 | AWQ：`qweight [out, in/8]` int32，每字 8×4bit，打包顺序按 `version`（GEMM/AKV）不同；GPTQ：`qweight [in/8, out]` + `g_idx`（None 表示 act_order off） | 新增 `models/dequant.py` |
| 拆 scale/zero | AWQ `scales [out, in/gs]` fp16 + `qzeros [out, in/gs]` int32 打包；GPTQ `scales [in/gs, out]` + `qzeros` 同构 | 同上 |
| TP 切分兼容 | `_shard_tensor`（`weight.py:34-52`）按 out 维切（AWQ）/ in 维切（GPTQ row-parallel）——**量化权重的切分必须在反量化之前按 pack 边界对齐 group**，否则组内 scale 错位 | `models/weight.py` |

### 7.2 GEMM 路线（两条，建议先做 A）

- **路线 A（最小可用，1–2 天）**：加载时一次性反量化成 bf16 常驻，GEMM 仍走 `F.linear`。**收益只有 checkpoint 体积除以 4 + 下载/落盘省 75%，运行期显存与带宽和 bf16 一样**——适合“先把格式跑通”。
- **路线 B（生产等价，1–2 周）**：权重以 INT4 常驻，`forward` 里融合 dequant + GEMM。三个选择：调 `sgl_kernel` 的 awq/gptq 内核（SGLang 就是这么做的，见 [_sglang-ref/weight-quant.md](_sglang-ref/weight-quant.md)）；写 Triton kernel（block-scale 反量化 + `tl.dot`）；Marlin 系内核。**只有 B 才能拿到“权重带宽除以 4 → decode 访存受限场景约 2–4×”的收益。**

### 7.3 与 mini 现有结构的接入点

- `layers/linear.py:13-32` 的 `_LinearTPImpl`：把 `self.weight` 从“bf16 稠密”改成“量化权重 + scale/zero”，`forward` 分派到 dequant-GEMM；TP 的各子类（`LinearReplicated` / `LinearColParallelMerged` / `LinearQKVMerged` / `LinearRowParallel` / `LinearOProj`）要分别处理 pack 边界；
- `models/weight.py:100-109` 的 qkv/gate_up 合并逻辑：AWQ 的 qkv 合并必须在**反量化后**做（三个矩阵的 scale/zero 不同），不能像 bf16 那样 `torch.cat`；
- 显存账：0.6B INT4 约 0.35 GB vs bf16 1.2 GB；7B INT4 约 3.5 GB（4090 可跑）vs bf16 14 GB（勉强）；70B INT4 约 35 GB（需 TP2）vs bf16 140 GB（不可行）。**“能不能跑”的翻转点就在这。**
---

## 8. 复现、证据与卡点

### 8.1 一键复现（vm-60）

```bash
# 环境（JIT kernel 需要 CUDA_HOME + ninja + g++-11；离线模型必须用本地 snapshot 路径）
export CUDA_HOME=$HOME/cuda-home/usr/local/cuda-12.8 CXX=/usr/bin/g++-11
export PATH=$HOME/mini-sglang/.venv/bin:$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TVM_FFI_CACHE_DIR=$HOME/.cache/tvm-ffi
MODEL=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca

# E1 BF16 基线
flock -w 3600 ~/tt56_gpu.lock bash ~/minisgl-task5-work/e1_bf16.sh
# E2 FP8（源码副本 + PYTHONPATH 覆盖，~/mini-sglang 不动）
export PYTHONPATH=$HOME/minisgl-task5-work/python
flock -w 3600 ~/tt56_gpu.lock bash ~/minisgl-task5-work/e2_fp8.sh
# E2b 反量化微基准 / E3 精度 / E4-lite 后端矩阵
flock -w 600 ~/tt56_gpu.lock bash ~/_run_dq.sh
flock -w 2400 ~/tt56_gpu.lock bash ~/_run_acc2.sh
flock -w 3000 ~/tt56_gpu.lock bash ~/_run_e4bench.sh    # 后端 x 图矩阵（4 格）
```

### 8.2 证据清单

| 文件 | 内容 |
|---|---|
| [e1-bf16-run.log](task5-evidence/e1-bf16-run.log) / [e1-bf16-server.log](task5-evidence/e1-bf16-server.log) | BF16 基线：池容量、TTFT/TPOT、并发扫描 |
| [e2-fp8-run.log](task5-evidence/e2-fp8-run.log) / [e2-fp8-server.log](task5-evidence/e2-fp8-server.log) | FP8 同参对照（含 staging 池日志） |
| [e1-bf16-conc.json](task5-evidence/e1-bf16-conc.json) / [e2-fp8-conc.json](task5-evidence/e2-fp8-conc.json) | 并发扫描结构化结果（`max_overlap` 饱和点） |
| [e2b-dequant-bench.log](task5-evidence/e2b-dequant-bench.log) | 反量化微基准（4 个上下文长度 × 带宽） |
| [e3-acc-bf16.log](task5-evidence/e3-acc-bf16.log) / [e3-acc-fp8.log](task5-evidence/e3-acc-fp8.log) / [e3-acc-cmp.log](task5-evidence/e3-acc-cmp.log) | 精度对照（20 例逐 token） |
| [e4bench-run.log](task5-evidence/e4bench-run.log) + `bench_*.json` / `benchc_*.json` | 后端 × CUDA Graph 矩阵（4 格全部实跑） |
| [e4lite-run.log](task5-evidence/e4lite-run.log) / [e4final-run.log](task5-evidence/e4final-run.log) | 前几次尝试的失败现场（端口冲突），留作卡点证据 |
| [kv_fp8.patch](task5-evidence/kv_fp8.patch) | FP8 补丁（6 个文件：env / kvcache / mha_pool / engine / attention 新模块） |
| [provenance.md5](task5-evidence/provenance.md5) | 源码 + 脚本 + 日志 + 图的 md5 指纹 |

### 8.3 卡点（如实记录）

| # | 卡点 | 处理 |
|---|---|---|
| 1 | mini 无 FP8 KV，issue 3.1 无法“直接跑” | 自研最小补丁（§3），但必须声明：**这是“未融合”实现，不是 SGLang 那种 kernel 内融合** |
| 2 | 补丁路径与 CUDA Graph 互斥 | `init_capture_graph` 显式 raise 并留下原文；改用 graph off 同参对照，把“失去图收益”单列成一项（§3.6） |
| 3 | staging 池 800 MiB 常驻，使 FP8 的整卡收益从 1.94× 降到 1.80× | 在 §5 逐层归因，不粉饰 |
| 4 | `t5_acc.py` 最初用 repo id，transformers 4.57 的 `_patch_mistral_regex` 在 `HF_HUB_OFFLINE=1` 下仍联网 → `OfflineModeIsEnabled` | 改用本地 snapshot 绝对路径（与 server 路径一致） |
| 5 | JIT kernel 需要 `CUDA_HOME` + `ninja` + `g++-11`，否则 `Could not find CUDA installation` | 复用 Task 3 的 env 配方（`t5_lib.sh`） |
| 6 | E4-lite 前三版都踩端口坑：①四配置共用一个端口 → `distributed_addr`（port+1）EADDRINUSE；②`pkill -f "minisgl --model"` 只杀 scheduler，**uvicorn 前端与 multiprocessing 子进程变孤儿继续占端口**；③`t5_bench.py` 的参数是 `--url`/`--levels` 不是 `--port`/`--concs`，导致两次"无输出"假失败 | 最终版用"按端口持有者 PID kill + 正确 CLI"（§6 矩阵即为最终版数据）；失败现场保留在 e4lite-run.log / e4final-run.log |
| 7 | SGLang 装不上（磁盘 2.4 GB）、公开基准页 HTTP 000 | SGLang 侧只做源码机制对照 + 标注假设的估算，**未引用任何跨硬件公开数字** |
| 8 | 未跑“fused fp8 attention”路线（flashinfer `kv_data_type=fp8` / sgl_kernel fp8 attention） | 留作后续：若 flashinfer 0.5.3 在 sm89 支持 fp8 paged KV，可把 §3.4 的 2.94× 直接消掉，只剩精度账 |

### 8.4 一句话心得

> **量化在 mini 上不是“加个开关”，而是“换一条数据通路”。** 这个 Task 最大的收获是看清代价的结构：FP8 把 KV 字节砍半（容量 ×1.94，实测最大并发 23→44），但未融合的反量化要落地一份 bf16（+800 MiB、+8.6 ms/step），还把 CUDA Graph 的 4.47× 一起弄丢——**三项代价全部来自“不在 kernel 内融合”这一件事**。所以 SGLang 文档那句 “dequantization is not fused with the attention kernel → extremely slow” 不是免责声明，而是可以拆解成容量、带宽、kernel 数、图捕获四个数字的工程判断。反过来说，**如果 kernel 内融合做得到，FP8 KV 就只剩容量收益和精度账**——而精度账（首 token 85%、token 级 19.2%）提醒我们：e4m3 的 3 位尾数在 0.6B 小模型上并不宽裕，per-head scale 已经是下限，再压精度就得换 block-scale 或 e5m2。