# Task 5 打卡：量化推理与 Attention 后端优化（#22）

> 微信群昵称：empty
> GitHub ID：wsm000
> 环境：云 GPU（内网 Linux GPU 机 vm-60，RTX 4090 D 24 GiB，驱动 570.211.01 / CUDA 12.8；本地 Windows 无独显，仅源码研究与文件中转）
> 系统：Linux（Ubuntu 22.04.5 LTS），Python 3.10.12 / torch 2.9.1+cu128 / flashinfer 0.5.3
> AI 占比 vs 人工占比：70:30（机制分析、源码逐行核对、补丁设计与结论人工整理；实验脚本与初稿文本 AI 辅助）
> 任务项编号：4.1 / 4.2 / 4.3 / 4.4 / 4.5（全部完成；4.1 含自研 FP8 补丁实测）
> 当前卡点：mini 原生无 FP8 KV，本任务 FP8 数据来自**自研最小补丁（未融合反量化）**；该路径与 CUDA Graph 互斥；SGLang 本机装不上、公开基准页网络不可达，故 SGLang 侧只做源码机制对照。

---

## 2.1 / 2.2 Mini 侧：量化支持 = 0（源码结论）

- **KV Cache 量化**：`--dtype` 只有 `auto/float16/bfloat16/float32`（`server/args.py:78-84`）；KV 池 dtype 直接取权重 dtype（`engine/engine.py:57-63` → `kvcache/__init__.py:27-43`）；池子是一块单一 dtype dense buffer（`kvcache/mha_pool.py:28-32`），无 scale/zero-point；全仓 Python 层 `fp8|float8|e4m3|e5m2` **0 命中**。
- **权重量化**：`engine.py:139-146` 加载后直接 `v.to(self.dtype)`，GEMM 走 `F.linear`（`layers/linear.py:31-32`）。**不支持 AWQ/GPTQ checkpoint**。
- 上游对照：mini-sglang main 停在 `9a91cfa`（2026-05-17），与本项目快照 118/121 文件字节级相同，同样无量化。

## 4.1（= 3.1）BF16 vs FP8 KV Cache：容量翻倍，时间倒贴

**前提**：mini 只有 BF16 一档，所以本任务**自己实现了 FP8(e4m3) KV Cache 最小补丁**（per-(token,kv_head) 动态 scale + 未融合反量化 + bf16 staging 池，补丁与日志全部归档），两组 flags 完全相同（`--dtype bfloat16 --cache-type naive --memory-ratio 0.5 --cuda-graph-max-bs 0`），只差 KV 路径。

| 口径 | BF16 | FP8(e4m3) | 变化 |
|---|---|---|---|
| KV 池容量（同 10.13 GiB 预算） | 94,886 tokens | 184,021 tokens | **1.94×** |
| 每 token KV 字节 | 114,688 B | 59,136 B（含 1,792 B fp32 scale） | 1.94× |
| **4096 上下文最大并发（实测 max_overlap）** | **23** | **44** | **1.91×** |
| TTFT@4096（中位） | 74.06 ms | 97.53 ms | **+31.7%** |
| TPOT（bs=1，中位） | 8.79 ms | 25.85 ms | **2.94×** |
| conc=32 吞吐 | 267 tok/s | 98 tok/s | **0.37×** |
| greedy 续写逐序列一致 | 基准 | 2/20（10%）；token 级 19.2%；首 token 85% | 精度代价 |

**最硬的一条**：实测最大并发恰好等于 ⌊KV 池容量 / 4096⌋（BF16 94886/4096=23.16→23；FP8 184021/4096=44.92→44）——**并发上限就是容量墙，量化直接把它乘 1.94**。

**代价的结构**（E2b 微基准 + Task 6 图数据）：

1. 未融合反量化整步 **7.9–8.6 ms**（4096 上下文，28 层），而 bf16 前向本身约 2 ms——**光反量化就比原前向贵**；有效带宽仅 22–152 GB/s（4090 D 峰值 1008 GB/s，利用率 2%–15%），另有 56 个额外 kernel/step 和每步一次 `torch.unique` 设备同步；
2. staging 池 **800 MiB bf16 常驻**，把整卡层面的容量收益从 1.94× 压到 1.80×；
3. **CUDA Graph 直接失效**（补丁在 `init_capture_graph` 显式 raise：每步重算页表 + 重新 plan，破坏“静态缓冲 + 原地更新”的捕获前提）。接 Task 6 实测：BF16 graph on 的 TPOT 是 1.93 ms，所以**未融合 FP8 的净惩罚约 2.94×（反量化）串 4.47×（失去图收益）≈ 13×**。

## 4.2 20+ 量化方法 vs mini 简单路径：何时数量级

| 场景 | 差距 |
|---|---|
| 24 GB 跑 70B 级 | mini 加载即 OOM（0）；SGLang INT4 权重显存 ÷4 可跑 → **数量级（有/无）** |
| 长上下文 + 高并发 | mini 并发封顶 ⌊池/ctx⌋；SGLang FP8 KV 容量 ×2 且 kernel 内融合反量化 → **系数级（约 2×）** |
| 新格式（NVFP4/MXFP8/FP4 block-scale） | mini 无路径；SGLang 注册表 + `QuantizationConfig` 分派 → **有/无之差** |
| 小模型短上下文（本任务 0.6B） | 基本无差距，反量化开销甚至倒亏（实测 2.94×） |

结论：**数量级差距只出现在显存墙边界（能不能跑）**；墙内是系数级，且可能被反量化开销吃掉。SGLang 的 28 个注册键本质是“每个（格式 × 硬件 × kernel）组合都有专门实现”，而不是功能数量。

## 4.3 KV16→KV8：理论 50% vs 实测 1.94×/1.80× 的归因

| 层级 | 数值 | 损失来源 |
|---|---|---|
| 理论（载荷减半） | 2.00× | — |
| + fp32 per-(token,kv-head) scale | 1.9406× | scale 1,792 B/token，吃掉 3.1% |
| + 800 MiB staging（未融合读路径） | 1.80× | 读路径要物化整个工作集的“一层” bf16 KV |
| 实测最大并发 | 1.913× | 页粒度取整 |

**差距主要来自反量化融合缺失**：速度侧损失 100% 来自它（SGLang 的 fp8 attention 在 kernel 内读 fp8 并用 scale 反量化，不落地 bf16）；显存侧另有 3.1% 来自 scale 精度选择。附带效应是 CUDA Graph 断裂（代价 4.47×，比反量化本身还大）。另注意：SGLang 文档的“约 50%”是 **KV 分量口径**，本机整卡口径约 45%（weights 2.1 GiB 不变）。

## 4.4 后端选择 × CUDA Graph 策略对照表（4 格全部 vm-60 实跑）

| 后端 | graph | TTFT bs=1 | TPOT bs=1 | TPOT bs=8 | tok/s bs=1 | tok/s bs=8 |
|---|---|---|---|---|---|---|
| `fa` | 0 | 23.41 ms | 8.93 ms | 9.85 ms | 106.8 | 768.1 |
| `fa` | 32 | 15.38 ms | **2.13 ms（4.19×）** | 2.60 ms | 410.3 | 2544.5 |
| `fa,fi` | 0 | 23.14 ms | 8.61 ms | 9.46 ms | 111.3 | 797.0 |
| `fa,fi` | 32 | 15.50 ms | **1.93 ms（4.47×）** | 2.25 ms | 449.9 | 2843.0 |
| `fi`（Task 6 同机） | 0 / 32 | 22.43 / 15.40 ms | 8.61 / 1.93 ms | 9.31 / 2.29 ms | 114.7 / 491.5 | 837.9 / 3169.4 |

三条结论：①**FA 在 sm89 上能进图**（`fa+graph32` 捕获 7 张、TPOT 4.19×），靠固定 `FACaptureData` + 重放前 copy metadata（`attention/fa.py:139-171`）——mini 里“后端选择”与“能否用图”是**解耦**的；②**hybrid 的 decode 就是 fi**：`fa,fi+graph32` 与纯 `fi+graph32` 数字一致，而 `fa` 单后端 decode 慢约 10%——“Decode 友好选 FlashInfer”的实测依据；③prefill 侧 fa vs fi 在短输入下 TTFT 几乎无差。

**mini vs SGLang 耦合深度**（SGLang 侧引自 `_sglang-ref/attn-backend-cudagraph.md`，pin `@a51b0e2`）：

| 维度 | mini-sglang | SGLang@a51b0e2 |
|---|---|---|
| backend 数量 | 3（fa / fi / trtllm） | **24 个 choices** |
| prefill/decode 分离 | `--attn fa,fi` 一个参数（`HybridBackend`） | `--prefill-attention-backend` / `--decode-attention-backend` 独立 |
| 图与后端耦合 | 6 个钩子，hybrid 只捕获 decode 后端（`base.py:50-63`） | 3 个专用 graph hook + 可插拔 backend（full / breakable / disabled） |
| 图粒度 | 一个全局 `GraphRunner`，bs 列表 `[1,2,4]+range(8,N+1,8)` | per-phase Runner，capture bs 生成 `cuda_graph_hook.py:534-566`（投机场景更密） |
| max-bs 配置 | `--cuda-graph-max-bs`（默认按显存 160/256） | `--cuda-graph-max-bs-{decode,prefill}`（默认 None → 按实际 batch） |
| prefill 进图 | 否（`can_use_cuda_graph` 硬编码 `is_decode`） | 是（`breakable` + piecewise；旧 `tc_piecewise` 已删除） |

读法：mini 是“**一个 decode 图跑通就行**”，SGLang 是“**每种 phase × 每种 backend 都有图策略**”——差在覆盖度不在单图性能；多出来的深度（verify/draft 图族、piecewise prefill）要等投机解码与更大 batch 才兑现。

## 4.5（= 3.2）mini 支持 AWQ/GPTQ 的话怎么设计

mini 现状：`load_weight` 只认 safetensors 稠密权重 + `.to(dtype)` + `F.linear`，**不支持**。最小设计：

1. **权重加载层**：读 `config.json` 的 `quantization_config`（`quant_method/bits/group_size/zero_point/version`）→ 解 int32 打包（AWQ `qweight[out,in/8]`、GPTQ `qweight[in/8,out]`+`g_idx`）→ 拆 `scales`/`qzeros`（同样是 int32 打包）→ TP 切分必须在反量化前按 pack 边界对齐 group。落点 `models/weight.py:75` 前加分派 + 新增 `models/dequant.py`。
2. **GEMM 两条路线**：A（1–2 天）加载时一次性反量化成 bf16 常驻，收益只有 checkpoint ÷4；B（1–2 周）INT4 常驻 + 融合 dequant-GEMM（调 sgl_kernel 的 awq/gptq 内核，或 Triton/Marlin），**只有 B 能拿到权重带宽 ÷4 的收益**。
3. **接入点**：`layers/linear.py:13-32` 的 `_LinearTPImpl` 改权重表示；`models/weight.py:100-109` 的 qkv/gate_up 合并必须放到反量化之后（三个矩阵 scale/zero 不同，不能 `torch.cat`）。
4. **显存账**：0.6B INT4 ≈ 0.35 GB（vs bf16 1.2 GB）；7B ≈ 3.5 GB（4090 可跑）；70B ≈ 35 GB（需 TP2，vs bf16 140 GB 不可行）——**“能不能跑”的翻转点就在这里**。

## 证据

笔记 [Mini-SGLang第二期-Task5-打卡笔记.md](Mini-SGLang第二期-Task5-打卡笔记.md)；证据 [task5-evidence/](task5-evidence/)（8 份原始日志 + 2 组 JSON + 12 个脚本 + kv_fp8.patch + provenance.md5）；SGLang 侧引用 [_sglang-ref/](_sglang-ref/)（9 份简报，行号来自 `sgl-project/sglang@a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2` 实抓文件）。`~/mini-sglang` 源码零修改，FP8 跑在源码副本 + `PYTHONPATH` 覆盖上。

**截图**（位于 `task5-evidence/figures/`）：①BF16/FP8 池容量与显存账 ②TTFT/TPOT/并发对照 ③反量化微基准带宽 ④精度对照 ⑤后端 × CUDA Graph 矩阵 ⑥打卡总览。