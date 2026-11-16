# Task 6 打卡：投机解码、CUDA Graph 与综合压测（#23）

> 微信群昵称：empty
> GitHub ID：wsm000
> 环境：云 GPU（内网 Linux GPU 机 vm-60，RTX 4090 D 24 GiB，驱动 570.211.01 / CUDA 12.8；本地 Windows 无独显，只做源码研究与文件中转）
> 系统：Linux（Ubuntu 22.04.5 LTS，kernel 6.8.0-138），Python 3.10.12 / torch 2.9.1+cu128 / flashinfer 0.5.3
> AI 占比 vs 人工占比：70:30（机制分析、源码逐行核对与结论人工整理；实验脚本与初稿文本 AI 辅助）
> 任务项编号：4.1（投机解码确认 + SGLang 生态表）、4.2（CUDA Graph 扫批）、4.3（综合压测）、4.4（归因报告）
> 当前卡点：SGLang 本机装不上（磁盘只剩 2.4 GB），公开基准页网络不可达（HTTP 000），故 SGLang 侧只做「源码机制 + 标注假设的量级估算」，未引用任何跨硬件公开数字。

---

## 4.1 投机解码：mini-sglang **没有**（源码 + 运行时双重取证）

**结论：本项目快照（2026-10-25）及上游 main（`9a91cfa`，2026-05-17）均无投机解码。**

- **静态证据**：`grep -rniE "draft|speculat|eagle|medusa|ngram" python/minisgl --include=*.py` 仅命中 `scheduler/scheduler.py:205,228` 两行注释，且那是 **overlap scheduling 的「提前一 token 回复抑制」**（深度恰为 1），不减少前向次数；`grep -rniE "rollback|free_last|truncate" python/minisgl/kvcache` **0 命中**——没有 draft KV 回滚接口。
- **运行时证据**（forward-tape 探针，monkey-patch `Engine.forward_batch`，**零源码修改**）：4 请求 × max_tokens=8 → 共 8 次前向（1 次 prefill + 7 次 decode），**每次 decode 前向返回 token 数恒等于 batch size**（每请求恰好 1 个），`tape=ONE-TOKEN-PER-FORWARD`，无 draft/verify 相位。

**SGLang 生态对照表**（引自 `sgl-project/sglang@a51b0e2`，pin 见下）：

| 算法 | 草稿来源 | 验证方式 | draft KV 处理 |
|---|---|---|---|
| EAGLE / EAGLE3 | 独立 EAGLE 小模型（`--speculative-draft-model-path`），topk>1 为树状 | target 一次前向验证整棵树（tree attention mask） | 有 draft KV，accept 后只搬 accepted path 到 target pool |
| NEXTN（MTP） | **不是独立枚举，是 EAGLE 的 CLI 别名**（`_RESERVED_ALIASES`，`spec_registry.py:183`） | 同 EAGLE | 同 EAGLE |
| STANDALONE | 普通小 LLM，链式（topk=1） | 复用 EAGLE V2 worker 的 verify 路径 | 有（独立 pool） |
| NGRAM | **无模型**，n-gram 缓存查表 | 树验证，但树只存在于 verify mask 里 | **无 draft KV**（`has_draft_kv()=False`） |
| DFLASH / DSPARK | 独立 draft checkpoint，块/窗口式 | 块验证 / ragged verify | 有，可单独指定 `--speculative-draft-kv-cache-dtype` |
| UNO | **target 模型的 LoRA adapter**（`--uno-lora-path`） | EAGLE verify 路径 | 有 |

关键机制：SGLang 用 `kv_allocated_len` / `kv_committed_len` **分离**实现 draft KV 可丢弃——`allocate_spec_decode` 只扩不 commit（`schedule_batch.py:355-358`），accept 后 `commit_decode(n_correct+1)`（`:369-371`）。这正是 mini 缺的那一层抽象。

## 4.2 CUDA Graph 扫批：`--cuda-graph-max-bs` 0 / 32 / 128 × bs 1 / 8 / 32

配置：Qwen3-0.6B（bf16，本地 snapshot）、in 128 / out 128（`ignore_eos`、greedy）、每格 3 次取中位、4090 后端 `auto→fi`（`engine/engine.py:222-224`）。

**表 A：Decode TPOT（ms/token，中位）**

| `--cuda-graph-max-bs` | 捕获图数 | bs=1 | bs=8 | bs=32 |
|---|---|---|---|---|
| 0（关闭） | 0 | 8.6076 | 9.3075 | 10.7975 |
| 32 | 7 | **1.9266** | **2.2900** | **3.0112** |
| 128 | 19 | 1.9266 | 2.2887 | 3.0965 |
| 默认（auto=160） | 23 | 1.9280 | 2.2896 | 3.0953 |

**表 B：收益的两种看法（核心结论）**

| 指标 | bs=1 | bs=8 | bs=32 |
|---|---|---|---|
| 绝对节省（off−on，ms/token） | **6.68** | **7.02** | **7.79** |
| 相对加速比 | **4.47×** | **4.06×** | **3.59×** |
| 吞吐提升 | 4.29× | 3.78× | 3.18× |

**机制**：CUDA Graph 省掉的是每步近似恒定的 CPU 开销（kernel launch / 元数据装配），实测 6.7–7.8 ms/token；bs 越大 GPU 前向本身越贵，**分子恒定、分母变大，相对收益被摊薄**——这就是「收益随 batch size 递减」。

两条工程结论：

1. **图内 padding ≈ 4%**：bs=12（pad 到 16）TPOT 2.6146 vs 真实 16 的 2.7178，差 0.10 ms/token——比关图的 6.9 ms/token 小两个数量级，**宁可变慢 4% 也要进图**。
2. **max-bs 是「正确性级」配置**：`can_use_cuda_graph = is_decode and size <= max_graph_bs` 是全有或全无。bs=48 在 max-bs=32 下 TPOT 从 3.01 跳到 **11.13（3.70× 悬崖，整批掉回 eager）**；抬到 64 后恢复 4.16。

附加：与 overlap scheduling **互补而非重复**——graph 关着时关 overlap 只慢 4%，graph 开着时关 overlap 慢 **38%（bs=1）～63%（bs=32）**：launch 成本消失后，调度/Python 成了主要矛盾。

**为什么 SGLang 要单独建 DecodeCudaGraphRunner**：mini 的 `GraphRunner` 是「一个 decode 图跑通就行」（1 个类、1 种形状族）；SGLang 把 decode 及其全部变体（普通 decode / 投机 verify / ragged verify / draft decode）做成形状族 + 可插拔 backend（full/breakable/disabled）+ per-phase 配置，`capture_forward_mode` 可为 DECODE / TARGET_VERIFY / DLLM_EXTEND。**这不是代码更啰嗦，而是「投机解码一旦启用，verify 的形状键与 decode 不同但必须共用同一套静态缓冲机制」倒逼出的结构。**

> 注：issue 正文提到的 `TC_PIECEWISE` 在当前 SGLang main **已不存在**（本 SHA 的 ForwardMode 只有 8 个值，`tc_piecewise` 后端已被删除、解析即报错），prefill 默认后端改为 `breakable`——本回答以 `@a51b0e2` 实际源码为准。

## 4.3 综合压测（四场景，graph 默认档 auto=160，radix）

| 场景 | TTFT med (ms) | TPOT (ms/tok) | output tok/s | total tok/s | Cache Hit Rate |
|---|---|---|---|---|---|
| s1 短对话（8 并发 × 128 in） | 35.47 | 2.3245 | 3084.60 | 6169.21 | 0.00% |
| s2 长上下文（2 并发 × 4096 in） | 104.66 | 3.2732 | 490.58 | 16189.29 | 0.00% |
| s3 多轮对话（4 轮） | 17.30 | 1.9830 | 474.27 | 3184.64 | **67.84%** |
| s4 高并发（32 并发 × 512 in） | 108.32 | 4.9575 | 5510.96 | 27554.78 | 0.00% |

命中率口径：`Σ(cached_len)/Σ(device_len)`，在 prefill 准入那刻由服务端 `MINISGL_SCHEDULER_TRACE=1` 统计；naive 对照 **0/2927 = 0.00%**（sanity check）。多轮逐轮命中 79.0% → 82.5% → 85.2%；第 3 轮命中 661 而非 662，是因为 `match_req` 传 `input_ids[:len-1]`（`scheduler/cache.py:30`）——代码字面事实，非测量误差。

## 4.4 归因报告（摘要）

在本工作点（0.6B / 24 GB / batch ≤ 32 / bf16）上，差距主序：

> **CUDA Graph 工程深度（3.6–4.5×，实测） > 调度（1.0–2×，估算 + 局部实测） > 投机解码（维度缺失，估 1.8–2.6×） > 量化（decode 稳态 ≈ 0，容量维度 1.6–1.9×）**

- **CUDA Graph** 是唯一「不改语义就能拿到的确定性收益」，且质量取决于工程细节（捕获列表密度、max-bs 是否覆盖峰值并发、元数据是否静态化、是否与 overlap 一起调）；
- **调度** 是「看负载吃饭」的维度：无共享前缀时 overlap 只值 4%，共享前缀 + 高并发时 in-batch 去重可把 prefill 工作量降到 1/N（Task 3 实测 7.8×）；
- **投机解码** 是**另一个维度**（乘在「每步有效 token 数」上，前三者决定「一秒跑多少步」）——mini 补它要先补 KV 的「只扩不 commit」语义；
- **量化** 在本工作点是容量维度而非速度维度的优化，大模型 + 显存受限时才显现。

## 证据与复现

- 笔记：`Mini-SGLang第二期-Task6-打卡笔记.md`（含全部源码 `file:line` 引用与 SGLang 侧对照）
- 证据：`task6-evidence/`（22 份原始日志 + 9 个脚本 + `provenance.md5` 指纹 + 6 张运行截图）
- SGLang 侧引用源：`_sglang-ref/`（9 份简报，全部引用钉在 `sgl-project/sglang@a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2`，行号来自实抓文件）
- 服务端源码**零修改**：探针均为客户端 monkey-patch 或 mini 自带 `MINISGL_*` 环境变量

**截图**（均在 issue 附件，位于 `task6-evidence/figures/`）：

1. `runshot_task6_01_cudagraph_sweep.png` — CUDA Graph 九组扫批（表 A/B 的日志原文）
2. `runshot_task6_02_capture_cost.png` — 图数 / 显存 / 启动墙钟
3. `runshot_task6_03_padding_cliff.png` — padding 4% 与 3.70× 悬崖
4. `runshot_task6_04_e4_scenarios.png` — 四场景压测 E4ROW 原文
5. `runshot_task6_05_cache_hit.png` — 命中率独立复核（Lead 同口径重算一致）
6. `runshot_task6_06_scenario_metrics.png` — 场景 × 指标 + 四维修子归因