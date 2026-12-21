# Issue 174 · 多请求调度与 Serving：引导学习笔记

> 学习来源：[Datawhale llm-algo-leetcode Issue #174](https://github.com/datawhalechina/llm-algo-leetcode/issues/174)。
> 本次实际完成范围：Part 02·36/37/38/39/66/70；按学习者明确点名，额外补做 Part 02·67（量化部署）。Issue 的 4.3 第（2）（3）题内容重复，合并回答一次。
> 实验主机：VM-60 · RTX 4090 D 24 GB · PyTorch 2.9.1+cu128 · CUDA 12.8。CPU 调度模型、合成 GPU 探针、真实 serving backend 测量分别标注，不能互相替代。

## 1. 先把调度层级分清

| 层级 | 决策单位 | 主要问题 | 练习映射 |
|---|---|---|---|
| 请求推进层 | 活动请求 / sequence 状态 | 下一步推进谁？ | 36：phase、cache hit、priority、长度、等待状态组成请求决策 |
| KV 资源层 | KV block / 可复用 prefix entry 与容量账本 | 新增状态能否容纳？要驱逐谁？ | 37：bytes、hits、last_used、priority、capacity |
| 迭代批次层 | 本轮 token 预算、prefill chunk 与 decode 请求 | 本轮 Prefill/Decode 各算多少？ | 38：Chunked Prefill、请求压力分类、PD 逻辑池 |
| 服务池 / 执行层 | 资源池、设备、handoff 路径 | 请求放哪个池？KV 传输、重算还是回退？ | 39：异构路由、handoff、SLO 与容量回退 |

一种便于记忆的衔接方式是：**阶段和批次规划 → 选活动请求 → KV 容量准入 → 池级执行与交接**。上层决定可行的工作集合，下层在该集合中继续决策。请求被调度器选中，不等于它一定能进入下一轮 batch：还要看 KV 可用空间、可回收空间和驻留状态。

这几层是不同尺度的决策，并非所有实现都严格按串行软件调用。生产系统会把调度、KV 管理和执行流水并行起来；这里的箭头描述的是逻辑约束关系。

## 2. 为什么长 Prefill 会卡住 Decode

Prefill 要处理整段输入，通常会形成一段计算密集的大工作；Decode 每轮只生成少量 token，却需要持续按时获得 GPU 时间片并读取 KV。共享执行资源时，如果长 Prefill 一次连续占用资源，正在生成的请求要等它让出执行机会，用户观察到的就是 token 间隔突然拉长（ITL/TPOT 尾部恶化）。

Chunked Prefill 把长输入切成有界大小的块，在块与块之间让 Decode 获得执行机会。块越小，长 Prefill 对 Decode 造成的单次阻塞通常越短，但代价包括更多调度轮次、更多 kernel/batch 组织开销，以及可能降低 Prefill 的连续计算效率或总吞吐。它不会消除输入 token 的总计算量；长请求 TTFT 是否改善取决于调度策略、模型和到达负载，不能从“分块”本身推出必然变快。

## 3. KV Cache 紧张时的准入判断

请求长度只给出潜在需求，不足以决定它能否进入下一轮 batch。至少要结合：

- 当前 phase（prefill / decode）、已经驻留的 KV token/block、下一步预计新增量和剩余生成量；
- 当前可用容量、保留预算、碎片/块粒度，以及为满足分配需要驱逐多少状态；
- prefix 命中与共享情况：命中越多，新增 KV 需求可能越少；
- 候选驱逐项的复用价值：访问次数、最近访问时间、是否仍被活动请求引用；
- 请求 priority、已等待时间/aging、SLO 和批次公平性；
- 内存压力与可能的抢占/重算代价。

要避免把“能驱逐”误当成“值得驱逐”。如果新请求会挤掉高复用前缀或正在 Decode 的 KV，短期能塞入 batch 也可能让总体延迟更差。

## 4. PD 分离与异构路由

PD 分离把 Prefill 与 Decode 放到不同逻辑池或设备池，利用两阶段不同的资源压力：Prefill 偏向短时大计算，Decode 更在意 KV 驻留、显存带宽和稳定的 token 间延迟。Prefill 生成的 KV 必须交给 Decode 侧，因此系统还要处理状态传输、布局兼容、同步与失败回退。

异构 PD 路由应同时看：

1. **请求画像**：prompt 长度、预计输出长度、TTFT/TPOT 目标及请求优先级。
2. **池能力与负载**：算力、显存/KV 预算、带宽、队列长度、当前批次和 SLO 余量。
3. **交接成本**：KV 传输时间与重算时间；还要计入链路拥塞、固定开销、数据布局转换和同步。
4. **回退代价**：目标池过载时能否回 shared pool、限流或重新计算。

Prefill 池繁忙、Decode 池空闲时，不能把所有请求都迁去 Decode 池。Decode 池的空闲执行时间可能是为现有 Decode 保留的；涌入大量 Prefill 会抢算力、占 KV 容量并拉高 TPOT/P99。设备不兼容或链路变慢时，KV handoff 还可能比原地重算更贵。池“此刻空闲”不等于有持续接管能力，应按目标池容量和 SLO 预算做有限路由。

## 5. Serving 指标如何读

| 指标 | 回答的问题 | 常见盲点 |
|---|---|---|
| TTFT | 请求多久看到第一个 token；含排队和首 token 前工作 | 只看均值会掩盖排队长尾 |
| TPOT / ITL | 生成阶段 token 间隔是否平滑 | 必须说明按请求、token 或分位数统计 |
| 吞吐 | 每秒完成请求或生成多少输出 token | 要注明 request/s 还是 output token/s，且固定计数窗口 |
| P95 / P99 | 慢请求 / 慢 token 的尾部体验和 SLO 风险 | 样本数、负载和分位数口径影响很大 |
| 峰值显存 | 距离容量上限、OOM、KV 驱逐或并发限制有多远 | 需说明测量设备、是否包含模型/工作区/缓存 |

平均延迟不能替代尾延迟。少量长 Prefill、队列拥塞或 KV 抢占可能只影响一小部分请求，让均值看似稳定，却把 P99 推过服务目标。

### Baseline 与 candidate 的控制变量

固定模型与权重 revision、tokenizer、backend 与版本、dtype/量化方式、硬件/驱动/CUDA、并行配置、prompt 与输出长度分布、请求到达模式、并发与 batch 上限、生成参数、cache/warmup 策略、warmup 次数、重复次数、计时口径、成功率定义和观测窗口。每组只改变要研究的策略变量，并记录随机种子与环境状态。

batch 不同会改变并行程度、排队和显存；输出长度不同会改变 Decode 工作量与 token/s 口径；warmup 不同会把编译、缓存和首次启动成本混入一侧。发生这些差异时，结果不能归因于候选策略本身。

### Accept / tune / reject

- **accept**：预先定义的吞吐收益达到门槛，同时 TTFT、TPOT、P95/P99、queue wait、公平性、成功率和显存都满足硬约束。
- **tune**：有可复现的容量/吞吐收益，但尾延迟或 queue wait 恶化仍有调参空间；调整 batch 预算、并发、长请求配额、chunk 大小或路由后，用同一 workload 重测。
- **reject**：无可信收益，或 P99/queue wait 违反硬性 SLO、显存风险过高，且调参无法恢复服务约束。

吞吐上升本身不是 accept 条件。若吞吐更高而 P99 与 queue wait 显著上升，先核对负载和测量口径，再与预先写下的 SLO/公平性门槛比较；只在约束全部满足时接受。

## 6. Part 02·67 补充：量化部署的硬门槛

按用户指定额外完成 Part 02·67。分组对称量化中，`qmax = 2^(bits-1)-1`，每组 `scale = max(abs(group))/qmax`；全零组用 `scale=1`，量化值裁剪至 `[-qmax, qmax]` 再乘 scale 重构。质量误差是硬门槛，超预算候选先剔除；合格项按 VRAM 节省、吞吐增益、延迟改善排序。性能与显存收益都达门槛才 accept，只有一类达标则 tune，误差超预算或没有收益则 reject。

## 7. VM-60 测评记录

| Notebook | VM-60 状态 | 证据级别 / 备注 |
|---|---|---|
| 36 Decode Scheduling | 题目测试通过；GPU probe 3 次完成 | `synthetic_gpu_microbenchmark`；FIFO 与 cache-aware 策略完成顺序不同，详见下方 |
| 37 KV Cache Scheduling | 题目测试通过；GPU block probe 3 次完成 | `synthetic_gpu_block_probe`；16×256 KiB 理论 4 MiB，实测峰值 4.00 MB |
| 38 Prefill/Decode Scheduling | 题目测试通过；环境预检完成 | CPU 教学调度机制；没有真实 PD backend 服务测量 |
| 39 Heterogeneous PD | 题目测试通过；handoff probe 3 次完成 | `synthetic_gpu_probe`；64 MiB、200 Gbps 的模型传输估时 2.6844 ms，低于 8 ms 重算成本 |
| 66 Inference Performance Comparison | 题目测试通过 | CPU 教学成本模型；notebook 标记真实 backend 结果 pending，未启动 vLLM |
| 67 Quantized Inference | 题目测试通过 | CPU 分组量化与部署决策模型；真实 vLLM 量化对照未测 |
| 70 Serving Scheduler Benchmark | 题目测试通过 | CPU queue/batch 调度模型；真实 backend G2 保持 planned，未报告真实 serving 数字 |

36 的 probe 使用同一组 3 个请求、hidden size 512、FP16、seed 42、重复 3 次。FIFO 完成步为 1→17、2→34、3→51；priority/cache-aware 完成步为 2→19、1→35、3→51，说明策略改变服务顺序和等待分布。FIFO 三次吞吐约 39,945–41,184 tokens/s；cache-aware 约 36,328–37,400 tokens/s；两边峰值显存都为 8.63 MB。该结果是人工矩阵乘法合成负载，不能解释成模型 serving 的吞吐结论。

> 证据文件：[执行版 notebook](../evidence/task4/guided-20261221/notebooks/) 与 [36/37/39 原始 GPU probe JSON](../evidence/task4/guided-20261221/gpu/)。36 probe 开关打开后暴露上游 `torch` 模块级引用缺失；仅在 GPU 配置 cell 加 `import torch` 后成功执行，调度机制没有改动。VM-60 上的 vLLM 未启动，因此 TTFT/TPOT/P95/P99/真实吞吐仍是未测项。