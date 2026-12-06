# 公开基准数据（可引用 / 未取到）· Task6 4.3 / 4.4 用

> 本文件的**第一原则**：宁缺毋滥。凡是本次没真正取到原文的，一律写「未取到 + URL + 报错」，
> **不用二手转述冒充原文**，也不在这里写任何我没有一手来源的数字。

## 0. 本次取数结果总览（2026-11-15 实测）

| 目标 | URL | 状态 | 具体报错/证据 |
|---|---|---|---|
| LMSYS mini-sglang 发布博客 | `https://lmsys.org/blog/2025-10-29-mini-sglang/` | **未取到** | vm-60 `curl -sL -m 25` → `HTTP 000`（连接失败，bytes=0）。另注意：**这个 URL 是我按命名规律拼的，不是从任何页面点进去验证过的**，路径本身也可能不存在 |
| SGLang 论文 | `https://arxiv.org/abs/2312.07104` | **未取到** | vm-60 `curl -sL` → `HTTP 000`（连接失败，bytes=0） |
| SGLang 官方文档站首页 | `https://docs.sglang.ai/` | **未取到** | 同上 `HTTP 000` |
| 任意网页（宿主侧） | — | **工具不可用** | `web_fetch` 返回：`multiple usable web providers are registered (deepseek-fetch-api, http); configure one explicitly` |

补充：同一天早些时候 vm-60 **能**访问 `raw.githubusercontent.com`（本目录所有源码都是那时抓的），
所以 `HTTP 000` 是**当时网络不可用**，不是 URL 错。要在答辩/笔记里引用官方博客数字，需要在网络可用时重跑：

```bash
ssh vm-60 "curl -sL -m 30 -o /tmp/blog.html -w 'HTTP %{http_code}\n' \
  https://lmsys.org/blog/2025-10-29-mini-sglang/"
```

## 1. 仓库内**已确认存在**的官方基准入口（可引用路径，不含数字）

这些是本 SHA 的 tree 里真实存在的 benchmark 工具，引用"用什么工具测"时是**一手**的：

| 工具 | 路径 | 用途（官方文档 `benchmark_and_profiling.mdx` 原文） |
|---|---|---|
| `bench_serving` | `python/sglang/benchmark/serving.py` | "an async HTTP load-testing client that sends requests at controlled rates with configurable concurrency to a running server. It measures realistic online serving metri..."（`:49`） |
| `bench_offline_throughput` | `python/sglang/benchmark/offline_throughput.py` | "directly instantiates the `Engine` object in-process (no HTTP server) and submits all requests at once ... The engine's scheduler handles ..."（`:65`）／"Maximum throughput measurement without HTTP overhead"（`:36`） |
| 稳态压测 | `python/sglang/benchmark/steady_state.py`、`steady_state_serving.py` | 稳态吞吐（本 SHA 新增的脚本名，可引 tree 路径） |
| 单 batch | `python/sglang/benchmark/one_batch.py`、`one_batch_server.py` | 单 batch 延迟 |
| goodput | `python/sglang/benchmark/goodput.py` | goodput 指标 |
| 文档页 | `docs/docs/developer_guide/benchmark_and_profiling.mdx`、`bench_serving.mdx`、`docs/cookbook/base/benchmarks/autoregressive_model_benchmark.mdx` | 用法说明 |

链接模板：
`https://github.com/sgl-project/sglang/blob/a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2/python/sglang/benchmark/serving.py`

> 这一节对 Task6 4.3 的用法：**"我们用的指标口径与 SGLang 官方一致"**（TTFT / TPOT / ITL / 吞吐 / goodput），
> 这个说法是有一手依据的，可以直接写；但**不能说"我们复现了官方数字"**。

## 2. 仓库内已抓到的**唯二**带数字的原文（都不是"官方基准表"）

诚实标注：这两条是我在已下载的官方文档里找到的唯一带百分比的句子，**它们不是 benchmark 结果表**，
硬件/模型/配置也不完整，**不建议**当"公开基准"引用；放这里只为说明"我查过了"。

1. `docs/docs/advanced_features/speculative_decoding.mdx:125`：
   > "Please see below for the huge improvements on throughput for LLaMA-Instruct 3.1 8B tested on MT bench that can be achieved via EAGLE3 decoding."
   —— 原文只给了**图**，没给数字，硬件也没写。**不可引用具体倍数**。

2. `docs/docs/advanced_features/speculative_decoding.mdx:685`：
   > "...On Qwen3-8B it is worth about 6% acceptance and 6% end-to-end at temperature 1, at ..."
   —— 讲的是某个 DFLASH 子特性（LiLiCorr 相关）的边际收益，**不是** speclative decoding 的整体加速比，
   且句子被截断、硬件未标。**若引用必须原样写明限定条件**。

## 3. 明确标注：与本项目 RTX 4090 D 单卡**不可比**

无论最终引到哪些公开数字，Task6 都必须带上这张"不可比"声明（建议直接抄）：

| 维度 | 公开基准的典型设置 | 本项目（vm-60） |
|---|---|---|
| GPU | H100 / H200 / A100（80 GB HBM3，HBM 带宽 3.35 / 4.8 / 2.0 TB/s） | **RTX 4090 D，24 GB GDDR6X，带宽 ~1.0 TB/s** |
| 显存 | 80 GB 级 → 能装下大 KV cache、大批次 | 24 GB，且**实测可用约 12 GiB**（同机有其他进程） |
| 互联 | NVLink / NVSwitch，多卡 TP 常见 | **单卡，无 NVLink** |
| 模型 | Llama-3.1-8B / Qwen3-8B / DeepSeek 级别 | **Qwen3-0.6B**（0.6B 参数，KV 极小） |
| 批大小 | bs 64~256+ | bs 1~32 级别 |
| 精度 | FP8 / BF16（H100 原生 FP8） | BF16；FP8 可试但**无 SM100 的 mxfp8/nvfp4 路径** |
| 引擎版本 | 发布时的 SGLang 版本（比本 SHA 旧很多） | 本报告钉的 @a51b0e2（2026-11-15） |

**一句话**：0.6B 模型 + 24 GB 单卡 + bs≤32 的工作点，**天然不在**任何公开基准的测量区间内；
公开数字只能用来"说明量级与方向"，**不能用来"预期我们也能拿到 X 倍"**。

## 4. 建议的诚实写法（可直接放进 Task6 4.3/4.4）

> 本节的基线是 mini-sglang（本项目快照）与 SGLang（若本机可安装）的**同机实测**。
> SGLang 官方公开的基准数字（博客/论文）本次**未能取到原文**（见 `public-bench.md` 第 0 节的 URL 与报错），
> 因此本文不转述任何二手数字；跨引擎、跨硬件的对照仅以"量级方向"表述，并明确标注
> 硬件（RTX 4090 D 24 GB vs H100 80 GB）、模型（Qwen3-0.6B vs 8B 级）、批大小（≤32 vs ≥64）三个维度均不可比。

## 5. 待补清单（网络恢复后按优先级）

| 优先级 | 目标 | 要提取的字段 |
|---|---|---|
| 1 | LMSYS mini-sglang 博客（先确认正确 URL：可搜 `lmsys.org/blog` + `mini-sglang`） | online/offline 对照的具体吞吐数字、硬件、模型、SGLang 版本 |
| 2 | SGLang 官方 benchmark 文档页 / 博客的"vs vLLM / vs TensorRT-LLM"表格 | 加速比、硬件、模型、配置 |
| 3 | arXiv:2312.07104（SGLang 论文） | 摘要里的加速比区间（原句 + 实验设置） |
| 4 | 投机解码公开加速区间（官方文档 `speculative_decoding` 的图注/正文） | 具体倍数 + 模型 + 硬件 |

**每条都要带**：URL + 发布日期 + 硬件 + 模型 + 配置，缺一项就降级为"未取到"。
