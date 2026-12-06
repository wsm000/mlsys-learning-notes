# 00 · 钉住的 commit 与抓取方法

> 本目录（`_sglang-ref/`）是 Task 5 / Task 6 引用 SGLang 上游源码的**唯一事实源**。
> 笔记里写 `sgl-project/sglang@a51b0e2 python/.../xxx.py:123-140` 时，行号一律来自本目录实际抓取的文件。

## 1. 钉住的版本（2026-11-15 实测）

| 仓库 | 钉住的 commit SHA | committer date | HEAD commit 标题 | 规模 |
|---|---|---|---|---|
| `sgl-project/sglang` (main) | `a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2` | 2026-11-15T12:12:21Z | `[Perf] mem_cache: Cut unified-memory admission host work (#50311)` | 12566 个 blob |
| `sgl-project/mini-sglang` (main) | `9a91cfafe754aa85daee49998176275667eb58f2` | 2026-05-17T12:37:42Z | `[Fix] Stabilize decode batch request order across TP ranks (#113)` | 121 个 blob |
| 本项目本地 `mini-sglang/` 快照 | —（非 git 对象，只读副本） | 快照日期 2026-10-25 | — | — |

**短 SHA 写法约定**：本目录所有引用用 `@a51b0e2`（= 上面 40 位 SHA 的前 7 位），
完整链接形如
`https://github.com/sgl-project/sglang/blob/a51b0e2b848fd5161813bbdec5ecdde5ac3cc6f2/python/sglang/srt/model_executor/forward_mode.py#L20-L41`。

> ⚠️ mini-sglang 上游 main 停在 **2026-05-17**，比我们项目快照（2026-10-25）还早 5 个月，
> 说明本项目快照**不是**从上游 main 直接拉的最新代码（或上游此后确实没合并新提交）。
> `mini-upstream-delta.md` 用逐文件 md5 对照给出结论，Task 5/6 写"截至 X 版本无此能力"时以那份为准。

## 2. 抓取方法（无 clone、无 GPU）

宿主机（Windows）直连 GitHub 不通，全部经 `ssh vm-60` 在工作机上抓取：

```bash
# 1) 拿 SHA + 日期（api.github.com，限流 60 次/小时，仅用 4 次）
curl -s https://api.github.com/repos/sgl-project/sglang/commits/main \
  | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['sha'],d['commit']['committer']['date'])"

# 2) 全树（1 次 API 调用，4.6 MB JSON → 只留路径清单 12566 行，JSON 读完即删）
curl -sL "https://api.github.com/repos/sgl-project/sglang/git/trees/<SHA>?recursive=1" -o tree.json

# 3) 单文件（raw.githubusercontent，不占 API 配额，共抓 58 个文件 ≈ 2.78 MB）
curl -sL "https://raw.githubusercontent.com/sgl-project/sglang/<SHA>/<path>" -o <flat-name>
```

- vm-60 侧工作目录：`~/sglang-ref/`（原始 .py 在 `src/`，抽取片段在 `x1..x9.txt`）。
- 本地 `_sglang-ref/_raw/x*.txt`：**带原始行号的抽取片段**（`行号|源码`），
  简报里的每段引用都直接来自这些文件，不是凭记忆。
- 未 clone 仓库、未跑 GPU、未改别的目录。

## 3. 本目录简报清单与事实密度

| 文件 | 服务的 Task 小节 | 事实密度 | 主要来源（该 SHA） |
|---|---|---|---|
| `spec-decoding.md` | Task6 4.1 | ★★★ 参数枚举 + 注册表 + tree mask + KV 回滚全带行号 | `arg_groups/fields/spec.py`、`speculative/*.py`、`spec_info.py`、`eagle_utils.py`、`schedule_batch.py` |
| `cudagraph-decode.md` | Task6 2.4 / 4.2 | ★★★ ForwardMode 原文 + capture bs 生成函数 + CLI 默认值原文 | `forward_mode.py`、`cuda_graph_config.py`、`runner/*.py`、`arg_groups/cuda_graph_hook.py`、`arg_groups/fields/exec_.py` |
| `mini-upstream-delta.md` | Task5/6 "能力边界" | ★★★ 逐文件 md5 对照 | mini-sglang@9a91cfa + 本地快照 |
| `kv-quant.md` | Task5 2.3 | ★★☆ choices 与 KV Pool 映射带行号，反量化未融合的官方原文 | `arg_groups/*kv*`、`mem_cache/memory_pool.py`、`docs/.../quantized_kv_cache.mdx` |
| `weight-quant.md` | Task5 2.4 | ★★☆ 注册表全列表 + 三层抽象 + kernel 调用点 | `layers/quantization/*` |
| `attn-backend-cudagraph.md` | Task5 2.5 / Task6 4.4 | ★★☆ 注册表与 graph 耦合点 | `layers/attention/*`、`server_args` attention 相关 hook |
| `public-bench.md` | Task6 4.3 / 4.4 | ★☆☆ 每条都带 URL + 日期 + 硬件，且标注不可比 | 官方文档/论文（见该文件"取不到"记录） |
| `source-index.tsv` | 复核用 | — | 60 个文件的 path / 行数 / SHA / 本地快照名 |

## 4. 一个必须知道的"版本陷阱"

这个 SHA 的 SGLang **已经不是**网上多数教程/论文里那个结构了，写笔记时不要照着旧博客写：

| 旧路径（2024-2025 教程里常见） | 本 SHA 的实际路径 |
|---|---|
| `python/sglang/srt/model_executor/cuda_graph_runner.py` | **不存在**；拆成 `model_executor/runner/{base,decode,prefill}_cuda_graph_runner.py` + `runner_backend/{full,tc_piecewise,breakable}_cuda_graph_backend.py` |
| `server_args.py` 里直接 `add_argument("--speculative-algorithm")` | `server_args.py` 只有 1022 行；参数定义搬进 `python/sglang/srt/arg_groups/fields/*.py`（spec 在 `fields/spec.py`） |
| `--cuda-graph-max-bs` / `--cuda-graph-bs` | 拆成 `--cuda-graph-max-bs-{decode,prefill}`、`--cuda-graph-bs-{decode,prefill}`；`--disable-cuda-graph` 仍可用但已 **deprecated**（`server_args.py:416-424`，DeprecatedStoreTrueAction → `--cuda-graph-backend-{decode,prefill}=disabled`） |
| `--enable-piecewise-cuda-graph` / `tc_piecewise` 后端 | **已被删除**，解析时直接报错 `tc_piecewise was removed`；prefill 默认走 `breakable` |

详见 `cudagraph-decode.md` 第 3 节。