# General OPD 训练实战与对比分析

试跑与对照日期：2026/12/08（丹佛时间）。参考：[Datawhale General OPD 实验](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/) · [固定版本的同步脚本](https://github.com/datawhalechina/agentic-rl-lab/blob/4f801ceba56a3e82b22384a949b4d2f7ae302f36/experiments/general-opd/01-demo-sync.py)。

原理另见[General OPD 原理与代码解读](<General OPD 原理与代码解读.md>)。

## 1. 单步链路验证

**离线检查**：用真实 PyTRIO SDK 和合成 token 构造 `Datum`。多 token、单 token prompt 均通过对齐检查；logprob 数量不匹配时按预期抛出 `ValueError`。这一步未使用云端模型。

**云端 1-step 试跑**：在既有 Linux VM 上完成；Python 3.13.13、PyTRIO 0.2.10、SwanLab 0.10.4、datasets 5.0.0。[课程依赖](https://github.com/datawhalechina/agentic-rl-lab/blob/4f801ceba56a3e82b22384a949b4d2f7ae302f36/pyproject.toml#L14-L15)锁定 PyTRIO 0.2.11，本次沿用原环境。student 是 `Qwen/Qwen3.5-4B`，teacher 是 `Qwen/Qwen3.8-27B`，LoRA rank 32、seed 42、`β=1`。

从 DeepMath-103K 首分片读入 10,303 行，打乱后取 20 个候选题目；这一步实际使用 1 题、1 条学生回答。分片共 216,818,587 字节，SHA-256 为 `d6412432f30425e848a224dc641e681eb1ed51b970d52536eda7daefc01d8c8b`。

复现时，先激活对应 Python 环境，从包含同步脚本的实验目录运行（会下载数据并调用 PyTRIO）：

```sh
python -u -B experiments/general-opd/01-demo-sync.py --dataset-dir "$PWD/datasets/DeepMath-103K" --num-shards 1 --steps 1 --batch-size 1 --group-size 1 --max-tokens 128 --sample-size 20 --swanlab-mode disabled --save-weights-name opd-general-sync-smoke
```

实测日志摘录（内部权重地址已省略）：

```text
Loaded 20 DeepMath prompts
step 000/1 | datums 1 | completion tokens mean 128.0 | tokens/s 10.2 | reverse_kl 0.1946 | time 12.53s
Saved weights: [内部地址已省略]
# train cost 43.69s
smoke_exit=0
log_exit=0
```

[训练与保存代码](https://github.com/datawhalechina/agentic-rl-lab/blob/4f801ceba56a3e82b22384a949b4d2f7ae302f36/experiments/general-opd/01-demo-sync.py#L352-L388)在前向、反向和优化成功返回后才打印 step 指标，随后保存采样权重。试跑有一条有效记录、完成一次优化、成功保存采样权重、退出码为 0，所以最小链路跑通。未上传 SwanLab，也没有重新加载权重。日志中有 ModelScope 缓存版本警告，但未中止这次运行。

`reverse_kl=0.1946` 是这 128 个采样 token 的 logprob 差均值，不是精确 KL；有限样本均值偶尔为负也不能单凭这一点判失败。`10.2 tokens/s` 是整步吞吐，不是纯生成速度。**单步试跑验证训练链路，不说明数学准确率提高**；后者需要独立评测数据和训练前后对照。

## 2. 实测对照：采样器每步刷新 vs 每 4 步刷新

把同步实现的刷新间隔从 `1` 改为 `4`，用同样的初始配置、seed 42、teacher、16 步和每步 4 题 × 2 条回答，完成了一对串行试验。对比了输入 token 的哈希，确认两组提交的 64 道题顺序一致；两组均完成优化与保存并正常退出。

| 实测项 | A：每步刷新 | B：每 4 步刷新 |
| --- | ---: | ---: |
| 优化更新 / 非空回答 | 16 / 128 | 16 / 128 |
| completion token 数 | 32,768 | 32,768 |
| 权重导出次数 | 16 | 4 |
| 权重导出累计耗时 | 52.62 秒 | 17.47 秒 |
| step 累计耗时 | 440.65 秒 | 399.21 秒 |

B 的累计 step 耗时少 **41.44 秒（9.40%）**，其中权重导出阶段的观测差为 **35.15 秒**。

插桩分别记录权重导出、学生采样、teacher 打分、前向/反向和优化耗时。两组都等前向/反向返回并核对分数后再提交优化，因而这里比较的是同一套插桩下的两组用时，并非原版端到端基准。

用 [PyTRIO 官方文档定义的当前 token logprob 输出](https://docs.pytrio.com/en/guide/loss_fn#importance_sampling)，减去同一前缀、同一 token 的采样 logprob。按 B 的滞后分类，每行将 A、B 相同步号的 4 个 step 各自取 step p90 的均值：

| B 的采样器滞后 | A：相同步号 | B：对应 step |
| ---: | ---: | ---: |
| 0 | 0.0142 | 0.0148 |
| 1 | 0.0173 | 0.0245 |
| 2 | 0.0112 | 0.0378 |
| 3 | 0.0125 | 0.0443 |

## 3. 怎么解读这组结果？

这次少导出权重，省下的时间也主要出现在导出阶段；B 的采样分数与当前学生的偏差则随滞后增大。它不是学生与老师的 `reverse_kl`，也不是准确率。两组各 128 条回答都达到 256-token 上限；日志不区分是否恰好结束。留出的 128 道整数答案题未推理或打分。本结果只描述一个种子、A 先 B 后的插桩运行，不能据此宣称稳定提速或判断准确率。
