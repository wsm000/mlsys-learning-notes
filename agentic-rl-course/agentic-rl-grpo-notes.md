# Datawhale Agentic RL｜GRPO 原理与代码解读

课程：[Datawhale GRPO 原理与代码](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/) · 原论文：[DeepSeekMath，§4.1](https://arxiv.org/abs/2402.03300) · 实验代码版本：`ec51068085d647775915a91ce8441cb3441e4ccf`。

## 1. GRPO 的「相对」是什么意思？

对**同一道题**采样 `G` 次，让几个回答互相作参照。Reward 是单个回答的分数；advantage 是这个回答相对同组回答的好坏。GRPO 用组内统计量代替 PPO 中常用的学习式 critic/value baseline，不是用整个 batch 的均分作基线。

- 课程同步版计算 `A_i = r_i - mean(r_1, …, r_G)`。例如 reward 为 `[1, 1, 1, 0]`，均值为 `0.75`，advantage 为 `[+0.25, +0.25, +0.25, −0.75]`。
- 原论文的 outcome-supervision 版还除以组内标准差。以上例用总体标准差，结果约为 `[+0.577, +0.577, +0.577, −1.732]`。实作中如果要加标准化，要明确处理零标准差。课程脚本只减均值，而且没有显式加入论文目标里的 reference KL。
- 减均值以后，**每组 advantage 的平均值总是 0**；**每一个都等于 0**才是没有组内信号。`[1, 1, 1, 1]` 和 `[0, 0, 0, 0]` 都会被跳过。`group_size=1` 在这份实现里也永远没有组内信号。

## 2. 顺着同一条样本读代码

| 顺序 | 源码 | 要看懂的事情 |
|---|---|---|
| 1. 快照与采样 | [训练循环：595–612](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/01-demo-sync.py#L594-L612) · [组内采样：360–395](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/01-demo-sync.py#L360-L395) | 每步先从当前 LoRA 权重创建 sampler；同题采 `group_size` 条 completion，保留实际生成的 token 和采样时的 `logprobs`。 |
| 2. 打分并减均值 | [判分：299–325](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/01-demo-sync.py#L299-L325) · [算优势：397–413](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/01-demo-sync.py#L397-L413) | 取最后一个 `\boxed{...}` 和参考答案比较，对给 1，其余给 0；同题回答都打完分才减组均值。没写 `\boxed{}`、被长度上限截断、或只是格式等价但没被归一化，都可能拿到 0。这是规则判分，不是另一个模型判卷。 |
| 3. 对齐 token | [构造 Datum：416–446](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/01-demo-sync.py#L416-L446) | 同一条 completion 的优势复制到每个生成 token。预测提示词内部 token 的位置填 `A=0`；提示词本身仍是上下文。 |
| 4. 跳过同分组、更新 | [退化组与优化：614–664](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/01-demo-sync.py#L614-L664) | 同分组先计入 reward，再跳过，不构造训练 Datum。只在 `datums` 非空时调用 PyTRIO 计算梯度和执行优化器步骤。 |

用三个提示词 token `[11, 12, 13]` 和两个生成 token `[21, 22]` 手推一次：

```text
model_input  [ 11,  12,   13,   21 ]
target       [  0,   0,   21,   22 ]
old_logprob  [0.0, 0.0, -0.8, -1.2]
advantage    [0.0, 0.0, 0.25, 0.25]
```

这里最后一个 prompt token `13` 所在的位置负责预测第一个 completion token `21`。因此填零的长度是 `len(prompt) - 1`，而不是 `len(prompt)`。只有整段回答的最终分数，没有逐 token 的步骤评分；这就是为什么同一条回答的各个生成 token 拿到同一个优势。

## 3. Advantage 和 probability ratio 是两件事

`A` 告诉策略这一条回答相对更好还是更差。`ratio = exp(current_logprob - old_logprob)` 比较**同一个上下文下、同一个生成 token**的当前概率和采样时概率。分母来自这批样本的 sampler；不更新它，也不要把它和论文中用于 KL 的参考策略混为一谈。

| loss 选项 | 单 token 优化目标（取负变成 loss） | 和 rollout 的关系 |
|---|---|---|
| `importance_sampling` | `ratio * A` | 不做 ratio 裁剪。 |
| `ppo` | `min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)` | 裁剪的是替代目标，不是强制实际概率比留在区间内；仍使用 GRPO 的组内优势，不会因此引入 critic。 |
| `cispo` | `detach(clip(ratio, low, high)) * current_logprob * A` | [自定义 loss](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/01-demo-sync.py#L239-L258)把裁剪后的比率当作固定权重，梯度只走当前 logprob。 |

例：旧概率为 `0.10`、当前为 `0.14`，比率为 `1.4`。取 `eps=0.2` 作纸笔练习，若 `A=+1`，PPO 目标是 `min(1.4, 1.2)=1.2`；若 `A=−1`，是 `min(−1.4, −1.2)=−1.4`。已经过度上调的好动作不再从这项得到额外奖励；变得更常见的坏动作仍受惩罚。这个例子不假设 PyTRIO 的默认裁剪阈值。

**手算：负优势遇到下界。** 旧概率 `0.20`、当前概率 `0.12`，所以 `ratio=0.6`。取 `A=−0.75`，若裁剪区间为 `[0.8, 1.2]`，未裁剪项为 `−0.45`，裁剪项为 `−0.60`；PPO 取较小的 `−0.60`。单 token loss 对它取负，等于 `+0.60`；只要 ratio 仍低于 `0.8`，该项是常数，对当前 logprob 的梯度为 0。这并不会把真实比率从 `0.6` 改成 `0.8`，也不意味着整批 loss 的梯度为 0。

用同一组数比较 **CISPO**（此处人为用同一裁剪区间，不是默认配置）：`detach` 后权重固定为 `0.8`，设 `x = log p_current`，则单 token loss 是 `−0.8 × x × (−0.75) = 0.6x`。梯度 `dL/dx = +0.6`，最小化时这一项推动 `x` 和概率下降。这里 `.detach()` 只切断权重的梯度，不切断 `x` 的梯度；同样裁剪了 ratio，PPO 的这一项梯度为零，CISPO 的这一项仍有梯度。

**反向检查：正优势。** 保持固定权重 `0.8`，把优势换成 `A=+0.25`，则 `dL/dx=−0.8×0.25=−0.20`。梯度下降减去负梯度，使 `x` 增大；因此这一项推动 token 概率上升。这是单项的梯度方向，并不保证整批参数更新的净效果一定相同。

## 4. vm-60 的实际训练记录

`vm-60` 复用 Python 3.13.13、PyTRIO 0.2.10、SwanLab 0.10.4、PyTorch CPU 版。VM 负责数据、打分和编排，PyTRIO 远端负责模型采样和 LoRA 更新，SwanLab 记录过程。本节复查已完成的训练日志；没有为读代码重新发起计费训练。

- **配置**：`Qwen/Qwen3.5-4B`、GSM8K train、10 步 × 每步 4 题 × 每题 8 个回答、生成上限 512 token、`importance_sampling`、seed 42、SwanLab 在线。[10 步 SwanLab 记录](https://swanlab.cn/@blackswan0931/agentic-rl-lab-grpo/runs/nqc1qkkk)
- **结果**：循环跑完 10 步，有 7 步执行了优化器更新；40 个题组中 31 个退化、9 个用于更新。72 条 completion 的 23,007 个生成 token 进入更新，最终保存了采样用的 LoRA 权重。320 条训练采样回答中有 297 条判对（92.8%），**不是**留出集准确率。`seed` 在脚本里设本地 NumPy 随机种子，不保证云端重跑逐条一致。

| 日志步号（从 0 开始） | reward | `frac_degenerate` | `datums` | `train_tokens` | `loss_mean` |
|---:|---:|---:|---:|---:|---:|
| 0 | 1.000 | 100% | 0 | 0 | n/a |
| 2 | 0.938 | 50% | 16 | 6,100 | 0.0279 |
| 3 | 0.750 | 100% | 0 | 0 | n/a |

**为什么 `Step 3` 答对了 75%，却没有更新？** 该批 4 道题，每题 8 条；评分只有 0 或 1。`frac_degenerate=100%` 表示每道题内部都全对或全错；结合 `reward=0.750`，能推知 3 道题的回答全对、1 道全错，不能从这条汇总日志知道题目顺序。组与组之间分数不同，并不能给同一道题内部的回答排优劣。所以 `datums=0`、`train_tokens=0`，`loss_mean=n/a` 意味着没有算这一步的 loss，并非 loss 恰好为 0。

另一次同样在 VM 上真实跑过的[单步选题实验](https://swanlab.cn/@blackswan0931/agentic-rl-lab-grpo/runs/7obmeqy0)记录了每条回答：第 1802 题的 `[0,0,0,0]` 被跳过；第 5765 题（均为零起始数据行号）的 `[0,1,0,1]` 产生 `[-0.5,+0.5,-0.5,+0.5]`，四条生成共产生 1,768 个训练 token。这一轮 `reward=0.250`，仍成功更新了一次。

**指标边界**：`reward` 是当前批次各题均分的平均；`datums` 计回答，`train_tokens` 计非零优势的 token；`rollout/avg_gen_len` 计采样长度。不同 step 换了题，不能把训练 reward 曲线直接当成能力提升。若要评估效果，应在同一份留出题上用相同 prompt、判分规则和生成预算比较训练前后权重。

## 5. 在 vm-60 上复现

先在 VM 用现有虚拟环境检查本地数据，不重新登录或安装依赖。已核对为 [OpenAI 原始 GSM8K 训练集](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl)的 7,473 条记录。以前 VM 访问 Hugging Face 数据源超时，以下入口只替换数据读取，不改官方采样、打分与训练逻辑。

```bash
ssh vm-60
cd ~/agentic-rl-task01-run/agentic-rl-lab
HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 .venv/bin/python -B \
  ~/agentic-rl-task01-data/run-grpo-local.py --check-data
```

仅在确实需要新跑并确认 PyTRIO 额度后，再执行下面的 10 步复现命令。环境已有 PyTRIO 和 SwanLab 配置就不重复登录；`online` 会创建新的 SwanLab 记录。

```bash
.venv/bin/python -B ~/agentic-rl-task01-data/run-grpo-local.py \
  --base-model Qwen/Qwen3.5-4B --steps 10 --batch-size 4 --group-size 8 \
  --max-tokens 512 --seed 42 --loss-fn importance_sampling --swanlab-mode online
```

**不计费验证（已在 `vm-60` 跟跑成功）**：通过 SSH 把[离线练习脚本](agentic-rl-grpo-vm-check.py)交给 VM 现有的 Python。脚本把固定回答送给官方的 `run_rollout_group` 和 `build_grpo_datum`，用实际 PyTRIO SDK 构造 Datum，不调用远程模型，也不上传新 SwanLab 记录。

| 合成批次（4 道题，每题 8 个回答） | `reward` | `frac_degenerate` | `datums` | `train_tokens` |
|---|---:|---:|---:|---:|
| 3 题全对，1 题全错 | 0.750 | 100% | 0 | 0 |
| 每题 6 对 2 错 | 0.750 | 0% | 32 | 64 |

第二批不是只保留答对的 24 条：答错的 8 条同样进入 Datum，只是带负 advantage。每条合成回答用 2 个占位 token，所以 `train_tokens=32×2=64`。这些是离线验证的计数，不是 Qwen 的真实训练结果。

**手算延伸（不是新训练结果）**：若把第二批的一题从「6 对 2 错」换成「8 条全对」，整批 `reward` 升到 `26/32 = 0.8125`，但这题的 8 条回答同分，整组跳过。于是 `frac_degenerate = 1/4 = 25%`，`datums = 3×8 = 24` 条回答，`train_tokens = 24×2 = 48`。所以这个例子里答对率上升，进入训练的回答数反而减少。

## 6. 公开前自查

- 用自己的话写下一个结论：**整体答对率相同，不代表 GRPO 学到的信号相同**。说明日志里的哪两项帮助区分这两件事。
- 把笔记发布为课程允许的可访问网页，并在未登录窗口检查正文和 SwanLab 证据的访问权限。任务要填的是**笔记正文链接**，不是本地路径或单独的 SwanLab 链接。
- 未代提交。任务显示的截止时间已过，是否接受补交以任务页或课程方为准。
