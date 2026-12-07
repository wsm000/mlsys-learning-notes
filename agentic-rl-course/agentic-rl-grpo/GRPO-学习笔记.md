# GRPO 训练实战与实验分析

> Datawhale Agentic RL Lab · [官方实战页](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/run.html) ｜实验时间：2026-12-06 ｜平台：vm-60 + PyTRIO + SwanLab
>
> **结论先看：** 同题回答才相互比较。基线的 Step 3 平均 reward 为 0.750，但四个组都同分，进入 loss 的 token 数为 0。判断训练有没有发生，要同时看退化组比例、有效 token 数与优化步骤，不能只看 reward。

## 1. 这次学什么，怎么学

1. **先算一组。** 一题四答得分 `[1, 0, 1, 0]`。组均分 0.5，该课程实现的 advantage 为 `[+0.5, −0.5, +0.5, −0.5]`。全对或全错时，每个 advantage 都是 0。组内优势的**均值**总为 0，不等于每条优势都为 0。
2. **看一次完整循环。** `保存当前 LoRA 给 sampler → 每题采 G 个回答 → 用最后一个盒装答案打 0/1 → 在同题内减均值 → 构造 token 训练数据 → 调用 loss 与优化器 → 记录指标`。下一步用上一步更新后的策略采样。如果本步所有题都退化，就直接跳过优化器。
3. **用真实日志核对。** 先比较两次单步运行，再看教程 10 步实验。先问“优化器有没有执行”，再问“哪些证据能说明模型变强”。
4. **只改一个训练选项。** 保留相同模型、训练题顺序和采样预算，比较 importance sampling、PPO、CISPO；再用完全相同的一组合成 logprob 单独验证裁剪差别。

**GRPO 的关键是组内基线，不是换一个新模型打分。** 这里不训练 value/critic 模型。演示代码用 $A_i = r_i-\bar r$；[DeepSeekMath](https://arxiv.org/abs/2402.03300) 的论文版还会做组内标准差归一化，并含相对固定参考模型的 KL 项。这个同步 demo 的客户端训练目标里没有显式的参考模型 KL 项；固定参考策略与当前 rollout 的旧策略也不是同一个概念。

[源码线索：打分与 GSM8K 答案读取](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/01-demo-sync.py#L299-L325) · [采样、组内 advantage 与 token 掩码](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/01-demo-sync.py#L360-L445) · [远程优化与 SwanLab 指标](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/01-demo-sync.py#L585-L708)

## 2. 环境与公平对照设置

- **vm-60**：读数据、打分、组装训练请求；**PyTRIO**：远端采样、模型前向和参数更新、保存 LoRA（CISPO 的自定义 loss 由 vm-60 端用返回的 logprob 求得）；**SwanLab**：记录超参数和每步指标，不负责训练。本实验不依赖 Windows 本机 GPU。
- **统一版本**：Python 3.13.13、PyTRIO 0.2.10、SwanLab 0.10.4、datasets 5.0.0；代码固定在 [`ec51068`](https://github.com/datawhalechina/agentic-rl-lab/tree/ec51068085d647775915a91ce8441cb3441e4ccf)。官方网页还提到更新的异步版；本对照用与基线完全一致的同步脚本，不把 SDK 或同步/异步切换混进变量。
- **数据**：Hugging Face 下载不可用时，用 [OpenAI 原始 GSM8K train.jsonl 固定快照](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) 验证后作为本地入口：7,473 行，SHA-256 `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`。只替换加载入口；训练、打分和优化逻辑保持上游原样。每轮取原始顺序中索引 0–39 的题。
- **配置**：三轮各从 `Qwen/Qwen3.5-4B` 新建 LoRA（rank 32），不续接前一轮；每轮 10 步 × 4 题 × 8 答 = 320 个 rollout；生成上限 512 token，temperature 1.0、top-p 1.0；Adam 学习率 `4e-5`、β₁=0.9、β₂=0.95。`seed=42` 在这版脚本里设的是本地 NumPy 种子，**没有传给云采样器**，不能据此说三轮生成了同一批回答。CISPO 沿用课程默认比率区间 `[0, 4]`。

## 3. 真实训练结果

### 3.1 先验收：只有选题变了

保留 IS，1 步、2 题、每题 4 答，最多生成 512 token。

| 实际运行 | reward | 退化组 | 送入更新的回答 | 有效 token | 完成优化 |
|---|---:|---:|---:|---:|---:|
| [原始开头两题](https://swanlab.cn/@blackswan0931/agentic-rl-lab-grpo/runs/bfnefhrx) | 1.000 | 2/2 | 0 | 0 | 0 次 |
| [改为索引 1802、5765](https://swanlab.cn/@blackswan0931/agentic-rl-lab-grpo/runs/7obmeqy0) | 0.250 | 1/2 | 4 | 1,768 | 1 次 |

[两题的逐条采样记录](evidence/questions-only/groups.json)显示，索引 1802 的得分是 `[0, 0, 0, 0]`，整组跳过；索引 5765 的得分是 `[0, 1, 0, 1]`，优势为 `[−0.5, +0.5, −0.5, +0.5]`。因此分数更低的那轮反而有训练信号，优化器也成功返回。这里不是在比模型能力：两轮题目不同，只是用具体例子验证“组内有分差才会更新”。

### 3.2 正式对照：每轮 10 步，只改 loss

三个运行均已完成 10 步，保存了各自的最终 **sampler LoRA 权重**，SwanLab 记录状态为已完成。这些权重可供采样使用，不是含优化器状态的续训检查点。PPO 和 CISPO 追加运行的进程退出码均为 0。三轮记录的配置除 loss 与派生名称外一致；终端和 SwanLab 的 **30 个 Step** 对账均通过。

| 损失 / SwanLab | 训练采样判对 | 组内同分 | 优化器成功返回 | 进入 loss 的非零优势 token | 逐步数据 |
|---|---:|---:|---:|---:|---|
| [Importance sampling](https://swanlab.cn/@blackswan0931/agentic-rl-lab-grpo/runs/nqc1qkkk) | 297/320 (92.81%) | 31/40 | 7/10 步 | 23,007 | [CSV](evidence/importance_sampling/steps.csv) |
| [PPO](https://swanlab.cn/@blackswan0931/agentic-rl-lab-grpo/runs/8d0urinp) | 288/320 (90.00%) | 28/40 | 8/10 步 | 31,693 | [CSV](evidence/ppo/steps.csv) |
| [CISPO](https://swanlab.cn/@blackswan0931/agentic-rl-lab-grpo/runs/nhlgmr10) | 284/320 (88.75%) | 26/40 | 8/10 步 | 35,259 | [CSV](evidence/cispo/steps.csv) |

![三组训练曲线：训练采样 reward、组内同分比例、进入 loss 的 token](evidence/learning-curves.svg)

**两处最容易看错的结果：**

- **Step 0** 三组都判对 32/32，但均没有优化步骤；在 **Step 3** 同一批四题上，IS 和 PPO 都是 0.750、四组全同分、0 token，而 CISPO 是 23/32、三组同分、1,856 token 进入 loss。可以确认这次采样产生了不同的训练信号，不能把差异归因于 loss 一项，因为每轮没有共享同一组生成轨迹。
- **CISPO 云端训练没有触发默认裁剪。** 在 8 个执行优化的步骤中，0/35,259 个非零优势 token 被裁剪，各步裁剪比例均为 0，每步的平均概率比介于 0.99971 和 1.00071 之间。因此，这轮证明了自定义 loss 的训练链路可以跑通，并未测到默认裁剪对真实训练结果的贡献。

[SwanLab 精确标量与训练配置](evidence/swanlab-runs.json) · [对账结果](evidence/audit.json)

### 3.3 怎样读 SwanLab 曲线

| 指标 | 这版 demo 的含义 | 容易误读的地方 |
|---|---|---|
| `reward` | 先对每题的 8 答取均分，再在 4 题间取平均。本实验各组大小一致，也等于当步训练采样的判对比例 | 当前策略在**更新前**采样的得分；各步题目不同，不是同一评测集上的趋势 |
| `frac_degenerate` | 全对或全错等组内同分的题组比例 | `100%` 的含义是没有组内信号，不等于已收敛；也不要求 reward 为 0 或 1 |
| `train_tokens` / `datums` | 实际进入 loss 的非零 advantage 生成 token 数 / 回答数 | 不是全部生成的 token，也不是费用口径；部分 token 的梯度仍可能被 PPO 裁剪为零。同步脚本记录非零行前已等到优化器成功返回，但没有逐参数测量 LoRA 变化 |
| `rollout/avg_gen_len` | 训练采样实际返回的平均回答长度 | 不等于生成上限；没有逐条结束原因时，不能从均值判断有多少输出被截断 |
| `loss_mean` | 所选优化目标的监控值；本步跳过时为 `n/a` | 三种 loss 的公式不同，不能拿量级或正负给模型排位 |

**从基线的 Step 3 反推实际发生了什么：** 4 题的组全退化、32 答中判对 24 答。二值奖励且每组 8 答，唯一可能是三组全对、一组全错。每组减去的却是**本组**均分，所以 32 条 advantage 全为零。一个实用的排查顺序是：先确认题组数和全部 reward → 看组内分差 → 看训练 token → 确认优化步骤与最终权重。

## 4. 三种 loss 在同一批 logprob 上的对比

用 $\rho_t=\exp(\log p_{\rm new}(y_t)-\log p_{\rm rollout}(y_t))$ 复用采样时的 logprob。对同一组合成输入，三种方法的组内优势相同，区别是怎么用概率比。这里是给 GRPO 换成 PPO 的裁剪目标，不是为训练加入 PPO 的 critic；下表写的是**要最小化的**单 token 损失：

| 方法 | 目标（省略聚合系数） | 梯度如何处理很大的概率比 |
|---|---|---|
| IS | $-\rho_t A_t$ | 不裁剪；较大的比率会放大梯度权重 |
| PPO | $-\min(\rho_t A_t,\ \operatorname{clip}(\rho_t) A_t)$ | 正优势超过上界、或负优势低于下界时，该项进入平坦区；另一侧未必裁剪 |
| CISPO | $-\operatorname{stopgrad}(\operatorname{clip}(\rho_t))\,\log p_{\rm new}(y_t)\,A_t$ | 裁剪的是作为常数的权重；梯度仍经当前 logprob 回传 |

**vm-60 离线实测（不调用 PyTRIO，也不训练 LLM）**：[源码探针](offline_probe.py) 用课程真实的 CISPO 函数、以及 IS/PPO 教科书参考式，因此不是对 PyTRIO 服务端内置损失的逐位验证。

| 输入 $(\rho,A)$ | IS 梯度 | PPO `[0.8, 1.2]` | CISPO `[0.8, 1.2]` | CISPO 课程默认 `[0, 4]` |
|---|---:|---:|---:|---:|
| (1.4, +1) | −1.4 | 0.0 | −1.2 | −1.4 |
| (1.4, −1) | +1.4 | +1.4 | +1.2 | +1.4 |
| (0.6, −1) | +0.6 | 0.0 | +0.8 | +0.6 |
| (6.0, +1) | −6.0 | 0.0 | −1.2 | −4.0 |

以上梯度是对当前 token **logprob** 的导数，不是模型参数变动量。裁剪目标不是对实际概率比的硬约束。人造样本在 CISPO 默认区间中有 1/6 的有效 token 被裁剪，这个比例不能外推到正式云训练。同步 demo 每步重采样、每批只更新一次，当前策略和采样策略起点很接近；要单独证明 clipping 的因果作用，应记录比率分布或者刻意控制同一批 rollout 的复用次数。

探针还检查了课程打分器：答案为 12 时，`\boxed{120}` 得 0，最后一个盒为 12 时得 1，`\boxed{12.0}` 和不加盒的 12 都得 0。这表明 reward 衡量的是**打分器认可的答案**，其中也含格式因素；并没有观察到模型实际利用打分漏洞。全部用例及数值见[离线结果](evidence/offline-probe.json)。

## 5. 能下什么结论，下一步怎么验证

- **已经验证**：同步训练跑通，数据、采样、组内优势、优化和权重保存都有证据；两次单步和基线的全退化情况证明，只要同题内没有差异，GRPO 就没有这样的相对学习信号。离线合成输入验证了 PPO 与 CISPO 在概率比越界时的梯度处理差别。
- **没有验证**：三个 loss 谁能提升未见题正确率。这是单次、40 题的在线训练对照，各轮采样独立，且各步使用不同训练题。不要把训练 reward 的高低或几百条相关采样当作 held-out 的能力提升证据。
- **下一步（未运行）**：从 GSM8K test 预先固定一批不参与调参的题，比较基础模型与三份权重；固定 prompt、生成上限、解码策略，统一每题一次作答和判分，报告 `正确数 / 总题数` 以及 `有盒且正确` 与 `格式不合规` 的数量。若研究 loss 稳定性，增加独立训练重复；若研究裁剪，另看比率/裁剪频率，而不是只看 reward。费用以账户 Usage/账单为准，本记录不把耗时或 `train_tokens` 换算成金额。

## 6. 复现与自检

复现前先在独立的课程仓库副本检出 `ec51068085d647775915a91ce8441cb3441e4ccf`，准备该提交的 Python 3.13 依赖。已有相同环境时，从课程仓库根目录执行：[数据入口](run_grpo_local.py) 默认读取 vm-60 已有的本地 GSM8K 文件，也可用 `GRPO_GSM8K_TRAIN` 覆盖路径。源码探针和日志核验不产生云端用量。

```bash
# 在课程仓库根目录，GRPO_NOTES_DIR 指向本笔记所在目录
.venv/bin/python "$GRPO_NOTES_DIR/run_grpo_local.py" --check-data
.venv/bin/python "$GRPO_NOTES_DIR/offline_probe.py" experiments/grpo/01-demo-sync.py

# 真正使用 PyTRIO 额度并在线记录 SwanLab；只在需要重跑时执行。
.venv/bin/python "$GRPO_NOTES_DIR/run_grpo_local.py" \
  --base-model Qwen/Qwen3.5-4B --lora-rank 32 \
  --steps 10 --batch-size 4 --group-size 8 --max-tokens 512 \
  --temperature 1.0 --top-p 1.0 --seed 42 \
  --learning-rate 4e-5 --beta1 0.9 --beta2 0.95 \
  --swanlab-mode online --loss-fn importance_sampling
```

可把最后的 loss 换成 `ppo` 或 `cispo`；[同配置执行脚本](run_loss_comparison.sh) 记录了 vm-60 上追加两轮对照的确切命令（它引用 vm-60 现有的历史数据加载器 `~/agentic-rl-task01-data/run-grpo-local.py`；在其他机器宜用上面可配置路径的数据入口）。逐步 CSV 用[日志核验脚本](summarize_runs.py)从终端 Step 行导出，且检查步数、组数、权重保存、SwanLab 上传与非零优势 token 是否一致。另用[离线标量导出器](export_swanlab.py)读取同版本 SDK 本地记录，并用[对账脚本](check_swanlab.py)验证 30 步数据；该流程不会触发云端计算。实验包每个运行子目录还保留了筛选后的终端日志，含所有 Step 行、权重回执与上传回执，不含完整的程序输出。

**自检题：** 每步 2 题、每题 4 答，每条回答 100 个生成 token；A 题得分 `[1,1,1,1]`，B 题得分 `[1,0,1,0]`。问日志的 reward、退化组比例和有效 token 是多少？

<details>
<summary>点开核对答案</summary>

reward = (1 + 0.5)/2 = 0.75；A 组全对而同分，退化组比例 = 1/2；B 组的优势全部非零，所以 `datums = 4`、`train_tokens = 400`。要确认这一步执行了优化，还要看到远端优化器调用成功，而不只是算出有四条候选训练样本。

</details>

## 7. Task 2 学习复盘（互动验收）

Task 1 已经练过组内 advantage、PPO 裁剪和训练前后公平评测。本轮跳过重复练习，重点是 CISPO 的梯度与怎样验证裁剪效果。

1. **从 PPO 过渡到 CISPO。** 对正优势 token，测试例的概率比为 6，CISPO 把系数裁到 4，但保留当前 logprob 的梯度。学习中区分了「梯度的权重」与「权重的导数」：`stopgrad` 不对权重反传，梯度从 logprob 回传。只有正优势时才类似普通加权最大似然；负优势是带负号的权重。
2. **解释为什么未裁剪时不能靠 loss 数值区分学习信号。** 在同一 token、同一 logprob 和优势、同一归一化口径下，未裁剪时 IS 与 CISPO 对当前 logprob 的一阶梯度都为 $-\rho A$。IS 对概率比求导，CISPO 则把概率比视作反传常数。这不是说独立的两轮训练等价。
3. **自己设计配对消融。** 两支固定同一批 rollout、当前模型快照、旧 logprob、advantage、token 掩码和损失归一化。只改 CISPO 的上界（4 或不设上界），只做两次前向与反向，不做优化器更新。这样比较的是裁剪对这个快照的梯度影响，不是长期效果。
4. **纠正对总梯度的误判。** 在同一个参数上，两个 token 的梯度贡献从 `+6, −5.5` 变成 `+4, −5.5`。有符号的和从 `+0.5` 变到 `−1.5`，但大小从 0.5 增到 1.5。学习中指出原来的正项抵消得更多。`clip_fraction` 能说明裁剪是否发生，不能说明合成梯度更小。

**验收结论：**「实验验证确实有优化，还没有验证优化能改善实验结果。」具体来说，这次 CISPO 的优化器成功执行了 8 步，但 35,259 个非零优势 token 都未触发默认裁剪。因此，现有结果验证了自定义 loss 训练链路能跑通；不能把三轮训练采样判对率的差异归因于裁剪，也没有通过固定留出集验证数学能力是否提升。互动环节没有追加云训练。
