# Datawhale Agentic RL · Task01 环境准备与基础概念

> 当前状态：已完成环境验收、概念练习、两次单步对照及一轮教程配置的 10 步 GRPO。完整运行实际更新 7 次，保存了最终采样权重。SwanLab 记录已保留，学习任务尚未提交。

## 1. 训练到底在哪跑？

- **实验脚本（本机）**：读数据、组织 prompt、给回答打 reward、控制训练循环。
- **PyTRIO（云端）**：按当前策略生成回答，计算梯度并更新模型。按教程跑不需要本地 GPU；免费注册不代表账号一定有可用训练额度。
- **SwanLab**：记录指标与超参数，不负责训练。要生成可供评审查看的运行链接，课程建议在线记录。

## 2. 环境检查：实际观察

| 位置 | 已核实 | 还未解决 |
|---|---|---|
| Windows | Git 已安装；可用空间约 14.25 GiB；Python 标准库通过 HTTPS 访问 GitHub、PyPI、PyTRIO 首页和 SwanLab 首页 | 默认 Python 是 3.10.2，终端找不到 uv；探测 GSM8K 页面时超时；未验证 SDK 登录和训练接口 |
| Linux VM（当前实操环境） | 清理后家目录所在磁盘约 5.5 GiB 可用；已有 uv 0.11.16 和 Python 3.13.13；GitHub、PyPI、PyTorch CPU 软件源、PyTRIO 和 SwanLab 主页 HTTPS 检查通过 | Hugging Face、数据 API 和镜像探测超时；主页可达不代表 API 已登录或有额度 |

历史备选：Windows 路线已在隔离目录安装 `uv 0.13.12` 与 `Python 3.13.18`，未替换系统 Python。构建纯源码包 `pwinput==1.0.3` 时，沙箱拦截了临时目录写入。未改权限或关闭证书验证；清理空间后改走 Linux VM。

## 3. 手算一组 GRPO，并在代码里追踪结果

同一道题采样四次，得到奖励 `[1, 0, 1, 0]`。Task01 同步版代码用 `advantage = reward - mean_reward`；这个实现没再除以组内标准差。

- 学员手算：组内平均 reward = **0.5**；四个 advantage = `[0.5, -0.5, 0.5, -0.5]`。
- 直觉：reward 是判卷的绝对分，advantage 是相对于同题其他答案的学习信号。它不是概率，也不表示概率直接改了 50 个百分点。

对照同步版代码：

1. [同一题组内采样与计算 advantage](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/grpo/01-demo-sync.py#L360-L413)：用 `group_size` 采多个回答；收集 reward 后减去组均值。
2. [构造 token 级训练输入](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/grpo/01-demo-sync.py#L416-L445)：将一个回答的 advantage 复制到其生成的每个 token；提示词仍作为上下文，但预测提示词本身的位置 advantage 为 0。
3. [提交内置 loss 计算梯度](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/grpo/01-demo-sync.py#L627-L633)：传入 token、采样时的 logprob 和 advantage。正负分别提供鼓励和抑制的方向，不保证单个 token 的概率一定按同样幅度变化。

### 易混点：平均 reward ≠ 平均 advantage

| 同一道题的 reward | 平均 reward | 各回答的 advantage | 组内训练信号 |
|---|---:|---|---|
| `[1, 0, 1, 0]` | 0.5 | `[+0.5, -0.5, +0.5, -0.5]` | 有：能区分好坏 |
| `[1, 1, 1, 1]` | 1 | `[0, 0, 0, 0]` | 无：没有相对好坏 |
| `[1, 1, 1, 0]` | 3/4 | `[+1/4, +1/4, +1/4, -3/4]` | 有：学员算出了均值与最后一条的负优势 |

减去组均值后，**组内 advantage 的均值总是 0**；只有当每个 advantage 都是 0 时，这组才没有相对学习信号。[同步版代码](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/grpo/01-demo-sync.py#L614-L622)先记录组平均 reward，再把这种同分组计为退化组并跳过，不把它送进训练。因此，高平均 reward 与高退化组占比可以同时出现。

## 4. 首跑前检查

- 已取得课程仓库的源代码，commit 为 `ec51068085d647775915a91ce8441cb3441e4ccf`。这一版锁定 PyTRIO 0.2.10 和 SwanLab 0.10.4，使用 CPU 版 PyTorch；SDK 版本以当前仓库锁文件为准。
- [实验脚本的记分逻辑](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/01-demo-sync.py#L658-L693)：`reward` 是每题组均分再取平均；`frac_degenerate` 是同分组占比；`train_tokens` 统计发送给训练的非零 advantage token。小规模首跑优先看训练 token 是否大于 0、优化器更新是否完成，不用单次短跑的 reward 证明效果。

- **GSM8K 下载验证**：虚拟机访问 Hugging Face 与镜像均超时。改从 [OpenAI 原始 GSM8K 仓库固定提交](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) 获取训练集，实测共 7,473 条，含 question 与 answer。SHA-256 为 `17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465`。新增独立本地数据入口，不改上游 GRPO 文件。

- **VM 上的零额度实测（非 LLM 训练）**：取原版 GSM8K 的一道题，用上游的标准答案解析和打分函数给四个预设答案评分。实测 reward = `[1, 1, 1, 0]`，组均值为 0.75，advantage 为 `[0.25, 0.25, 0.25, -0.75]`。再对一个只有四个候选动作的 softmax 玩具策略做一次解析梯度更新：错误动作概率从 25.00% 降到约 20.61%。这个结果验证了方向，不代表 Qwen、PyTRIO 或正式 GRPO 训练的结果。

## 5. 首次正式 GRPO 试跑

- 运行环境：`vm-60` 调度、打分和加载本地原始 GSM8K；采样与训练由 PyTRIO 云端执行。项目使用 Python 3.13、PyArrow 24.0.0、PyTRIO 0.2.10、SwanLab 0.10.4、CPU 版 PyTorch 2.13.0 和 datasets 5.0.0。脚本帮助页、7,473 条训练样本读取、PyTRIO 模型访问和 SwanLab 登录均已实际验证。
- 参数：`Qwen/Qwen3.5-4B`，`steps=1`，`batch-size=2`，`group-size=4`，`max-tokens=512`，`seed=42`，`loss-fn=importance_sampling`，`swanlab-mode=online`。
- 结果：程序正常退出。`Step 0` 是从 0 编号的第 1 步。

| 指标 | 实测值 | 解释 |
|---|---:|---|
| 平均 reward | 1.000 | 两题共 8 个回答全部答对 |
| `frac_degenerate` | 100% | 两个组内都完全同分 |
| `datums` / `train_tokens` | 0 / 0 | 所有 advantage 都是 0，未送样本计算梯度，也没执行优化器更新 |
| `rollout/avg_gen_len` | 142.9 | 实际回答平均生成长度，不等于 512 的上限 |
| `loss_mean` | n/a | 本批次没有执行 loss 计算，而不是 loss 等于零 |

- [SwanLab 试跑记录](https://swanlab.cn/@blackswan0931/agentic-rl-lab-grpo/runs/bfnefhrx)。脚本保存了 sampler 权重，但这不证明参数更新。
- 用户查看后反馈本次几乎没花钱，未提供具体扣费。先导试跑实际做了采样，但没有参数更新；这个费用不能直接外推到有更新或更多步数的实验。若要验证一次真实更新，可保持超参数不变，换一小批有一定难度的题；未自动重跑。
- 学习任务尚未提交；仍需实际任务页确认是否允许补交和记录链接的可见性。

## 6. 第二轮日志预测（练习，未运行）

- 假设 A 题四条奖励为 `[1, 1, 1, 0]`，B 题为 `[0, 0, 0, 0]`。A 组均分为 0.75。学员算出的标准化 advantage（若除以组内总体标准差）约为 `[+0.577, +0.577, +0.577, -1.732]`；课程同步脚本只减均值，实际输入为 `[+0.25, +0.25, +0.25, -0.75]`，符号不变。B 题全部同分，按脚本跳过。
- 整步的预期日志：`reward=0.375`、`frac_degenerate=50%`、`datums=4`（四条 A 题回答均非空时）和 `train_tokens>0`。若 API 调用成功，脚本会执行优化器步骤；这些不是已取得的实验结果。

- **公平比较训练前后**：保留更新前的模型作为基线，但分数是测出来的结果，不需要固定。应固定一套不参与训练的评测题、提示词、采样预算与设置、评分规则和指标，只更换训练前后的权重。换了训练题得到的 rollout reward（如 1.000 与假设的 0.375）不能直接用于比较模型能力。

- **评测的答题预算也要对齐**：学员指出，每题只答一次与答四次取任一正确不是同一指标（分别类似 `pass@1` 与 `pass@4`）。若单次正确率为 50% 且多次作答独立，四次至少一次正确的概率为 93.75%，即使模型权重没有变化。训练时的 `group_size=4` 用来构造组内学习信号，不能用来替代公平的固定评测预算。

## 7. OPD：谁生成训练数据（概念练习）

- 学员判断正确：教师提前写好答案，学生仅拿来模仿，不是这里的 on-policy 蒸馏；OPD 用学生当前策略刚生成的回答，教师对这些回答里实际出现的 token 在其上下文中给出概率。
- GRPO 的这次任务以最终答案对错给整条回答 reward，四条同分就没有组内相对信号；OPD 的教师反馈可在 token 层面提供不同的信号，即使最终的对错相同。这里尚未运行 OPD 实验。

- **Token 级概率对比**：在相同上下文里，学生已生成的 token 概率为 0.60，教师给它 0.15。以教师对数概率减学生对数概率作为反馈，`log(0.15 / 0.60) = log(0.25) ≈ -1.386`。学员判断正确：这是一个降低该 token 概率的信号，不是对整条回答判错。

- **样本信号与全分布信号**：仅采到 A 的记录没有 B 的直接教师评分；在只有两个选项的模型里，A 概率下降时，B 会因归一化上升。用教师全分布做交叉熵，对应最小化前向 KL（差一个与学生无关的常数）；对 B 的 logit 的梯度为 `p_student(B) - p_teacher(B) = 0.40 - 0.85 = -0.45`。
- **重要性采样不能补出未观测的评分**：它用 `p_student(token) / q(token)` 对行为策略 q 实际采得且已评分的 token 重加权。若 q 永远不采 B，而当前学生会采 B，单靠重加权无法恢复 B 的贡献；需要让 q 有覆盖，或直接用教师全分布。 在固定前缀的练习中，旧策略 q(B)=0.10 而当前学生 p(B)=0.40，学员选对权重 `0.40 / 0.10 = 4`；`q(B) × 4 = p(B)`。旧策略采到 B 越少，单次采到的权重可能越大，带来更高的估计方差。

- **重新采样的代价**：用当前策略采样能减少旧批次缺少当前常见 token 的问题，也减少对少数大权重样本的依赖。例如独立采 4 次，若 B 的概率从旧策略的 0.01 变为当前策略的 0.40，至少采到一次 B 的概率约从 3.94% 变为 87.04%。代价是重新生成并计算反馈的时间、算力或额度，不等于训练 loss 变大。

- **复用旧批次时的策略漂移**：如果第 1 次更新前当前策略与这批样本的采样策略相同，概率比为 1。复用同一批数据时，分母一直是生成样本时的旧概率；如果当前策略在更新中逐渐偏离旧策略，第 10 次更容易出现远离 1 的比率，但单个 token 的比率不必单调变化。

- **PPO 裁剪练习**（不是新实测）：令概率比为 1.4、裁剪区间为 [0.8, 1.2]。正 advantage 为 +1 时，`min(1.4, 1.2)=1.2`，超过上界不再增加这项奖励；负 advantage 为 −1 时，学员判断 `min(-1.4, -1.2)=-1.4`，保留对坏回答变常见的惩罚。裁剪作用于目标项，不是对实际概率比的硬约束。

- **回到真实试跑：换损失不能产生信号**。若两道题依旧都是组内全同分，课程脚本在调用损失函数前就跳过两组。学员判断只把 `importance_sampling` 换成 `ppo`，在同样的采样结果下 `train_tokens` 仍然是 0。若后续只想验收一次真实更新，先保持其他配置不变，仅换一小批训练题；检查 `train_tokens > 0` 且优化步骤成功。要判断模型能力是否提升，则另用固定的留出集做前后对照。

## 8. 只换题的一步对照

- 实验问题：保留相同模型、采样配置和损失，仅更换训练样本，能否出现组内有对有错的回答，从而产生一次非零更新？
- 已按原始 GSM8K 固定训练集选定零起始行号 `1802`（带多次改变的数量递推，参考解含 7 个算式）和 `5765`（按阶段累计用量，参考解含 6 个算式）。首跑的第 0、1 行参考解各只有 2 个算式。算式数量是选题线索，不保证模型会答错。
- 运行方案：`Qwen/Qwen3.5-4B`、1 步、2 题、每题 4 次、最多 512 生成 token、seed 42、`importance_sampling`、SwanLab 在线。只重排这两道训练题到前两行，保留上游计算与更新逻辑；额外记录每组分数以便解释。
- **实测：本轮成功执行一次优化更新。** 退出码为 0，日志显示 `reward=0.250`、`frac_degenerate=50%`、`datums=4`、`train_tokens=1768`、`rollout/avg_gen_len=437.0`、`loss_mean=0.0525`。原脚本先等待 `optim_step.result()` 成功返回，再打印本步指标，并在结束后保存 sampler 权重。

| 训练题编号 | 四次 reward | 四条 advantage | 处理 |
|---|---|---|---|
| 1802 | `[0, 0, 0, 0]` | `[0, 0, 0, 0]` | 同分组，跳过 |
| 5765 | `[0, 1, 0, 1]` | `[-0.5, +0.5, -0.5, +0.5]` | 四条回答都进入更新，共 1,768 个生成 token |

- [SwanLab 第二轮记录](https://swanlab.cn/@blackswan0931/agentic-rl-lab-grpo/runs/7obmeqy0)。平均 reward 从首轮 1.000 下降至 0.250，但本轮相对信号非零并完成更新。换了题且这是更新前的采样分，不能据此比较两版模型的能力。第二轮实际费用未核对；未做留出集评测或提交。

## 9. 教程配置：完整 10 步

- 配置：从 `Qwen/Qwen3.5-4B` 基础模型新开训练，不接前两次权重；使用原始 GSM8K 训练题顺序，保留经校验的本地数据加载。
- 10 步 × 每步 4 题 × 每题 8 次采样，共 320 条回答；每条最多 512 个生成 token，`importance_sampling`、seed 42、SwanLab 在线。参考[课程命令](https://github.com/datawhalechina/agentic-rl-lab/blob/ec51068085d647775915a91ce8441cb3441e4ccf/experiments/grpo/start.md#L15-L27)。
- **实测完成**：耗时约 8 分 33 秒，10 步日志齐全、退出码 0；7 步完成参数更新，3 步跳过。40 个题组中 31 个同分、9 个产生信号；72 条回答、23,007 个生成 token 进入更新。320 次训练采样中 297 次判对（约 92.8%，不是评测正确率）。

| Step（从 0 开始） | 平均 reward | 退化组比例 | train_tokens | loss_mean |
|---:|---:|---:|---:|---:|
| 0 | 1.000 | 100% | 0 | n/a |
| 1 | 0.938 | 75% | 2560 | 0.0999 |
| 2 | 0.938 | 50% | 6100 | 0.0279 |
| 3 | 0.750 | 100% | 0 | n/a |
| 4 | 0.875 | 75% | 1817 | -0.0449 |
| 5 | 0.906 | 50% | 4185 | -0.0025 |
| 6 | 0.969 | 75% | 2192 | -0.0021 |
| 7 | 0.938 | 75% | 3495 | 0.0300 |
| 8 | 0.969 | 75% | 2658 | 0.0386 |
| 9 | 1.000 | 100% | 0 | n/a |

- 第 4 步（日志 `Step 3`）平均 reward 为 0.750，却没有任何一组内部有分差。这证明组间差异不能替代 GRPO 需要的组内差异。
- [SwanLab 10 步记录](https://swanlab.cn/@blackswan0931/agentic-rl-lab-grpo/runs/nqc1qkkk)。最终采样权重：`trio://run_c73qbj52tzwf/sampler_weights/grpo-sync-qwen35-4b-gsm8k-importance-sampling-steps10`。这不是包含优化器状态的续训检查点。
- 实际费用以 PyTRIO Usage 为准，未核对账单。不同 step 使用不同的训练题，训练 reward 不用于证明模型能力提高；未执行留出集评测，也未提交学习任务。

参考：[官方 Task01](https://datawhalechina.github.io/agentic-rl-lab/experiments/getting-started/) · [GRPO 实验](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/) · [PyTRIO 模型与定价](https://pytrio.com/home/pricing)
