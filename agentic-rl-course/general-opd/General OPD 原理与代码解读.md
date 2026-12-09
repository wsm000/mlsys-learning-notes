# General OPD 原理与代码解读

参考：[Datawhale General OPD 实验](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/) · [固定版本的同步脚本](https://github.com/datawhalechina/agentic-rl-lab/blob/4f801ceba56a3e82b22384a949b4d2f7ae302f36/experiments/general-opd/01-demo-sync.py)。

本篇把一次 OPD 更新从采样一直追到优化器，重点区分谁生成训练轨迹、谁给轨迹打分，以及两个 logprob 差各自做什么。

## 1. 为什么要让学生自己生成？

学生写到 `3+5=` 后采样出 `7`，就让两边在同一个前缀（题目加学生已生成的内容）下给 `7` 打分，而不是拿老师另写的 `8` 来比。是否 on-policy 看的是训练用的 **completion 由哪个策略实际采样**。固定题目没关系；如果始终用老师生成的答案训练，即使每步都刷新 student sampler，也不是学生的 on-policy 数据。

这个 demo 用采样 token 的 logprob 差构造优势：`d = student_logprob − teacher_logprob`，`A = −β × d`。同一前缀下 student 给 `7` 的 logprob 为 `−1`、teacher 为 `−3`，在 `β=1` 时，我算出 `d=2`、`A=−2`。学生比老师更偏爱该 token，所以这项训练信号会抑制它。`d` 不是整个分布的精确 KL，`A` 也不是概率改变量。

## 2. 顺着一次同步 step 读源码

| 环节 | 读码结论 |
| --- | --- |
| [导出 student 权重](https://github.com/datawhalechina/agentic-rl-lab/blob/4f801ceba56a3e82b22384a949b4d2f7ae302f36/experiments/general-opd/01-demo-sync.py#L302-L308) | 采样器使用导出的快照。训练端从 v0 更新到 v1 而不重新导出时，下一批仍由 v0 生成；demo 默认每步刷新。 |
| [student 采样并保留旧 logprob](https://github.com/datawhalechina/agentic-rl-lab/blob/4f801ceba56a3e82b22384a949b4d2f7ae302f36/experiments/general-opd/01-demo-sync.py#L327-L341) | 记录实际采出的 token 和生成时学生的 logprob。 |
| [teacher 给同一轨迹打分](https://github.com/datawhalechina/agentic-rl-lab/blob/4f801ceba56a3e82b22384a949b4d2f7ae302f36/experiments/general-opd/01-demo-sync.py#L184-L200) | 输入 prompt 和学生生成的 token，只截取 completion 的 logprob。老师不替学生重新生成，也不参与优化。 |
| [算优势、构造 Datum、更新](https://github.com/datawhalechina/agentic-rl-lab/blob/4f801ceba56a3e82b22384a949b4d2f7ae302f36/experiments/general-opd/01-demo-sync.py#L344-L359) | 优势来自两边给同一 token 的 logprob 差；训练用旧学生和当前学生的 logprob 计算重要性权重。 |

重要性采样的分母对应实际采样方：若旧学生概率为 `0.2`、当前学生为 `0.3`、teacher 为 `0.1`，比值是 `0.3 / 0.2 = 1.5`。teacher 的 `0.1` 只用于计算优势，不进入这个比值。

### 为什么只补 `len(prompt_ids) - 1` 个零？

[Datum 构造](https://github.com/datawhalechina/agentic-rl-lab/blob/4f801ceba56a3e82b22384a949b4d2f7ae302f36/experiments/general-opd/01-demo-sync.py#L203-L236)中，每个输入位置预测下一 token。以 prompt `[101, 102, 103]`、completion `[201, 202]` 为例：

| 输入位置 | 101 | 102 | 103 | 201 |
| --- | ---: | ---: | ---: | ---: |
| 预测目标 | 102 | 103 | 201 | 202 |
| `padded_advantages`（`β=1`） | 0.0 | 0.0 | 0.7 | −0.2 |

假设 student 的两个 logprob 为 `[-1.2, -0.4]`、teacher 为 `[-0.5, -0.6]`，就能得到两个 completion 的优势 `[0.7, -0.2]`。前两格预测的是题目，不计 OPD 损失；`103` 预测 `201`，所以保留 `0.7`。题目仍留在模型输入里。如果只把 `β` 从 `1` 改成 `2`，我得到 `[0, 0, 1.4, -0.4]`，补零位置不变。单 token prompt 直接预测首个 completion token，不必补零。

## 3. 容易混淆的两个差值

- **蒸馏信号**：同一 token 上，`log p_rollout − log p_teacher` 的相反数乘 `β`，是此处的 advantage。日志中的 `reverse_kl` 是实际采样差的平均，不是精确 KL；单次样本均值可以是负数。
- **重要性权重**：`log p_current − log p_rollout` 是重要性比率的对数，指数后才是比率。分母来自真实生成这条回答的学生版本，不是 teacher。[PyTRIO 输出约定](https://docs.pytrio.com/en/guide/loss_fn#importance_sampling)中的 `logprobs` 是前向时训练端的分数。
- 如果训练端从 `v0` 更新成 `v1`，但采样器还拿着 `v0`，下一批仍由 `v0` 生成。重要性加权不会让这批回答变成 `v1` 重新生成的轨迹。
