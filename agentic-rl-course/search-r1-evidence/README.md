# Search-R1 实验记录与复现

> 收尾状态（2026-12-07）：按用户明确要求，已删除本轮 Search-R1 与此前 GRPO 实验的全部 19 个云端 checkpoint，复查数量为 0。历史权重 URI 已失效；保留脚本、评测与指标用于离线复核。删除对象共 10,755,768,529 字节，见[清理回执](checkpoint-cleanup-20261207.jsonl)。

这些脚本复用官方实验代码，保存学习过程中真实运行的结果。训练编排在 vm-60 上运行，采样与 LoRA 更新由 PyTRIO 服务完成，SwanLab 记录训练过程。

## 固定版本

- 上游代码：https://github.com/datawhalechina/agentic-rl-lab/tree/4f801ceba56a3e82b22384a949b4d2f7ae302f36/experiments/search-r1
- 远端根目录：`/home/simin/search-r1-study-20261207`
- Python：`/home/simin/agentic-rl-task01-run/agentic-rl-lab/.venv/bin/python`
- PyTRIO 0.2.10、SwanLab 0.10.4、transformers 5.13.0。
- 数据版本、每个 split 的 SHA-256 和问题直接重叠检查见 [data-manifest.json](data-manifest.json)。

## 先完成基础核验

把脚本放在上游仓库根目录，确认已经完成 PyTRIO 和 SwanLab 登录，再执行：

```bash
python experiments/search-r1/prepare_data.py
python environment_probe.py
python preflight.py
python advantage_probe.py
python data_manifest.py
```

`preflight.py` 调用一次 Wikipedia 和一次 PyTRIO capabilities 查询，不更新模型。`advantage_probe.py` 用人造轨迹检查奖励退化及训练 token 对齐，不调用模型。`data_manifest.py` 仅检查问题字符串的大小写/空白归一化后重叠，不是语义污染审计。

## 运行正式实验

```bash
python evaluate_recorded.py --label base-wikipedia-70
python train_recorded.py
python verify_training.py --run-dir train20-wikipedia --require-complete --output training-validation-final.json
python evaluate_recorded.py --label step20-wikipedia-70 --checkpoint ACTUAL_FINAL_SAMPLER_WEIGHTS
python analyse_evaluation.py --base eval-base-wikipedia-70.jsonl --checkpoint eval-step20-wikipedia-70.jsonl --output paired-step20-analysis.json
python analyse_evidence.py --input eval-step20-wikipedia-70.jsonl --output evidence-step20-analysis.json
```

训练有实际服务消耗，以上命令是复现说明，不表示已执行所有步骤。应先读已有 manifest，避免重复提交训练。`train_recorded.py` 的20步从 Base 新建 LoRA，每步8题、每题8条轨迹；训练温度1，评测温度0；均最多4次搜索。记录 hook 仅保存原实现返回的数据、日志和 checkpoint 路径，不改写 reward 或策略损失。

脚本为保护结果，通常拒绝覆盖既有输出；重新实验请使用独立目录或新的 label。训练完成的判断应同时检查 `completed=true`、20条指标、20组 rollout 文件、最终权重路径，而非只看终端进度条。

## 已完成与未完成

已完成：基础核验、2题×4条真实轨迹诊断、单步训练、Base 和单步 checkpoint 各70题评测。单步对照为15→14题，不支持稳定提升结论。

20-step 正式训练和最终70题评测已完成：原始EM 15/70→26/70，格式合规32/70→52/70，平均搜索3.000→2.629。配对13题改善、2题退步（其中1题为日期等价表达被EM判错），净增11题。本地归档包含完整评测消息、manifest、配对分析、20行训练指标及远端既有最终训练验证报告；不包含训练原始rollout，故本地只能复核训练清单、指标与报告一致，不能重新逐条验证1,280条训练轨迹。权重仅记录URI，未重新验证可访问性。固定证据B方案、多seed实验和预算8次消融尚未执行。

## 离线复核归档

完整总结见[学习笔记](../search-r1-notes.md)。[最终配对分析](paired-step20-analysis.json)、[训练完成清单](train20-manifest-final.json)、[逐步指标](train20-metrics-final.jsonl)和[既有训练验证报告](training-validation-final.json)保留原始记录。三组评测 JSONL 保留全部 query/observation，并各有 SHA-256 manifest。

在本目录执行以下命令，无需 API key，不调用模型或检索服务；输出名需尚不存在：

```bash
python -B check_evaluation_integrity.py
python -B analyse_evaluation.py --base eval-base-wikipedia-70.jsonl --checkpoint eval-step20-wikipedia-70.jsonl --output paired-step20-rechecked.json
```

上面的完整性检查核对记录内部一致性，不独立验证每条回答的语义正确性。重新训练所需的上游源码与数据请按固定版本准备；本归档不含训练原始 rollout 或权重二进制。

## 解释边界

- 训练 rollout reward 来自每步不同题目，不是留出集曲线。
- HTTP成功与空结果、相关性、证据充分性不同。
- 答案别名在证据中出现只是人工复核候选指标，不证明推理或引用忠实性。
- 70题是固定开发集，一次训练不能证明稳定泛化；训练集与dev没有完全相同问题字符串，但完整test池有10题重叠。
- 在线检索结果随时间变化；固定seed和temperature=0不能消除环境变化。
- 远端模型与本地tokenizer的不可变revision尚未建立。
- 本地SDK可检查输入与计数契约，服务端完整loss实现未审计。
