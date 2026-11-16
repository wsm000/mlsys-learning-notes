# Task 5 / Task 6 团队约定（Lead 维护，所有成员先读）

更新时间：2026-11-15（Lead 实测/核对）

## 1. 目标（两个 GitHub Issue，同一个 Mini-SGLang 学习计划第二期）

- **Task 5** = [cpp-llm-engine#22](https://github.com/lynnyulinlin-debug/cpp-llm-engine/issues/22)「量化推理与 Attention 后端优化」，截止 11-14 12:00（已过期，仍要补交）
- **Task 6** = [#23](https://github.com/lynnyulinlin-debug/cpp-llm-engine/issues/23)「投机解码、CUDA Graph 与综合压测」，截止 11-17 12:00
- Issue 正文的打卡任务（4.1 必做、4.2 必做、4.3/4.4/4.5 可选）与打卡模板（群昵称/环境/系统/AI:人工占比/卡点）见 issue body，**评论正文必须按模板开头**。

## 2. 运行环境（Lead 已核对）

- **执行机**：`ssh vm-60`（内网 `10.5.100.60`, user `simin`）。RTX 4090 D 24 GiB，驱动 570.211.01 / CUDA 12.8，Ubuntu 22.04，24 核，内存 23 GiB（可用约 12 GiB）。
- **Python**：`~/mini-sglang/.venv/bin/python` = Python 3.10.12 + torch 2.9.1+cu128 + flashinfer + sgl_kernel + tvm-ffi。`python -m minisgl --help` 正常。
- **模型**：`Qwen/Qwen3-0.6B` 已在 `~/.cache/huggingface/hub`（离线可用，**不要联网下模型**；需要别的模型先问 Lead）。JIT 缓存 `~/.cache/flashinfer`(46M)、`~/.cache/tvm-ffi`(2M) 已存在。
- **磁盘警告**：vm-60 `/` 已用 99%，**仅剩约 2.4 GB**。禁止 git clone 大仓库（SGLang 源码用 curl 单文件拉取）、禁止写大文件、日志单文件 < 5 MB，用完清理。本机 Windows 磁盘充足。
- **本地 Windows 工作区**：`C:\\Users\\86150\\Documents\\ChatGPT\\cs336复习\\hello-gpu`（git 仓库 wsm000/mlsys-learning-notes，**不要执行任何 git 命令**，提交由 Lead 统一做）。本地 `mini-sglang/` 是源码只读参考副本（与 vm-60 版本一致，2026-10-25 快照），**不要修改它**。
- **网络**：Windows 侧直连 GitHub 不通（schannel 坏）；vm-60 可直连 GitHub（`curl -sL https://raw.githubusercontent.com/...`、api.github.com 均可）。需要上游源码/issue 内容一律从 vm-60 拉，`scp` 回本地。
- **本地跑图**：`.venv-task3\\Scripts\\python.exe` 有 Pillow 12.3（可用于渲染终端风格 runshot PNG，参考 `courses/10-dataflow/code/task5/render_runshots.py`）。

## 3. GPU 串行协议（两个 Task 同时跑，必须遵守）

所有 GPU 跑批（启动 server、LLM 推理、benchmark、ncu 等）都必须串行：

```bash
flock -w 3600 ~/tt56_gpu.lock -c 'cd ~/xxx && ... 2>&1 | tee ~/xxx/log'
```

- **单次持锁目标 ≤ 15 分钟**；长实验拆段，每段各自 flock。
- 启动前先 `nvidia-smi` 看显存/占用；自己启动的 server 用 trap 清理（`trap "kill $PID" EXIT`），退出前 `pkill -f "minisgl.*--port <自己的端口>"`。
- **端口分域**：Task 5 用 1919/2019；Task 6 用 1920/2020；SGLang 调研不用 GPU。
- 工作目录分域：Task 5 在 `~/minisgl-task5-work/`（`~/mini-sglang` 的源码副本 + `PYTHONPATH=~/minisgl-task5-work/python` 覆盖），Task 6 直接用 `~/mini-sglang` 基线（只写 `~/minisgl-task6-work/` 脚本）。**不要改 `~/mini-sglang/python` 里的源码**（Task 6 基线要用纯净版）；Task 5 要改也只在副本里改。
- 不要 kill 别人的进程；不要动 `nvidia-smi` 里 PID 3480905 那个进程（历史遗留，Lead 已知）。

## 4. 从 Windows 操作 vm-60 的正确姿势（避免 PowerShell 转义坑）

1) 本地用 `write` 工具写一个 LF 结尾的 `.sh` 文件；
2) `Get-Content -Raw xxx.sh | ssh -o ConnectTimeout=10 vm-60 "bash -s" 2>&1` 执行（**不要**在 `ssh vm-60 '...'` 里写含引号/反斜杠/`\\n` 的复杂命令，PowerShell 会吃掉转义）；
3) 需要回收产物：`scp -q vm-60:~/path/file ./local_dir/`；
4) 反向上传：`scp -q ./local_file vm-60:~/path/`。

## 5. 产物与格式（对齐 Task 0-3 已有笔记，质量线很高）

参考：`Mini-SGLang第二期-Task3-打卡笔记.md`（243 行，含 file:line 源码引用 + 实测表格 + 诚实边界）、`task3-evidence/`（日志 + 脚本 + `provenance.md5` + `figures/runshot_*.png`）、`Task3-Issue17-评论模板.md`。

每个 Task 交付：

| 文件 | 说明 |
|---|---|
| `Mini-SGLang第二期-TaskN-打卡笔记.md` | 主笔记：开头打卡模板块（群昵称 empty / 环境 云 GPU（vm-60 RTX 4090 D 24GB）/ 系统 Linux / AI:人工 70:30）/ 核心结论先给答案 / 每小节源码引用 `path:line` + 实测表格 + 结论 / 诚实标注没做或做不动的部分 |
| `TaskN-IssueM-评论模板.md` | 可直接粘贴到 issue 的评论正文（带群昵称/GitHub ID wsm000/环境/占比模板头），**正文控制在 3000-6000 字**，含关键表格与图片占位说明 |
| `taskN-evidence/` | 真实日志（`*.log`）、实验脚本（`*.py`/`*.sh`）、补丁（`*.patch`）、`provenance.md5`（源码与脚本 md5）、`figures/runshot_*.png`（由真实日志渲染，非手绘） |
| vm-60 侧 | `~/minisgl-taskN-evidence/` 放原始产物，保证可复现 |

硬性要求：

- **每个数字都必须能追溯**到 `taskN-evidence/` 里的一份日志/脚本（Lead 会抽查）。禁止编造数据、禁止把别人的 benchmark 数据写成自己的。
- 引用 SGLang / mini-sglang 上游源码必须给 **commit SHA + 路径 + 行号**（从 `_sglang-ref/` 的调研简报里取，不要凭记忆写行号）。
- 未做/失败/受限（如 SGLang 装不上、磁盘不足、FP8 kernel 不支持）要明写「卡点」，不要粉饰。
- 中文写作，术语保留英文；表格优先，行内公式用 `$...$`。

## 6. 汇报节奏

- 里程碑完成后用 `send_message` 给 `lead` 发简报（≤15 行：已完成 / 关键数字 / 阻塞 / 下一步）。
- 里程碑：① 环境+测量脚手架跑通（含一次 bf16 smoke 数字）；② 主实验跑完（原始日志落盘）；③ 笔记+评论模板+图 draft 完成。
- 遇到 30 分钟解决不了的阻塞（例如 FP8 路径不可行、SGLang 源码找不到、显存/磁盘爆），立刻报告并给出替代方案，不要硬扛。
