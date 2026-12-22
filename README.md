# slm-lab

小语言模型（Small Language Model, SLM）训练、微调与评测实验仓库。记录从 PyTorch 底层训练循环、手写 Transformer 到 LoRA 微调、独立评测与工程化落地的完整实践过程。

## 阶段路线

- [ ] **阶段 1：PyTorch 基础与训练循环** — 张量操作与广播、手写线性回归梯度下降、MNIST MLP 训练闭环与常见故障排查
- [ ] **阶段 2：理解 Transformer** — 从零实现字符级小 GPT，掌握注意力、位置编码、batch 构造与学习率调度
- [ ] **阶段 3：微调小模型** — 使用 `transformers` 与 `peft` 对 0.5B～1.5B 开源模型进行 LoRA 微调，并对比准确率、延迟与单次成本
- [ ] **阶段 4：自我小模型（收关项目）** — 走完数据构造、基线对比、微调与评测闭环，并将流程迁移至公开意图分类数据集
- [ ] **阶段 5：评测与工程化（贯穿全程）** — 独立评测脚本、固定评测集与统一指标记录
- [ ] **阶段 6：进阶** — TRL（DPO / GRPO）与推理/训练框架源码研读

## 环境安装与运行

本项目使用 `uv` 管理 Python 版本与跨平台依赖。`pyproject.toml` 与 `uv.lock` 已通过平台标记自动适配 Windows/Linux（NVIDIA CUDA）与 macOS（Apple Silicon MPS）。

### Windows（PowerShell 7 + NVIDIA CUDA）

1. 安装 `uv`（首次执行）：
   ```powershell
   irm https://astral.sh/uv/install.ps1 | iex
   ```
2. 同步依赖并运行：
   ```powershell
   uv sync
   uv run python src/01_env_check.py
   ```

### macOS（Apple Silicon MPS）

1. 安装 `uv`（首次执行）：
   ```text
   brew install uv
   ```
2. 同步依赖并运行（`uv` 会依据 `.python-version` 自动安装隔离的 Python 3.12 及支持 MPS 的 PyTorch）：
   ```text
   uv sync
   uv run python src/01_env_check.py
   ```

## 数据与合规说明

- 本仓库仅保留代码、评测脚本及基于公开数据集的实验报告。
- 所有原始/处理后的训练数据集、私人聊天记录、环境变量密钥及模型权重文件均通过 `.gitignore` 在本地严格隔离，不上传至 GitHub。
