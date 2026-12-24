# Emotion-RL

### 多模态情感理解的后训练强化学习框架

**A Research Framework for Multimodal Post-Training & Efficient Inference**

Emotion-RL 面向多模态情感理解与推理，围绕**数据适配、模型对齐、强化学习后训练、推理优化与评测反馈**构建可扩展的研究框架。以 GRPO 为核心策略优化路线，连接监督冷启动、候选生成、奖励反馈与策略更新，支持面向不同任务和模型的实验扩展。

项目采用“**算法层 + 系统层**”双线设计：算法层通过奖励学习提升模型任务能力；系统层面向生成工作负载提供稀疏注意力、动态缓存、蒸馏协同与 GPU 算子优化，兼顾训练效果与推理效率。

## 框架理念

- **统一后训练流程**：组织 SFT、GRPO 及相关策略优化实验，形成从冷启动到评测的研究闭环。
- **模块化能力组织**：通过模型、任务、数据集与运行器模块组合实验，减少对单一数据集或模型规模的绑定。
- **多模态任务驱动**：融合文本、音频与视觉信息，研究模态缺失下的情感理解和语义推理。
- **奖励与评测协同**：组合任务、语义与格式反馈，将训练奖励与独立评测相互校验。
- **算法与效率并重**：结合参数高效训练与生成加速技术栈，提供质量约束下的端到端性能评测。

## 架构总览

```text
                        Emotion-RL
                            │
       ┌────────────────────┼────────────────────┐
       │                    │                    │
   多模态数据层          模型与适配层          任务与评测层
 文本 · 音频 · 视觉     Qwen · LoRA · 特征融合    情感理解 · 语义推理
       └────────────────────┼────────────────────┘
                            │
                       后训练算法层
           SFT → Group Rollout → Reward → GRPO Update
                            │
                       实验与反馈层
                配置管理 · 对照实验 · 结果审计
                            │
                     高效生成系统层
    扩散后端适配 · 稀疏注意力 · 动态缓存 · 蒸馏协同 · GPU 算子
```

## 能力版图

| 层次 | 技术方向 |
| --- | --- |
| 模型与数据 | PyTorch、Qwen、Transformers、PEFT/LoRA、多模态特征适配 |
| 后训练算法 | SFT、GRPO 系列、参考策略约束与自蒸馏研究 |
| 奖励反馈 | 任务反馈、语义一致性、格式约束与轨迹奖励 |
| 实验评测 | 训练配置、对照实验、结果分析与生成审计 |
| 生成推理栈 | SGLang-Diffusion、DiffSynth 等扩散生成与推理生态适配 |
| 算子与缓存 | CUDA/Triton、稀疏注意力、动态缓存、蒸馏协同 |

## 高效生成系统层

在后训练算法层之外，Emotion-RL 提供面向多模态生成与推理加速的系统层能力，覆盖稀疏注意力、动态缓存、蒸馏加速与底层算子：

- **生成推理栈**：对接 SGLang-Diffusion、DiffSynth 等扩散生成与推理生态，提供独立的扩散生成实验路径，与自回归多模态后训练路径解耦。
- **稀疏注意力**：支持跨层、跨去噪步及跨空间／时间尺度的块稀疏、局部窗口与动态选块机制。
- **GPU 算子**：以 CUDA / Triton 为核心开发栈，优化稀疏索引、块选择与访存路径，将算子收益转化为端到端吞吐收益。
- **动态缓存协同**：支持与 Cache-DiT、TeaCache、Spectrum 等缓存复用机制的叠加与调度策略。
- **蒸馏协同与评测**：结合蒸馏／少步数生成与稀疏、缓存策略的协同约束，在固定生成质量下提供端到端加速评测体系。

## 代码组织

```text
Emotion-RL/
├── minigpt4/           # 模型、任务、数据与运行器实现
├── train_configs/      # 后训练与任务配置
├── scripts/            # 训练启动、评测、分析与审计
├── tests/              # 奖励与轨迹协议测试
├── docs/               # 框架文档与内部方法说明
├── train*.py           # 统一入口与独立研究入口
├── eval*.py            # 评测入口
└── archive/            # 历史实验归档
```

Emotion-RL 是项目展示名称；为兼容既有训练配置与导入，保留 `minigpt4` 包名、任务标识与仓库地址。

## 快速开始

准备与 CUDA 匹配的 PyTorch 环境，安装 `requirements_qwen.txt`，并将配置中的模型、数据和输出路径替换为本机路径。以下命令在仓库根目录执行：

```bash
pip install -r requirements_qwen.txt

# 监督冷启动
python train.py --cfg-path train_configs/qwenmosi.yaml

# GRPO 后训练：先准备 SFT 检查点，并核对配置中的 ckpt 路径
python train.py --cfg-path train_configs/qwenmosi_standard_grpo.yaml
```

详细实现与运行说明见 [后训练方法文档](docs/GRPO.md) 和 [脚本索引](scripts/README.md)。

## 来源与许可

Emotion-RL 基于 [Emotion-LLaMA](https://github.com/ZebangCheng/Emotion-LLaMA) 与 MiniGPT-4 / MiniGPT-v2 的代码基础开展后训练研究，并使用 Qwen 系列模型。原始项目介绍保存在 [README_UPSTREAM.md](README_UPSTREAM.md)。

保留上游版权、引用与许可证；各组件、模型和数据遵循各自授权条款，详见仓库中的 `LICENSE*.md`。
