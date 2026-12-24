---
layout: default
title: Emotion-RL
nav_order: 1
description: "Emotion-RL: 多模态后训练与高效推理研究框架"
permalink: /
---

# Emotion-RL

## 多模态情感理解的后训练强化学习框架

**Multimodal Post-Training & Efficient Inference**

Emotion-RL 以 GRPO 为核心，组织多模态数据适配、模型对齐、奖励反馈、策略优化与独立评测，形成可扩展的后训练研究框架。

[查看代码仓库](https://github.com/zhangqiaoer/Emotion-LLaMA-mainqwen1.5b)

## 框架层次

- **数据与模型**：文本、音频、视觉特征，Qwen 与参数高效适配。
- **后训练与奖励**：SFT 冷启动、组采样、任务及语义反馈、GRPO 系列策略优化。
- **实验与评测**：任务配置、对照实验、结果分析与生成审计。
- **高效生成扩展（规划）**：扩散生成后端、稀疏注意力、动态缓存与 GPU 算子。

## AIHT2027 · 2.1 方向

[官方课题](https://modelscope.cn/active/AIHT2027)聚焦 **SGLang-Diffusion × DiffSynth 稀疏注意力与动态缓存／蒸馏协同加速**。Emotion-RL 将其作为系统层扩展方向，关注 CUDA/Triton、缓存叠加与质量约束下的端到端加速评测。

**当前实现以多模态情感后训练为主；上述扩散后端、稀疏算子与缓存集成尚未实现，也不等同于完成赛题验收。**

## 文档入口

- [后训练方法说明]({% link GRPO.md %})：内部实现与复现参考。
- [项目 README](https://github.com/zhangqiaoer/Emotion-LLaMA-mainqwen1.5b/blob/HEAD/README.md)：框架定位、能力状态与运行入口。

## 来源与兼容

项目基于 Emotion-LLaMA 与 MiniGPT-4 / MiniGPT-v2 代码基础开展研究。历史文档中的上游数据、论文成绩与 Demo 仅作为来源参考，不代表 Emotion-RL 自身成果；相关页面仍可能保留上游名称。

为兼容既有训练配置，保留 `minigpt4` 包名、任务标识与当前仓库地址。上游版权、引用和许可证保持不变。
