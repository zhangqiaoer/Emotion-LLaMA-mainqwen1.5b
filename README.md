# Emotion-LLaMA-GRPO：多模态情感理解的后训练强化学习框架

**Post-Training with GRPO for Multimodal Affective Understanding & Missing-Modality Imagination**

基于 [Emotion-LLaMA](https://github.com/ZebangCheng/Emotion-LLaMA)（NeurIPS 2024）与 MiniGPT-v2 多模态架构改造的**后训练（Post-Training）**项目：以 Qwen2.5-Instruct 为语言骨干，在 SFT 冷启动之上，用 GRPO 系列强化学习方法优化「缺失模态语义想象 + 情感推理」能力。

> 本项目聚焦 **后训练阶段**：`SFT 冷启动 → 组采样 Rollout → 规则/模型奖励 → 组内相对优势 → 策略更新 → 独立评测`，覆盖 MOSI / MOSEI / SIMS / MELD 四个情感数据集与 7 种模态缺失设定。

---

## 目录

- [核心特性](#核心特性)
- [方法总览](#方法总览)
- [奖励设计](#奖励设计)
- [模型结构](#模型结构)
- [仓库结构](#仓库结构)
- [环境安装](#环境安装)
- [数据与权重准备](#数据与权重准备)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [评测与指标](#评测与指标)
- [实验脚本索引](#实验脚本索引)
- [文档与实验记录](#文档与实验记录)
- [注意事项](#注意事项)
- [引用与致谢](#引用与致谢)

---

## 核心特性

- **完整的 GRPO 后训练链路**：组采样（K 条 rollout）→ 复合奖励 → 组内标准化优势 → Clip 比率代理目标 / KL 约束 / SFT 锚定损失。
- **一族可对比的策略优化目标**：简化版 GRPO、标准 Clip-GRPO、冻结参考模型 GRPO-Ref、自蒸馏 SDPO、基于 SPI 回归头的 TGRF-Head、三步轨迹 GRPO（Hypothesis → Reflection → Final）。
- **多模态输入直通**：不走 TRL 的纯文本 `GRPOTrainer`，而是直接复用 MiniGPT 的 `audio_feature / vision_feature / instruction / answer` 多模态样本格式，在自定义 Task 中实现 rollout 与 token 级 log-prob 计算。
- **缺失模态语义想象**：支持 7 种缺失/想象模式（文本、音频、视觉及其组合），奖励同时约束情感分数、输出格式、生成长度与缺失模态描述质量。
- **多奖励后端**：描述相似度支持中文/英文 token Jaccard 与多语言句向量（E5）余弦两种后端，可按实验切换而不影响历史复现。
- **低显存友好**：Qwen2.5-1.5B + LoRA（r=64, α=16），标准 GRPO 使用行为策略作为轻量 KL 参考；GRPO-Ref 提供独立冻结参考模型选项。
- **可审计的评测与脚本**：验证/测试指标、奖励消融、随机种子对照、生成审计与论文评测脚本均集中在 `scripts/`。

---

## 方法总览

### 1. 训练管线

```text
                    ┌──────────────────────────────────────────────┐
                    │  Stage 1: SFT 冷启动 (mosi_pretrain 等)       │
                    │  可见模态特征 + 缺失模态描述监督 + 情感回归头  │
                    └──────────────────────┬───────────────────────┘
                                           │ checkpoint_best.pth
                                           ▼
   ┌───────────────────────────────────────────────────────────────────────┐
   │  Stage 2: GRPO 后训练 (本仓库核心)                                     │
   │                                                                       │
   │  ① Rollout: 同一 prompt 采样 K 条回答 y_1..y_K ~ π_old(·|x)           │
   │  ② Reward : 情感接近度 + 格式 + 长度 + 描述相似度 (或冻结评分器效用)   │
   │  ③ Advantage: A_i = (r_i - mean(r_group)) / (std(r_group) + ε)        │
   │  ④ Update : clipped ratio surrogate + β·KL(π_new‖π_ref) + λ·L_SFT     │
   └───────────────────────────────────────────────────────────────────────┘
                                           │
                                           ▼
                    ┌──────────────────────────────────────────────┐
                    │  Stage 3: 验证/测试评测 (Corr / MAE / Acc2 / F1) │
                    └──────────────────────────────────────────────┘
```

### 2. 缺失模态设定

`missing_mode` 表示当前样本需要「想象/生成描述」的模态集合（`minigpt4/tasks/mosi_grpo.py`）：

| mode | 需要想象的模态 | 目标字段 |
| --- | --- | --- |
| 0 | 文本 + 音频 + 视觉 | `[Utterance]` `[Audio Description]` `[Visual Description]` |
| 1 | 文本 | `[Utterance]` |
| 2 | 音频 | `[Audio Description]` |
| 3 | 视觉 | `[Visual Description]` |
| 4 | 文本 + 音频 | `[Utterance]` `[Audio Description]` |
| 5 | 文本 + 视觉 | `[Utterance]` `[Visual Description]` |
| 6 | 音频 + 视觉 | `[Audio Description]` `[Visual Description]` |

### 3. 策略优化方法家族

所有任务均继承自 `MOSIGRPOTask`（`minigpt4/tasks/mosi_grpo.py`），通过 `run.task` 选择：

| Task 名 | 实现文件 | 目标函数要点 | 典型配置 |
| --- | --- | --- | --- |
| `mosi_grpo` | `mosi_grpo.py` | **简化 GRPO**：`L = mean(NLL(y) · A)`，用优势加权生成 NLL，近似奖励加权 SFT | `train_configs/qwenmosi_grpo.yaml` |
| `mosi_standard_grpo` | `mosi_standard_grpo.py` | **标准 GRPO**：Clip 比率代理目标 `min(ρA, clip(ρ)A)`，可选行为策略 KL 与 SFT 锚定 | `train_configs/qwenmosi_standard_grpo.yaml` |
| `mosi_ref_grpo` | `mosi_ref_grpo.py` | **GRPO-Ref**：额外深拷贝冻结 SFT 参考模型，`KL(π_new‖π_ref)` 正则 | `train_configs/qwenmosi_ref_grpo.yaml` |
| `mosi_sdpo` | `mosi_sdpo.py` | **SDPO**：用反馈条件化的同模型作自教师，token 级 top-k 自蒸馏 | `train_configs/qwenmosi_sdpo.yaml` |
| `mosi_tgrf_head` | `mosi_tgrf_head.py` | **TGRF-Head**：候选纯描述经冻结 SPI 回归头输出连续分数作为任务效用奖励 | `train_configs/qwenmosi_tgrf_head.yaml` |
| `trajectory_grpo` | `trajectory_grpo.py` | **轨迹 GRPO**：三步假设-反思-最终描述协议，冻结评分器 + 进度奖励，独立引擎 | `train_mosi_trajectory.py` |
| `sims_grpo` / `sims_standard_grpo` / `sims_ref_grpo` / `sims_sdpo` | `sims_*.py` | SIMS 中文场景，按字符级相似度与中文描述字段适配 | `train_configs/qwensims_*.yaml` |

SFT / 分类辅助任务：`mosi_pretrain`、`meld_pretrain`、`meld_single_sft`、`image_text_pretrain`。

### 4. 目标函数

以标准 GRPO 为例（`mosi_standard_grpo.py`）：

```text
A_i      = (r_i - mean(r_group)) / (std(r_group) + 1e-6)
ρ_i,t    = exp(log π_new(y_i,t | x, y_i,<t) - log π_old(y_i,t | x, y_i,<t))
L_policy = - Σ_t mask_t · min(ρ_i,t A_i, clip(ρ_i,t, 1-ε, 1+ε) A_i) / Σ_t mask_t
KL_k3    = exp(ref - new) - (ref - new) - 1
L_total  = L_policy + β · L_KL + λ_sft · L_SFT
```

- `π_old`：rollout 时的行为策略（`eval` 模式、无梯度）；`π_new`：当前更新策略。
- `π_ref`：标准 GRPO 默认复用 `π_old`（省显存）；`mosi_ref_grpo` 使用独立冻结 SFT 模型。
- `mask_t` 仅覆盖实际生成的回答 token，不包含 prompt、视觉/音频特征占位与 padding。

轨迹 GRPO（`trajectory_grpo.py`）在此基础上增加：

- **冷启动**：对完整轨迹目标做 teacher-forcing CE，建立格式与推理结构；
- **任务奖励**：`distance`（与 MAE 对齐）、`polarity`（Has0 Acc2 边界）、`intensity`（情感强度）三项；
- **进度奖励**：`tanh((err_{t} - err_{t+1}) / τ)`，奖励每一步推理误差的下降；
- **固定评分器**：奖励由 Actor 之外的冻结评分器/SPI 头给出，防奖励泄漏与自评偏差。

---

## 奖励设计

`mosi_grpo.py` 中的复合奖励（`_build_composite_rewards`）按开关组合：

| 奖励项 | 计算方式 | 相关配置 |
| --- | --- | --- |
| 情感奖励 | `-|pred_score - label| * reward_scale`；无法解析 `[Sentiment Score]` 记为 `-3.0` | `grpo_use_sentiment_reward`、`grpo_reward_scale` |
| 格式奖励 | 输出包含 `[Sentiment Score]` 字段则加分 | `grpo_use_format_reward`、`grpo_format_bonus` |
| 长度奖励 | 5~220 token 区间加分，过短/过长扣分 | `grpo_use_length_reward`、`grpo_length_bonus` |
| 描述相似度 | 与 GT 目标字段比较：token Jaccard，或多语言 E5 句向量余弦映射到 `[0,1]`，再乘以缩放系数 | `grpo_use_similarity_reward`、`grpo_similarity_backend`、`grpo_similarity_scale` |

TGRF-Head 关闭格式奖励，改用 SPI 回归头对候选描述打分，构造任务效用奖励；轨迹 GRPO 额外支持语义字段奖励、格式奖励、进度奖励、任务奖励及严格多字段门控（见 `train_mosi_trajectory.py --help`）。

---

## 模型结构

- **语言骨干**：Qwen2.5-Instruct（默认 1.5B，可切换 0.5B / 3B / 7B），LoRA 微调，ChatML 模板。
- **多模态适配**：音频 / 视觉特征经 `TemporalResampler` 压缩为固定数量 soft token（默认 4 个/模态），保留时序信息并支持时序片段缺失。
- **SPI-SFT 回归头**：语言模型只生成缺失模态描述，`spi_regression_head` 从描述表示回归连续情感分数（`use_spi_sft_head: true`）。
- **门控残差头**：`GatedResidualSentimentHead` 以可见模态 Direct 预测为锚点，用缺失模态想象做受控残差修正（`use_gated_sentiment_head: true`，与 SPI 头互斥）。
- **两种输出口径**：
  - 旧口径：生成文本中包含 `[Sentiment Score]: <num>`，从文本解析分数；
  - 新口径：只生成描述，由 SPI / Gated 回归头输出分数，避免标签进入生成序列。

核心实现：`minigpt4/models/minigpt_base.py`、`minigpt4/models/minigpt_v2.py`、`minigpt4/tasks/*.py`、`minigpt4/datasets/`。

---

## 仓库结构

```text
Emotion-LLaMA-mainqwen/
├── README.md                     # 本文件：GRPO 后训练项目主页
├── README_UPSTREAM.md            # 上游 Emotion-LLaMA 原始 README
├── train.py                      # 统一训练入口（已注册全部 Task / Builder）
├── train_mosi_trajectory.py      # 轨迹 GRPO 独立入口
├── train_qwen35_prompt_trial.py  # Qwen3.5-2B 描述/分类实验入口
├── train_qwen35_mosi_classification.py
├── train_meld_single.py          # MELD 单句 SFT 入口
├── train_standard_grpo.py        # 兼容旧入口：注册标准 GRPO 后调用 train.main()
├── train_ref_grpo.py / train_sdpo.py / train_sims_*.py
├── eval_emotion.py / eval_emotion_EMER.py
├── eval_qwen35_audio_control.py / eval_qwen35_description_intervention.py
├── train_configs/                # SFT / GRPO / Ref / SDPO / TGRF / SPI 配置
├── param_scale_*/                # 0.5B / 3B / 7B 参数规模实验配置与脚本
├── minigpt4/
│   ├── models/                   # MiniGPT-v2 主体、TemporalResampler、GatedResidual 等
│   ├── tasks/                    # SFT / GRPO / SDPO / TGRF / 轨迹 GRPO 任务实现
│   ├── datasets/                 # MOSI / MOSEI / SIMS / MELD 数据集与 Builder
│   ├── runners/                  # 训练循环与验证流程
│   ├── processors/               # 图像/特征预处理
│   └── common/                   # 配置、日志、优化器、注册表
├── scripts/
│   ├── launchers/                # 原根目录实验启动脚本（按数据集/模式启动）
│   ├── run_*.sh / run_*.py       # 训练、评测、消融、审计脚本
│   └── ...
├── tests/                        # 轨迹协议与奖励函数单元测试
├── docs/                         # GRPO 方法详解、实验路线、上游文档
├── description/                  # SIMS 情感描述 pilot 标注脚本
├── audio_audit/                  # 音频一致性审计脚本
├── examples/ images/             # 示例与文档图片
├── archive/                      # 历史重复启动脚本与杂项归档（非主流程）
├── requirements.txt / requirements_qwen.txt / environment_qwen.yml
└── LICENSE*.md
```

---

## 环境安装

建议使用独立的 conda 环境（项目作者环境为 `qwensth`，Python 3.10）：

```bash
conda create -n qwensth python=3.10 -y
conda activate qwensth

# PyTorch 需按 CUDA 版本自行安装，例如：
# pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements_qwen.txt
```

主要依赖：`transformers`、`peft`、`unsloth`、`accelerate`、`bitsandbytes`、`sentence-transformers`、`nltk`、`rouge-score`、`bert-score`、`scikit-learn`、`omegaconf` 等（完整列表见 `requirements_qwen.txt`）。

> 若使用 `unsloth` 加速/显存优化，请确保其与当前 CUDA、PyTorch、transformers 版本匹配；不使用 unsloth 时，任务代码会自动回退到标准 `model.train()` / `model.eval()` 路径。

---

## 数据与权重准备

1. **基座模型**：下载 Qwen2.5-Instruct 权重（默认 `Qwen2.5-1.5B-Instruct`），并修改配置中的 `model.llama_model` 路径。可参考 `download_qwen2_5_7b_instruct.py`。
2. **数据特征**：MOSI / MOSEI / SIMS / MELD 的音频、视觉特征（`.pt`）、标注文件与划分清单按各 YAML / Dataset 约定准备。
3. **SFT 检查点**：GRPO 默认从 SFT 最优权重恢复，启动脚本通过 `SFT_ROOT` 定位 `checkpoint_best.pth`。
4. **路径说明**：仓库内配置与脚本保留了作者服务器路径（`/home/zy/mywork/...`）。迁移到其他机器时，请统一替换为你的实际路径，或通过脚本环境变量（如 `PROJECT_ROOT`、`CKPT_ROOT`、`PYTHON_BIN`、`GPU_ID`、`MODE_ORDER`）覆盖。

---

## 快速开始

以下命令均在仓库根目录执行，示例使用 `GPU_ID=0`。

### 1. SFT 冷启动

```bash
python train.py --cfg-path train_configs/qwenmosi.yaml
```

### 2. 标准 GRPO 后训练

```bash
python train.py --cfg-path train_configs/qwenmosi_standard_grpo.yaml
```

> `train.py` 已导入全部 Task，可直接按配置里的 `run.task` 运行；旧的 `python train_standard_grpo.py --cfg-path ...` 入口仍然兼容。

### 3. GRPO-Ref（冻结参考模型 KL）

```bash
python train.py --cfg-path train_configs/qwenmosi_ref_grpo.yaml
```

### 4. SDPO 自蒸馏后训练

```bash
python train.py --cfg-path train_configs/qwenmosi_sdpo.yaml
```

### 5. TGRF-Head（SPI 回归头作奖励）

```bash
python train.py --cfg-path train_configs/qwenmosi_tgrf_head.yaml
```

### 6. 三步轨迹 GRPO

```bash
python train_mosi_trajectory.py \
  --cfg-path train_configs/qwenmosi_spi_temporal_mean_formal.yaml \
  --stage1-checkpoint /path/to/stage1/checkpoint_best.pth \
  --output-dir /path/to/output \
  --mode 3 --route trajectory
```

完整参数见 `python train_mosi_trajectory.py --help`（组大小、策略轮数、奖励权重、冷启动轮数、格式/语义/进度权重等）。

### 7. 按缺失模式批量启动

```bash
GPU_ID=0 MODE_ORDER="2 3 6" bash scripts/launchers/run_mosi_standard_grpo_modes.sh
GPU_ID=0 MODE_ORDER="0"     bash scripts/launchers/run_mosi_grpo_modes.sh
```

更多脚本见 [实验脚本索引](#实验脚本索引)。

---

## 配置说明

GRPO 相关配置位于 `run` 段（`train_configs/qwenmosi_*.yaml`）：

| 配置键 | 默认值 | 说明 |
| --- | --- | --- |
| `grpo_num_generations` | `4` | 每个样本的组采样条数 K |
| `grpo_max_new_tokens` | `128~256` | rollout 最大生成长度 |
| `grpo_temperature` / `grpo_top_p` | `0.7~0.9` / `0.9~0.95` | 采样温度与 nucleus |
| `grpo_reward_scale` | `1.0` | 情感奖励缩放 |
| `grpo_format_bonus` | `0.1` | 格式奖励 |
| `grpo_length_bonus` | `0.02` | 长度奖励 |
| `grpo_similarity_scale` | `0.2` | 描述相似度奖励缩放 |
| `grpo_similarity_backend` | `token_jaccard` | `token_jaccard` 或 `sentence_cosine` |
| `grpo_sentence_embedding_model` | `multilingual-e5-base` | E5 句向量模型路径 |
| `grpo_clip_eps` | `0.2` | Clip 比率范围（Standard / Ref） |
| `grpo_beta` | `0.0~0.02` | KL 正则系数 |
| `grpo_sft_coef` | `0.05~0.1` | SFT 锚定损失系数 |
| `sdpo_top_k` / `sdpo_distill_coef` | `64` / `1.0` | SDPO top-k 蒸馏 |
| `sdpo_reward_weighting` | `true` | SDPO 奖励加权 |
| `grpo_use_sentiment_reward` / `grpo_use_format_reward` / `grpo_use_length_reward` / `grpo_use_similarity_reward` | `true` | 奖励项开关 |

模型与训练通用键：`model.llama_model`、`model.lora_r`、`model.lora_alpha`、`model.use_spi_sft_head`、`model.use_temporal_resampler`、`run.init_lr`、`run.max_epoch`、`run.iters_per_epoch`、`run.seed`、`run.output_dir`、`run.monitor`（默认 `agg_metrics`，即验证集 Pearson Corr，越大越好）。

---

## 评测与指标

- MOSI / MOSEI 回归指标：`MAE`、`Corr`、`Has0_Acc2`、`Has0_F1`、`Non0_Acc2`、`Non0_F1`；`agg_metrics` 作为早停与最优权重监控指标。
- 生成质量指标：BLEU、ROUGE-L、BERTScore（`MOSIPretrainTask.compute_*`）。
- 分类任务（MELD 单句）：Accuracy、F1、Recall。
- 常用评测入口：
  - `eval_emotion.py`、`eval_emotion_EMER.py`
  - `scripts/run_paper_test_eval.sh`、`scripts/run_paper_secondary_test_eval.sh`
  - `scripts/audit_test_predictions.py`、`scripts/extract_best_epoch_results.py`、`scripts/slice_best_epoch_cases.py`
  - `eval_qwen35_audio_control.py`、`eval_qwen35_description_intervention.py`（Qwen3.5-2B 音频/描述干预对照）

---

## 实验脚本索引

| 类别 | 位置 |
| --- | --- |
| GRPO / Ref / SDPO / TGRF 按模式启动 | `scripts/launchers/` |
| 标准 GRPO 对齐对照、奖励消融、无 SFT 锚定、情感单任务 | `scripts/run_mosi_standard_grpo_matched_modes.sh`、`scripts/run_mosi_reward_ablation_*.sh`、`scripts/run_mosi_no_sft_anchor_modes.sh`、`scripts/run_mosi_sentiment_only_modes.sh` |
| 描述质量与相似度实验 | `scripts/run_mosi_sentence_similarity_modes.sh`、`scripts/eval_mosi_description_quality.py` |
| SPI / TGRF / 门控残差与部分缺失 | `scripts/run_mosi_spi_*.sh`、`scripts/run_mosi_tgrf_head_modes.sh`、`scripts/run_mosi_partial_vision50_pipeline.sh` |
| 轨迹 GRPO | `scripts/run_mosi_trajectory_grpo.sh`、`train_mosi_trajectory.py` |
| 奖励来源 / 采样温度 / 多随机种子分析 | `scripts/analyze_*.py`、`scripts/launch_*.sh` |
| 音频审计与数据检查 | `audio_audit/`、`scripts/run_mosi_opensmile_audio_audit.sh` |
| 参数规模实验（0.5B/3B/7B） | `param_scale_mosi_sft/`、`param_scale_mosi_grpo/`、`param_scale_mosei_sft/`、`param_scale_sims_sft/` |
| 历史重复脚本与杂项 | `archive/`（不参与主流程） |

---

## 文档与实验记录

- `docs/GRPO.md`：GRPO 后训练方法详解、公式、奖励与配置手册。
- `docs/实验路线/`：SPI-TGRF V1 冻结、Direct vs SPI 误差分析、Gated Residual 三阶段实验记录。
- `docs/MELD单句第一阶段说明.md`：MELD 单句 SPI-SFT 说明。
- `README_UPSTREAM.md`：上游 Emotion-LLaMA 原始 README（数据、安装、原论文实验）。
- `docs/` 其余目录为上游 Emotion-LLaMA 文档站内容。

---

## 注意事项

- **路径强绑定**：配置和脚本中大量使用 `/home/zy/mywork/...` 绝对路径，复现前请先全局替换为你的数据/权重/输出路径。
- **显存**：`mosi_standard_grpo` 默认 `batch_size=1`、`grpo_num_generations=4`；GRPO-Ref 会额外保存一份冻结模型副本，显存紧张时请降低 K、生成长度或改用 `mosi_standard_grpo` 的行为策略 KL。
- **复现隔离**：新增任务均以独立 Task 文件实现，未修改历史 `mosi_grpo` / `mosi_pretrain` 的默认行为；轨迹 GRPO 不注册到旧 Runner，需通过独立入口运行。
- **数据泄漏防护**：SPI / Gated 路线要求答案中不包含真实 `[Sentiment Score]`，由回归头输出分数；验证/测试时使用模型自己生成的描述，不使用 teacher-forcing 的 GT 描述计算论文指标。
- **随机性**：入口在建模后会再次恢复 `run.seed`，避免 Qwen/Unsloth 加载 LoRA 时覆盖随机状态；验证默认贪心解码，可用 `val_do_sample` 等开关调整。
- **安全**：请勿在脚本或 README 中提交 API Key；`description/` 下已脱敏。

---

## 引用与致谢

本项目建立在以下工作之上，请同时引用：

```bibtex
@inproceedings{cheng2024emotionllama,
  title     = {Emotion-LLaMA: Multimodal Emotion Recognition and Reasoning with Instruction Tuning},
  author    = {Cheng, Zebang and Jiang, Zhiwei and Peng, Bo and others},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2024}
}
```

- Emotion-LLaMA: <https://github.com/ZebangCheng/Emotion-LLaMA>
- MiniGPT-4 / MiniGPT-v2: <https://github.com/Vision-CAIR/MiniGPT-4>
- 上游许可证与条款见 `LICENSE*.md`。
