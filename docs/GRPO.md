---
layout: default
title: 后训练方法
nav_order: 2
---

# Emotion-RL · 后训练方法参考

本文档是 Emotion-RL 算法层的内部实现参考，保留具体研究细节；框架定位与技术路线见根目录 README。内容不代表扩散生成加速模块已实现。

本文档说明本仓库中 GRPO（Group Relative Policy Optimization）系列后训练的实现细节、奖励设计、配置项与复现方式。所有结论均对应仓库代码，便于二次开发与论文写作。

---

## 1. 问题设定

### 1.1 任务

多模态情感理解：给定话语文本与可见模态特征（音频、视觉），模型需要：

1. 生成缺失模态的语义描述（missing-modality imagination）；
2. 输出连续情感分数 `sentiment ∈ [-3, 3]`（MOSI/MOSEI）或情感类别（MELD）；
3. 在 SIMS 中文数据集上生成中文情感描述与分数。

### 1.2 缺失模态模式

`missing_mode` 决定需要生成的字段（`MOSIGRPOTask._missing_mode_to_target_keys`）：

| mode | 目标字段 | 含义 |
| --- | --- | --- |
| 0 | text, audio, visual | 三模态均需想象 |
| 1 | text | 仅文本缺失 |
| 2 | audio | 仅音频缺失 |
| 3 | visual | 仅视觉缺失 |
| 4 | text, audio | 文本 + 音频缺失 |
| 5 | text, visual | 文本 + 视觉缺失 |
| 6 | audio, visual | 音频 + 视觉缺失（最常用） |

### 1.3 为什么需要后训练

SFT 只能模仿单一参考描述，存在 exposure bias 与「描述—分数」不一致。GRPO 后训练通过组内相对比较直接优化任务奖励，让模型在多个候选描述中学会选择更贴近情感标签与参考语义的输出。

---

## 2. 训练管线

```text
Stage 1  SFT 冷启动
   ├─ 数据：可见模态特征 + 缺失模态描述监督（SPI-SFT 或旧文本分数格式）
   ├─ 损失：L_desc (CE) + λ_reg · L_sent (MSE / SmoothL1) [+ gated 路线]
   └─ 产出：checkpoint_best.pth（按验证集 agg_metrics 选择）

Stage 2  GRPO 后训练
   ├─ 对每个 batch 重复采样 K 条回答 y_1..y_K ~ π_old(·|x)
   ├─ 计算复合奖励 r_i（或冻结评分器效用）
   ├─ 组内标准化 A_i = (r_i - μ_group) / (σ_group + ε)
   ├─ 计算 old / new（可选 ref）token log-prob
   ├─ 优化 clipped ratio objective + KL + SFT anchor
   └─ 验证集按 Corr 早停与选模

Stage 3  评测
   └─ 验证/测试集生成、解析、指标汇总与审计
```

---

## 3. 策略优化任务家族

所有 GRPO 任务位于 `minigpt4/tasks/`，均复用 `MOSIPretrainTask` 的数据加载、验证与指标代码，仅替换 `train_step`。

### 3.1 `mosi_grpo`：简化 GRPO（奖励加权 SFT）

文件：`minigpt4/tasks/mosi_grpo.py`

```text
L_rl   = mean( NLL(y_i) · A_i )
L_total = L_rl + λ_sft · L_SFT(GT)
```

- 对每条采样回答计算 token 平均 NLL，乘以组内标准化优势；
- 优势为正的样本降低 NLL（提高似然），优势为负的样本提高 NLL（降低似然）；
- 不做重要性比率与 clip，实现简单、稳定，适合作为 GRPO 基线；
- 配置：`train_configs/qwenmosi_grpo.yaml`（`grpo_num_generations=4`，`max_new_tokens=256`，`lr=5e-6`，`sft_coef=0.05`）。

### 3.2 `mosi_standard_grpo`：标准 Clip-GRPO

文件：`minigpt4/tasks/mosi_standard_grpo.py`

```text
ρ_t      = exp(log π_new(y_t) - log π_old(y_t))
L_policy = -Σ_t mask_t · min(ρ_t A, clip(ρ_t, 1-ε, 1+ε) A) / Σ_t mask_t
KL_k3    = exp(old - new) - (old - new) - 1        # 以行为策略为参考
L_total  = L_policy + β · L_KL + λ_sft · L_SFT
```

实现要点：

- `_response_token_logprobs` 复用 `model.preparing_embedding` 与 `concat_emb_input_output`，把音频/视觉特征嵌入与回答 token 拼接后计算严格 causal-shift 的逐 token log-prob；
- `mask_t` 只覆盖回答 token（不含 prompt、特征占位、padding）；
- 默认 `β=0`，仅用行为策略作轻量 KL 参考，显存开销小；
- 非有限 loss 时返回零梯度，避免污染 LoRA 权重；
- 配置：`train_configs/qwenmosi_standard_grpo.yaml`（`batch_size=1`，`K=4`，`clip_eps=0.2`，`lr=1e-6`，`sft_coef=0.1`）。

### 3.3 `mosi_ref_grpo`：冻结参考模型 GRPO

文件：`minigpt4/tasks/mosi_ref_grpo.py`

在 `mosi_standard_grpo` 基础上：

- 训练开始时对 SFT 初始化模型做 `deepcopy`，冻结全部参数作为 `π_ref`；
- 用 `π_ref` 计算 `ref_token_logps`，KL 项为 `KL(π_new ‖ π_ref)`；
- 更接近官方 GRPO/PPO 实践，但需要额外一份模型显存（2080Ti 级别需注意）；
- 配置：`train_configs/qwenmosi_ref_grpo.yaml`（`K=3`，`beta=0.02`）。

### 3.4 `mosi_sdpo`：自蒸馏策略优化（SDPO）

文件：`minigpt4/tasks/mosi_sdpo.py`

流程：

1. 正常 prompt 下采样 K 条回答；
2. 根据 GT 情感分数、预测分数与格式检查构造文本反馈（不引入外部教师模型）；
3. 把同一回答连同反馈拼入 prompt，让**同一模型**作为反馈条件化自教师，得到 teacher 分布；
4. 学生分布（无反馈）对教师分布做 token 级 top-k 蒸馏（`sdpo_top_k=64`）；
5. 可选奖励加权：把复合奖励归一化并裁剪到 `[0.25, 2.0]`，作为蒸馏损失的样本权重；
6. 加 SFT 锚定损失。

配置：`train_configs/qwenmosi_sdpo.yaml`。

### 3.5 `mosi_tgrf_head`：SPI 回归头作任务效用奖励（TGRF）

文件：`minigpt4/tasks/mosi_tgrf_head.py`

- 关闭格式奖励与文本分数解析，模型只生成纯描述；
- 每条候选描述送入冻结的 SPI 回归头 `model.predict_spi_sentiment`，得到连续情感预测；
- 以「候选描述经回归头得到的分数与真实标签的接近程度」构造任务效用奖励；
- 策略项只对描述 token 的 NLL 做优势加权（不使用含 MSE 的总 loss）；
- 奖励计算全程 `no_grad`，策略只通过后续优势加权 NLL 更新；
- 配置：`train_configs/qwenmosi_tgrf_head.yaml`（依赖 `use_spi_sft_head: true` 与 TemporalResampler 的第一阶段检查点）。

### 3.6 轨迹 GRPO（三步假设-反思协议）

文件：`minigpt4/tasks/trajectory_grpo.py`、`trajectory_protocol.py`；入口：`train_mosi_trajectory.py`

协议输出结构（`build_actor_prompt`）：

```text
<step1> 仅基于可见模态总结情感证据 </step1>
<step2> 推断缺失模态，写入 <hypothesis_description>...</hypothesis_description> </step2>
<step3> 用可见证据检验假设，去伪存真，写入 <final_description>...</final_description> </step3>
```

- **冷启动**：`cold_start_loss` 用完整轨迹目标做 teacher-forcing CE；
- **奖励**：
  - 任务奖励 `sentiment_task_rewards`：`distance = 1 - |pred-label|/6`、`polarity = (sign一致)`、`intensity = 1 - ||pred|-|label||/3`；
  - 进度奖励 `progress_rewards`：`tanh((err_{t} - err_{t+1}) / τ)`，比较 observed-only 分数、假设分数、最终分数三阶段误差；
  - 格式奖励 `trajectory_format_score`、语义奖励（E5 句向量，可选分字段）、反射质量（`reflection_weight`）；
- **优化**：`clipped_objective` 使用真实采样 token（含 EOS、不含 padding）的 new/old/ref log-prob，k3 非负 KL 估计；
- **隔离**：模块不注册到旧 Runner，不改动历史训练/选模行为；
- 入口参数示例见 `python train_mosi_trajectory.py --help`。

### 3.7 SIMS 变体

`sims_grpo.py`、`sims_standard_grpo.py`、`sims_ref_grpo.py`、`sims_sdpo.py` 通过多重继承把中文场景适配到 MOSI 任务：

- 相似度按字符级切分（去除中文标点）；
- 情感分数解析与中文描述字段；
- BLEU / ROUGE-L / BERTScore 中文评测。

配置：`train_configs/qwensims_*.yaml`。

---

## 4. 奖励函数细节

### 4.1 复合奖励（MOSI / MOSEI）

`MOSIGRPOTask._build_composite_rewards` 返回形状 `[batch_size, K]` 的奖励矩阵：

```text
r = 1_sent · ( -|pred - label| · s_sent )        # 无法解析 pred 时取 -3.0
  + 1_fmt  · b_format                             # 含 [Sentiment Score]
  + 1_len  · (± b_length)                         # 5 <= token_count <= 220
  + 1_sim  · s_sim · sim(gen_fields, gt_fields)   # 仅缺失模态目标字段
```

- 描述相似度 `sim`：
  - `token_jaccard`：目标字段 token 集合的 Jaccard；
  - `sentence_cosine`：多语言 E5 句向量余弦，线性映射到 `[0, 1]`，对多字段取均值（避免双缺失字段数更多而获得更大奖励）。
- 组内标准化：

```text
A_i = (r_i - mean(r)) / (std(r, unbiased=False) + 1e-6)
```

### 4.2 轨迹 GRPO 奖励

由 `TrajectoryEngine.update` 组合：

- 任务奖励（distance / polarity / intensity，权重 `task_weight`、`polarity_weight`、`intensity_weight`）；
- 进度奖励（`progress_weight`，需提供 observed-only 冻结分数文件）；
- 格式奖励（`format_weight`，非法格式额外惩罚 `invalid_format_penalty`）；
- 语义奖励（`semantic_weight`，可选 `--fieldwise-semantic-reward` 分字段等权）；
- 反射质量（`reflection_weight`，由冻结评分器判断假设与证据一致性）。

---

## 5. 模型结构要点

### 5.1 TemporalResampler

把变长音频/视觉序列（`[B, T, 1024]`）经 MLP 映射后用可学习 query token 做 cross-attention，压缩为固定 `num_tokens`（默认 4）个 soft token；支持 attention mask 与时间片段缺失掩码（`apply_temporal_span_mask`）。

### 5.2 SPI-SFT 回归头

- 配置：`use_spi_sft_head: true`，`spi_head_hidden_dim: 256`，`spi_lambda_reg: 1.0`，`spi_score_bound: 3.0`；
- 语言模型只生成描述 token；从描述末端 `<|im_end|>` 表示（或描述 token masked mean）回归连续分数；
- 训练损失：`L = L_desc + λ_reg · MSE(pred, label)`；
- 推理：`model.predict_spi_sentiment(samples, generated_descriptions)` 返回 `final_pred` 等。

### 5.3 GatedResidualSentimentHead

- 与 SPI 头互斥（`use_gated_sentiment_head`）；
- Direct 分支只读可见条件表示；想象分支只读缺失模态描述表示；
- 最终预测：`ŷ = ŷ_direct + g · Δy`，`g = sigmoid(gate)`，residual 与 gate 末层零初始化 / 偏置 -2，保证从 Direct 稳定起步；
- 支持 `concat` 与 `relational` 融合、差分残差（`difference`）、多阶段训练（`imagination_probe`、`score_bottleneck`、`residual_only` 等）与反事实约束；
- 详见 `docs/实验路线/阶段三*.md`。

---

## 6. 配置速查

以 `train_configs/qwenmosi_standard_grpo.yaml` 为例：

```yaml
model:
  arch: minigpt_v2
  llama_model: /path/to/Qwen2.5-1.5B-Instruct
  prompt_template: "<|im_start|>system\nYou are an emotional reasoning assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
  lora_r: 64
  lora_alpha: 16

datasets:
  mosi_imagination:
    batch_size: 1

run:
  task: mosi_standard_grpo
  init_lr: 1e-6
  max_epoch: 5
  iters_per_epoch: 300
  grpo_num_generations: 4
  grpo_max_new_tokens: 128
  grpo_temperature: 0.7
  grpo_top_p: 0.9
  grpo_clip_eps: 0.2
  grpo_beta: 0.0
  grpo_sft_coef: 0.1
  grpo_reward_scale: 1.0
  grpo_format_bonus: 0.1
  grpo_length_bonus: 0.02
  grpo_similarity_scale: 0.2
  grpo_similarity_backend: token_jaccard
  monitor: agg_metrics
  monitor_mode: max
```

命令行覆盖单个字段：

```bash
python train.py --cfg-path train_configs/qwenmosi_standard_grpo.yaml \
  --options run.grpo_num_generations=4 run.grpo_beta=0.01 run.seed=43
```

---

## 7. 复现实验建议

1. **先跑 SFT**：确认验证集 Corr 正常、生成格式合法，再以其 `checkpoint_best.pth` 作为 GRPO 起点。
2. **小规模冒烟**：把 `run.max_epoch=1`、`run.iters_per_epoch=5`、`run.grpo_num_generations=2`，确认显存、生成与奖励日志正常。
3. **控制变量**：对比不同 GRPO 变体时固定 SFT 起点、数据顺序（`run.seed`）、K、最大生成长度与奖励配置；脚本 `scripts/run_mosi_standard_grpo_matched_modes.sh` 提供了 matched 对照范式。
4. **监控指标**：`agg_metrics`（验证 Corr）、奖励均值/方差、clip fraction、KL、有效输出率、各奖励分量。
5. **测试集纪律**：测试集只用于最终评测，不参与选模或调参；详见 `docs/实验路线/`。

---

## 8. 常见问题

- **显存不足**：降低 `batch_size`、`grpo_num_generations`、`grpo_max_new_tokens`；优先使用 `mosi_standard_grpo`（行为策略 KL）而非 `mosi_ref_grpo`。
- **奖励不升/输出格式崩坏**：检查 `grpo_format_bonus`、`grpo_sft_coef`，确认 SFT 起点生成格式正确；必要时增大 `grpo_length_bonus` 或限制最大长度。
- **相似度奖励加载慢**：`sentence_cosine` 后端首次会加载 E5 模型，建议放 CPU 并设置 `local_files_only=True`（代码默认）。
- **非有限 loss**：实现已对 NaN/Inf 做零梯度保护；若频繁出现，降低学习率或检查奖励是否包含极端值。
- **路径报错**：仓库保留作者服务器路径，请全局替换为本地路径后再运行。
