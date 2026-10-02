import json
import logging
import random

import torch
from torch.cuda.amp import autocast as autocast
import torch.nn as nn
import torch.nn.functional as F

from minigpt4.common.registry import registry
from minigpt4.models.base_model import BaseModel
from transformers import StoppingCriteria, StoppingCriteriaList

from minigpt4.conversation.conversation import StoppingCriteriaSub


def build_suffix_supervision_weights(target_ids, marker_ids, suffix_weight):
    """为结构化答案的末尾任务字段构造 token 权重。

    MELD 的描述通常远长于情绪标签；若所有 token 等权，生成损失
    会主要优化描述。这里从唯一的 [Emotion]: 开始加权，不改变
    “先生成描述、后生成情绪”的自回归接口。
    """
    if suffix_weight < 1.0:
        raise ValueError("suffix_weight must be >= 1")
    marker = [int(value) for value in marker_ids]
    if not marker:
        raise ValueError("empty supervision marker")
    weights = (target_ids != -100).to(dtype=torch.float32)
    for row_index, row in enumerate(target_ids):
        values = row.tolist()
        starts = [
            start
            for start in range(0, len(values) - len(marker) + 1)
            if values[start : start + len(marker)] == marker
        ]
        if len(starts) != 1:
            raise ValueError(
                "expected exactly one [Emotion] marker in target, "
                f"got {len(starts)} at batch row {row_index}"
            )
        start = starts[0]
        valid_end = int((row != -100).sum().item())
        weights[row_index, start:valid_end] = float(suffix_weight)
    return weights


class Attention(nn.Module):
    def __init__(self, output_dim, layers='256,128', dropout=0.3):
        super(Attention, self).__init__()

        dims = [1024, 1024, 1024, 4096, 4096, 4096, 4096]
        self.features_count = 7

        self.feats_prep = nn.ModuleList()
        for i in range(len(dims)):
            self.feats_prep.append(self.MLP(dims[i], layers, dropout))

        layers_list = list(map(lambda x: int(x), layers.split(',')))
        hiddendim = layers_list[-1] * self.features_count
        self.attention_mlp = self.MLP(hiddendim, layers, dropout)

        self.fc_att = nn.Linear(layers_list[-1], self.features_count)
        self.fc_out = nn.Linear(layers_list[-1], output_dim)
        self.softmax = nn.Softmax(dim=1)

    def MLP(self, input_dim, layers, dropout):
        all_layers = []
        layers = list(map(lambda x: int(x), layers.split(',')))
        for i in range(0, len(layers)):
            all_layers.append(nn.Linear(input_dim, layers[i]))
            all_layers.append(nn.ReLU())
            all_layers.append(nn.Dropout(dropout))
            input_dim = layers[i]
        module = nn.Sequential(*all_layers)
        return module

    def forward(self, feats):   # [1, 4, 4096]

        feats_hidden = []
        for i in range(self.features_count):
            feats_hidden.append(self.feats_prep[i](feats[i]))  # [batch_size, 128]

        # import pdb
        # pdb.set_trace()

        multi_hidden1 = torch.cat(feats_hidden, dim=1)  # [batch_size, 128*features_count]
        multi_hidden2 = torch.stack(feats_hidden, dim=2)  # [batch_size, 128, features_count]

        # multi_hidden1 = torch.reshape(x, (x.size(0), -1))  # [batch_size, 128*features_count] [1, 512]
        # multi_hidden2 = torch.transpose(x, 1, 2)  # [batch_size, 128, features_count] [1, 128, 4]


        attention = self.attention_mlp(multi_hidden1)
        attention = self.fc_att(attention)
        attention = torch.unsqueeze(attention, 2)  # [batch_size, features_count, 1]

        fused_feat = torch.matmul(multi_hidden2, attention)
        fused_feat = fused_feat.squeeze(dim=2)  # [batch_size, 128]
        # fused_feat = fused_feat.squeeze()  # [batch_size, 128]
        emos_out = self.fc_out(fused_feat)
        emos_pred = self.softmax(emos_out)
        return emos_pred


class GatedResidualSentimentHead(nn.Module):
    """用缺失模态想象对 Direct 情感预测做受控残差修正。"""

    def __init__(
        self,
        hidden_size,
        fusion_dim=256,
        dropout=0.1,
        relation_residual_form="absolute",
    ):
        super().__init__()
        if relation_residual_form not in {"absolute", "difference"}:
            raise ValueError(
                "relation_residual_form must be 'absolute' or 'difference', "
                f"got {relation_residual_form!r}"
            )
        self.relation_residual_form = relation_residual_form
        self.visible_norm = nn.LayerNorm(hidden_size)
        self.imagination_norm = nn.LayerNorm(hidden_size)

        # Direct 分支只读取可见模态条件表示，是最终预测的稳定锚点。
        self.direct_head = nn.Sequential(
            nn.Linear(hidden_size, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
        )
        # 描述情感可用性探针只读取独立编码的想象描述；它不参与旧方法，
        # 用于先判断描述本身是否包含可回归的逐样本情感信号。
        self.imagination_head = nn.Sequential(
            nn.Linear(hidden_size, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
        )
        # 分数瓶颈只接收 Direct 与想象探针的标量输出，避免再次从高维描述
        # 表示中学习全局偏置。小型修正头以零输出初始化，训练从 Direct 开始。
        self.score_bottleneck_head = nn.Sequential(
            nn.Linear(5, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.score_bottleneck_head[-1].weight)
        nn.init.zeros_(self.score_bottleneck_head[-1].bias)

        fused_dim = hidden_size * 2
        # residual 表示缺失模态想象对 Direct 结果提出的修正量。
        self.residual_head = nn.Sequential(
            nn.Linear(fused_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
        )
        # gate 根据可见信息和想象信息共同判断修正量是否可信。
        self.gate_head = nn.Sequential(
            nn.Linear(fused_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
        )

        # 关系融合显式比较可见表示与想象表示，避免简单拼接只学习描述分布偏置。
        self.relation_visible_proj = nn.Sequential(
            nn.Linear(hidden_size, fusion_dim),
            nn.GELU(),
        )
        self.relation_imagination_proj = nn.Sequential(
            nn.Linear(hidden_size, fusion_dim),
            nn.GELU(),
        )
        relation_feature_dim = fusion_dim * 4
        self.relation_residual_head = nn.Sequential(
            nn.Linear(relation_feature_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
        )
        self.relation_gate_head = nn.Sequential(
            nn.Linear(relation_feature_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 1),
        )

        # 初始时 residual 为 0、gate 偏保守，避免随机想象破坏 Direct 预测。
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, -2.0)
        nn.init.zeros_(self.relation_residual_head[-1].weight)
        nn.init.zeros_(self.relation_residual_head[-1].bias)
        nn.init.zeros_(self.relation_gate_head[-1].weight)
        nn.init.constant_(self.relation_gate_head[-1].bias, -2.0)

    def forward(
        self,
        visible_repr,
        imagination_repr,
        fusion_type="concat",
        deterministic_direct=False,
    ):
        raw_imagination_repr = imagination_repr
        visible_repr = self.visible_norm(visible_repr)
        imagination_repr = self.imagination_norm(imagination_repr)
        # residual 阶段的 Direct 是冻结锚点，必须禁用其 Dropout，确保两次
        # 反事实前向共享同一个确定性基线。
        restore_direct_training = deterministic_direct and self.direct_head.training
        if restore_direct_training:
            self.direct_head.eval()
        direct_pred = self.direct_head(visible_repr).squeeze(-1)
        imagination_pred = self.imagination_head(imagination_repr).squeeze(-1)
        if restore_direct_training:
            self.direct_head.train()

        if fusion_type == "concat":
            fused_repr = torch.cat([visible_repr, imagination_repr], dim=-1)
            residual = self.residual_head(fused_repr).squeeze(-1)
            gate_logit = self.gate_head(fused_repr).squeeze(-1)
        elif fusion_type == "relational":
            visible_relation = self.relation_visible_proj(visible_repr)
            imagination_relation = self.relation_imagination_proj(imagination_repr)
            relation_features = torch.cat(
                [
                    visible_relation,
                    imagination_relation,
                    visible_relation * imagination_relation,
                    torch.abs(visible_relation - imagination_relation),
                ],
                dim=-1,
            )
            residual = self.relation_residual_head(relation_features).squeeze(-1)
            if self.relation_residual_form == "difference":
                # 内容差分残差减去同一可见表示在“无想象”条件下的输出。
                # 因而任何只依赖可见模态或全局偏置的修正都会严格抵消。
                zero_imagination_repr = self.imagination_norm(
                    torch.zeros_like(raw_imagination_repr)
                )
                zero_imagination_relation = self.relation_imagination_proj(
                    zero_imagination_repr
                )
                zero_relation_features = torch.cat(
                    [
                        visible_relation,
                        zero_imagination_relation,
                        visible_relation * zero_imagination_relation,
                        torch.abs(visible_relation - zero_imagination_relation),
                    ],
                    dim=-1,
                )
                zero_residual = self.relation_residual_head(
                    zero_relation_features
                ).squeeze(-1)
                residual = residual - zero_residual
            gate_logit = self.relation_gate_head(relation_features).squeeze(-1)
        else:
            raise ValueError(f"Unknown gated fusion type: {fusion_type!r}")

        gate = torch.sigmoid(gate_logit)
        final_pred = direct_pred + gate * residual

        return {
            "direct_pred": direct_pred,
            "imagination_pred": imagination_pred,
            "residual": residual,
            "gate": gate,
            "gate_logit": gate_logit,
            "final_pred": final_pred,
        }

    def fuse_sentiment_scores(self, direct_pred, imagination_pred, direct_only=False):
        """以低维关系特征校准 Direct；direct_only 是同容量公平对照。"""
        if direct_only:
            # 用 Direct 自身替代想象分数，保留相同网络与参数量，同时允许
            # d 和 d^2 的非线性校准，避免把普通校准误认为想象增益。
            imagination_pred = direct_pred
        delta = direct_pred - imagination_pred
        score_features = torch.stack(
            [
                direct_pred,
                imagination_pred,
                delta,
                torch.abs(delta),
                direct_pred * imagination_pred,
            ],
            dim=-1,
        )
        correction = self.score_bottleneck_head(score_features).squeeze(-1)
        return direct_pred + correction, correction


class TemporalResampler(nn.Module):
    """把变长模态序列压缩为固定数量的、可学习的 soft tokens。"""

    def __init__(
        self,
        input_dim,
        hidden_size,
        num_tokens=4,
        num_heads=8,
        dropout=0.1,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by temporal num_heads")
        self.num_tokens = int(num_tokens)
        if self.num_tokens <= 0:
            raise ValueError("temporal num_tokens must be positive")

        # 两层 MLP 先完成模态空间到 LLM embedding 空间的非线性适配。
        self.input_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.query_tokens = nn.Parameter(
            torch.empty(1, self.num_tokens, hidden_size)
        )
        nn.init.normal_(self.query_tokens, mean=0.0, std=0.02)
        self.cross_attention = nn.MultiheadAttention(
            hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.output_norm = nn.LayerNorm(hidden_size)

    def forward(self, features, attention_mask):
        if features.ndim != 3:
            raise ValueError(
                f"TemporalResampler expects [B,T,D], got {tuple(features.shape)}"
            )
        if attention_mask is None:
            attention_mask = torch.ones(
                features.shape[:2], dtype=torch.bool, device=features.device
            )
        attention_mask = attention_mask.to(device=features.device, dtype=torch.bool)
        if attention_mask.shape != features.shape[:2]:
            raise ValueError(
                "temporal attention mask shape must match feature [B,T]"
            )
        if not bool(attention_mask.any(dim=1).all()):
            raise ValueError("each temporal feature sequence needs one valid frame")

        projected = self.input_mlp(features)
        queries = self.query_tokens.expand(features.size(0), -1, -1)
        attended, _ = self.cross_attention(
            query=queries,
            key=projected,
            value=projected,
            key_padding_mask=~attention_mask,
            need_weights=False,
        )
        return self.output_norm(queries + attended)


def apply_temporal_span_mask(
    features, attention_mask, missing_ratio, span_count=4, randomize=True
):
    """在 TemporalResampler 前把有效帧中的多个连续片段置零并屏蔽。"""
    ratio = float(missing_ratio)
    if ratio <= 0:
        return features, attention_mask
    if not 0.0 <= ratio < 1.0:
        raise ValueError("temporal_missing_ratio must be in [0, 1)")
    if features.ndim != 3:
        raise ValueError("temporal span mask expects features shaped [B,T,D]")
    if attention_mask is None:
        attention_mask = torch.ones(
            features.shape[:2], dtype=torch.bool, device=features.device
        )
    else:
        attention_mask = attention_mask.to(
            device=features.device, dtype=torch.bool
        ).clone()
    if attention_mask.shape != features.shape[:2]:
        raise ValueError("temporal span mask must match feature shape [B,T]")

    masked_features = features.clone()
    requested_spans = max(1, int(span_count))
    for batch_idx in range(features.size(0)):
        valid_positions = torch.nonzero(
            attention_mask[batch_idx], as_tuple=False
        ).flatten()
        valid_len = int(valid_positions.numel())
        if valid_len <= 1:
            continue
        mask_len = min(int(round(valid_len * ratio)), valid_len - 1)
        if mask_len <= 0:
            continue

        # 每段至少一个遮蔽帧、相邻 span 至少间隔一个可见帧。
        num_spans = min(requested_spans, mask_len, valid_len - mask_len + 1)
        span_lengths = [mask_len // num_spans] * num_spans
        for idx in range(mask_len % num_spans):
            span_lengths[idx] += 1

        remaining_gap = valid_len - mask_len - (num_spans - 1)
        gap_extras = [0] * (num_spans + 1)
        if remaining_gap > 0:
            if randomize:
                draws = torch.randint(
                    0, num_spans + 1, (remaining_gap,), device=features.device
                )
                for value in draws.tolist():
                    gap_extras[value] += 1
            else:
                for idx in range(remaining_gap):
                    gap_extras[idx % (num_spans + 1)] += 1

        local_mask = torch.zeros(
            valid_len, dtype=torch.bool, device=features.device
        )
        cursor = gap_extras[0]
        for span_idx, current_len in enumerate(span_lengths):
            local_mask[cursor:cursor + current_len] = True
            cursor += current_len
            if span_idx < num_spans - 1:
                cursor += 1 + gap_extras[span_idx + 1]

        positions_to_mask = valid_positions[local_mask]
        attention_mask[batch_idx, positions_to_mask] = False
        masked_features[batch_idx, positions_to_mask] = 0

    return masked_features, attention_mask


class MiniGPTBase(BaseModel):
    """
    Base class for MiniGPT-4 and MiniGPT-v2
    """

    def __init__(
        self,
        vit_model="eva_clip_g",
        img_size=224,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_vit=True,
        llama_model="",
        max_txt_len=32,
        max_context_len=3800,
        prompt_template="",
        end_sym='\n',
        low_resource=False,  # use 8 bit and put vit in cpu
        device_8bit=0,  # the device of 8bit model should be set when loading and cannot be changed anymore.
        lora_r=0,  # lora_r means lora is not used
        lora_target_modules=["q_proj", "v_proj"],
        lora_alpha=16,
        lora_dropout=0.05,
        use_spi_sft_head=False,
        spi_head_hidden_dim=256,
        spi_head_dropout=0.1,
        spi_lambda_reg=1.0,
        spi_score_bound=3.0,
        spi_use_observed_fusion=False,
        use_temporal_resampler=False,
        temporal_num_tokens=4,
        temporal_num_heads=8,
        temporal_dropout=0.1,
        temporal_missing_ratio=0.0,
        temporal_missing_modalities="",
        temporal_missing_span_count=4,
        use_gated_sentiment_head=False,
        gated_hidden_dim=256,
        gated_dropout=0.1,
        gated_training_stage="joint",
        gated_lambda_sent=1.0,
        gated_lambda_desc=0.2,
        gated_lambda_cons=0.2,
        gated_lambda_cf=0.0,
        gated_lambda_align=0.0,
        gated_cf_loss_type="smooth_l1",
        gated_fusion_type="concat",
        gated_relation_residual_form="absolute",
        gated_imagination_control="normal",
        gated_external_description_path="",
        gated_export_oracle_diagnostics=False,
        gated_separate_imagination_encoding=False,
        gated_negative_strategy="roll",
        classification_emotion_token_weight=1.0,
       
    ):
        super().__init__()

        self.llama_model, self.llama_tokenizer = self.init_llm(
            model_path=llama_model,
            low_resource=low_resource,
            low_res_device=device_8bit,
            lora_r=lora_r,
            lora_target_modules=lora_target_modules,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        self.llama_model_supports_loss_reduction = getattr(
            self.llama_model, "_supports_minigpt_loss_reduction", False
        )

        # self.visual_encoder, self.ln_vision = self.init_vision_encoder(
        #     vit_model, img_size, drop_path_rate, use_grad_checkpoint, vit_precision, freeze_vit
        # )

        self.visual_encoder = None
        self.ln_vision = None

        self.max_txt_len = max_txt_len
        self.max_context_len = max_context_len
        self.end_sym = end_sym
        # 默认为 1，保证所有旧 MOSI/MOSEI/SIMS 实验数学行为不变。
        self.classification_emotion_token_weight = float(
            classification_emotion_token_weight
        )
        if self.classification_emotion_token_weight < 1.0:
            raise ValueError("classification_emotion_token_weight must be >= 1")

        self.prompt_template = prompt_template
        self.prompt_list = []

        self.attention = Attention(output_dim=6)
        #self.CEloss = nn.CrossEntropyLoss()


        
        # # emotion classes (MELD = 7)
        # self.num_emotions = 7

        # hidden_size = self.llama_model.config.hidden_size

        # self.emotion_head = nn.Sequential(
        #     nn.Linear(hidden_size, 512),
        #     nn.ReLU(),
        #     nn.Dropout(0.3),
        #     nn.Linear(512, self.num_emotions)
        # )
        # self.CEloss = nn.CrossEntropyLoss()


        # 1. 修改目标维度：MOSI 是预测一个连续的 sentiment score，所以维度是 1
        self.num_emotions = 1 

        hidden_size = self.llama_model.config.hidden_size

        # 2. 重新定义 Emotion Head 为回归模型
        self.emotion_head = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),      # 增加一层平滑过渡
            nn.ReLU(),
            nn.Linear(128, self.num_emotions) # 最终输出 1 个 float 分值
        )
        # 3. 损失函数改为 MSELoss，因为我们现在是回归问题了
        self.MSEloss = nn.MSELoss()

        
        self.lambda_emo = 1
        self.lambda_gen = 1

        self.audio_proj = nn.Linear(1024, hidden_size)
        self.vision_proj = nn.Linear(1024, hidden_size)

        # 时序重采样默认关闭；新实验显式开启后，每种模态固定输出 4 个
        # soft tokens，并用四个彼此独立的缺失向量保持序列位置对齐。
        self.use_temporal_resampler = bool(use_temporal_resampler)
        self.temporal_num_tokens = int(temporal_num_tokens)
        self.audio_temporal_resampler = None
        self.vision_temporal_resampler = None
        self.temporal_missing_tokens = None
        self.temporal_missing_ratio = float(temporal_missing_ratio)
        if not 0.0 <= self.temporal_missing_ratio < 1.0:
            raise ValueError("temporal_missing_ratio must be in [0, 1)")
        if isinstance(temporal_missing_modalities, str):
            raw_modalities = temporal_missing_modalities.split(",")
        else:
            raw_modalities = temporal_missing_modalities or []
        self.temporal_missing_modalities = {
            str(value).strip().lower()
            for value in raw_modalities
            if str(value).strip()
        }
        invalid_modalities = self.temporal_missing_modalities - {"audio", "vision"}
        if invalid_modalities:
            raise ValueError(
                f"unsupported temporal missing modalities: {sorted(invalid_modalities)}"
            )
        self.temporal_missing_span_count = max(1, int(temporal_missing_span_count))
        if self.use_temporal_resampler:
            resampler_kwargs = dict(
                input_dim=1024,
                hidden_size=hidden_size,
                num_tokens=self.temporal_num_tokens,
                num_heads=int(temporal_num_heads),
                dropout=float(temporal_dropout),
            )
            self.audio_temporal_resampler = TemporalResampler(**resampler_kwargs)
            self.vision_temporal_resampler = TemporalResampler(**resampler_kwargs)
            self.temporal_missing_tokens = nn.Parameter(
                torch.empty(2, self.temporal_num_tokens, hidden_size)
            )
            nn.init.normal_(self.temporal_missing_tokens, mean=0.0, std=0.02)

        # SPI-SFT 新主路线：语言模型只生成缺失模态描述，独立回归头从
        # 描述末端 <|im_end|> 表示预测连续情感分数。开关默认关闭，旧实验
        # 继续使用原始“描述+文本分数”或 gated 分支，不受本实现影响。
        self.use_spi_sft_head = bool(use_spi_sft_head)
        self.spi_lambda_reg = float(spi_lambda_reg)
        self.spi_score_bound = float(spi_score_bound)
        # 可选对照：把可见条件表示与描述表示拼接后再回归。
        self.spi_use_observed_fusion = bool(spi_use_observed_fusion)
        if self.spi_lambda_reg < 0:
            raise ValueError("spi_lambda_reg must be non-negative")
        if self.spi_score_bound <= 0:
            raise ValueError("spi_score_bound must be positive")
        self.spi_regression_head = None
        if self.use_spi_sft_head:
            spi_regression_input_dim = hidden_size * (
                2 if self.spi_use_observed_fusion else 1
            )
            self.spi_regression_head = nn.Sequential(
                nn.LayerNorm(spi_regression_input_dim),
                nn.Linear(spi_regression_input_dim, spi_head_hidden_dim),
                nn.GELU(),
                nn.Dropout(spi_head_dropout),
                nn.Linear(spi_head_hidden_dim, 1),
            )

        # 新路线默认关闭，因此旧 YAML、旧 checkpoint 和原论文实验保持原行为。
        self.use_gated_sentiment_head = use_gated_sentiment_head
        if self.use_spi_sft_head and self.use_gated_sentiment_head:
            raise ValueError(
                "SPI-SFT head and gated sentiment head are mutually exclusive"
            )
        self.gated_sentiment_head = None
        self.gated_training_stage = gated_training_stage
        self.gated_lambda_sent = gated_lambda_sent
        self.gated_lambda_desc = gated_lambda_desc
        self.gated_lambda_cons = gated_lambda_cons
        # 反事实约束默认关闭，确保旧训练配置与 checkpoint 行为不变。
        self.gated_lambda_cf = gated_lambda_cf
        self.gated_lambda_align = gated_lambda_align
        self.gated_cf_loss_type = gated_cf_loss_type
        self.gated_fusion_type = gated_fusion_type
        self.gated_relation_residual_form = gated_relation_residual_form
        # 默认沿用旧的同序列表示；新实验可把描述单独送入冻结 LLM，
        # 阻断 description token 对可见模态 prompt 的因果注意力泄漏。
        self.gated_separate_imagination_encoding = bool(
            gated_separate_imagination_encoding
        )
        # roll 保留旧实验；opposite 为每个样本选择批内情感标签距离最大的描述，
        # 避免把同极性、语义仍相容的描述错误地当成强负例。
        self.gated_negative_strategy = gated_negative_strategy
        if self.gated_negative_strategy not in {"roll", "opposite"}:
            raise ValueError(
                "gated_negative_strategy must be 'roll' or 'opposite', "
                f"got {self.gated_negative_strategy!r}"
            )
        if self.gated_cf_loss_type not in {"smooth_l1", "l1"}:
            raise ValueError(
                "gated_cf_loss_type must be 'smooth_l1' or 'l1', "
                f"got {self.gated_cf_loss_type!r}"
            )
        if self.gated_fusion_type not in {"concat", "relational"}:
            raise ValueError(
                "gated_fusion_type must be 'concat' or 'relational', "
                f"got {self.gated_fusion_type!r}"
            )
        if self.gated_relation_residual_form not in {"absolute", "difference"}:
            raise ValueError(
                "gated_relation_residual_form must be 'absolute' or 'difference', "
                f"got {self.gated_relation_residual_form!r}"
            )
        # 只在生成描述的验证/测试前向中启用，用于判断残差收益是否来自想象内容。
        self.gated_imagination_control = gated_imagination_control
        self.gated_external_descriptions = {}
        if gated_external_description_path:
            with open(
                gated_external_description_path, "r", encoding="utf-8"
            ) as handle:
                external_payload = json.load(handle)
            external_mapping = external_payload.get("mapping", external_payload)
            self.gated_external_descriptions = {
                str(sample_id): (
                    value["description"] if isinstance(value, dict) else str(value)
                )
                for sample_id, value in external_mapping.items()
            }
        # 默认关闭；只在归因评测中导出 GT 描述的正常/打乱配对预测。
        self.gated_export_oracle_diagnostics = gated_export_oracle_diagnostics
        if self.gated_imagination_control not in {
            "normal",
            "external",
            "zero",
            "shuffle",
            "global_shuffle",
            "opposite_shuffle",
        }:
            raise ValueError(
                "unknown gated_imagination_control: "
                f"got {self.gated_imagination_control!r}"
            )
        if (
            self.gated_imagination_control
            in {"external", "global_shuffle", "opposite_shuffle"}
            and not self.gated_external_descriptions
        ):
            raise ValueError(
                "external imagination control requires "
                "gated_external_description_path"
            )
        if self.use_gated_sentiment_head:
            if self.gated_training_stage not in {
                "regression_probe",
                "imagination_probe",
                "score_bottleneck",
                "score_direct_control",
                "direct_warmup",
                "joint",
                "residual_only",
                "residual_relation",
                "relation_align",
                "relation_residual",
            }:
                raise ValueError(
                    "gated_training_stage must be 'regression_probe', "
                    "'imagination_probe', "
                    "'score_bottleneck', 'score_direct_control', "
                    "'direct_warmup', 'joint' "
                    "'residual_only', 'residual_relation', 'relation_align' "
                    "or 'relation_residual', "
                    f"got {self.gated_training_stage!r}"
                )
            self.gated_sentiment_head = GatedResidualSentimentHead(
                hidden_size=hidden_size,
                fusion_dim=gated_hidden_dim,
                dropout=gated_dropout,
                relation_residual_form=gated_relation_residual_form,
            )
        

        # 0: unused, 1: audio missing, 2: vision missing
        self.mask_embed = nn.Embedding(3, hidden_size)

        self.configure_gated_trainable_parameters()


        #         # === 新增：对比学习投影层 ===
        # self.feat_contrast_proj = nn.Linear(hidden_size, 256)
        # self.text_contrast_proj = nn.Linear(hidden_size, 256)
        # self.itc_temp = nn.Parameter(torch.ones([]) * 0.07) # 温度参数
        # self.lambda_itc = 0.1 # 对比损失权重
    def configure_spi_trainable_parameters(self):
        """SPI-SFT 只开放 LoRA、模态适配、缺失状态与连续回归头。"""
        if not self.use_spi_sft_head:
            return
        for name, parameter in self.named_parameters():
            shared_allowed = (
                "lora_" in name or "spi_regression_head." in name
            )
            if self.use_temporal_resampler:
                modality_allowed = any(
                    fragment in name
                    for fragment in (
                        "audio_temporal_resampler.",
                        "vision_temporal_resampler.",
                        "temporal_missing_tokens",
                    )
                )
            else:
                modality_allowed = any(
                    fragment in name
                    for fragment in (
                        "audio_proj.",
                        "vision_proj.",
                        "mask_embed.",
                    )
                )
            parameter.requires_grad = shared_allowed or modality_allowed

    def configure_gated_trainable_parameters(self):
        """按阶段控制参数，确保 residual-only 的增益可被严格归因。"""
        if not self.use_gated_sentiment_head:
            return

        concat_modules = (
            self.gated_sentiment_head.gate_head,
            self.gated_sentiment_head.residual_head,
        )
        relation_modules = (
            self.gated_sentiment_head.relation_visible_proj,
            self.gated_sentiment_head.relation_imagination_proj,
            self.gated_sentiment_head.relation_gate_head,
            self.gated_sentiment_head.relation_residual_head,
        )
        # 新增的分数头只在专用阶段训练；其余所有旧阶段保持原参数范围。
        for parameter in self.gated_sentiment_head.score_bottleneck_head.parameters():
            parameter.requires_grad = False
        # 未选中的融合分支始终冻结，保持旧 concat 实验的参数范围不变。
        inactive_modules = (
            relation_modules
            if self.gated_fusion_type == "concat"
            else concat_modules
        )
        for module in inactive_modules:
            for parameter in module.parameters():
                parameter.requires_grad = False

        if self.gated_training_stage == "regression_probe":
            # 线性探针只训练可见表示归一化层和情感回归头。其余骨干、
            # LoRA、模态投影及想象融合分支全部冻结，从而把 SFT 与 TGRF
            # 的差异严格归因于进入回归头之前已经学到的共享表示。
            for parameter in self.parameters():
                parameter.requires_grad = False
            trainable_modules = (
                self.gated_sentiment_head.visible_norm,
                self.gated_sentiment_head.direct_head,
            )
            for module in trainable_modules:
                for parameter in module.parameters():
                    parameter.requires_grad = True
            return

        if self.gated_training_stage == "imagination_probe":
            # 冻结可见模态、Direct、融合门控和 LLM，只训练描述归一化与
            # 描述回归头；由此隔离测量 TGRF 想象文本自身的情感可用性。
            for parameter in self.parameters():
                parameter.requires_grad = False
            trainable_modules = (
                self.gated_sentiment_head.imagination_norm,
                self.gated_sentiment_head.imagination_head,
            )
            for module in trainable_modules:
                for parameter in module.parameters():
                    parameter.requires_grad = True
            return

        if self.gated_training_stage in {"score_bottleneck", "score_direct_control"}:
            # Direct 与描述探针均由前序 checkpoint 冻结恢复，本阶段只学习
            # 五维分数关系上的小修正头。
            for parameter in self.parameters():
                parameter.requires_grad = False
            for parameter in self.gated_sentiment_head.score_bottleneck_head.parameters():
                parameter.requires_grad = True
            return

        if self.gated_training_stage == "direct_warmup":
            # warmup 只训练 Direct 锚点，gate/residual 保持初始状态。
            for module in concat_modules + relation_modules:
                for parameter in module.parameters():
                    parameter.requires_grad = False
            return

        if self.gated_training_stage == "residual_only":
            # 固定 LLM、模态投影、可见表示归一化和 Direct head。
            # 只允许 imagination norm、gate、residual 学习，避免 Direct
            # 分支持续训练后被误认为 imagination 带来的提升。
            for parameter in self.parameters():
                parameter.requires_grad = False
            trainable_modules = (
                self.gated_sentiment_head.imagination_norm,
                self.gated_sentiment_head.gate_head,
                self.gated_sentiment_head.residual_head,
            )
            for module in trainable_modules:
                for parameter in module.parameters():
                    parameter.requires_grad = True

        if self.gated_training_stage == "residual_relation":
            # 关系融合阶段继续冻结 Direct，只训练想象归一化和显式匹配模块。
            for parameter in self.parameters():
                parameter.requires_grad = False
            trainable_modules = (
                self.gated_sentiment_head.imagination_norm,
                self.gated_sentiment_head.relation_visible_proj,
                self.gated_sentiment_head.relation_imagination_proj,
                self.gated_sentiment_head.relation_gate_head,
                self.gated_sentiment_head.relation_residual_head,
            )
            for module in trainable_modules:
                for parameter in module.parameters():
                    parameter.requires_grad = True

        if self.gated_training_stage == "relation_align":
            # 第一阶段只学习“可见语义—想象语义”是否匹配。残差头保持零初始化，
            # 避免情感损失和反事实损失在训练开始时把最优解共同推向零残差。
            for parameter in self.parameters():
                parameter.requires_grad = False
            trainable_modules = (
                self.gated_sentiment_head.imagination_norm,
                self.gated_sentiment_head.relation_visible_proj,
                self.gated_sentiment_head.relation_imagination_proj,
                self.gated_sentiment_head.relation_gate_head,
            )
            for module in trainable_modules:
                for parameter in module.parameters():
                    parameter.requires_grad = True

        if self.gated_training_stage == "relation_residual":
            # 第二阶段固定已经学好的关系门控，只让残差头学习情感修正。
            # 此时错误描述由门控抑制，不再从第一步施加强 L1 约束造成零解。
            for parameter in self.parameters():
                parameter.requires_grad = False
            for parameter in (
                self.gated_sentiment_head.relation_residual_head.parameters()
            ):
                parameter.requires_grad = True

    def reset_imagination_probe_parameters(self, seed):
        """仅按指定 seed 重置想象描述探针，不扰动冻结主干与 Direct 锚点。"""
        if not self.use_gated_sentiment_head:
            raise RuntimeError("重置想象探针前必须启用 gated sentiment head")

        probe_modules = (
            self.gated_sentiment_head.imagination_norm,
            self.gated_sentiment_head.imagination_head,
        )
        # fork_rng 只在局部使用探针 seed，避免初始化动作提前消耗训练阶段的
        # DataLoader/Dropout 随机流；训练入口会在建模后统一恢复 run.seed。
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            for probe_module in probe_modules:
                for module in probe_module.modules():
                    reset_parameters = getattr(module, "reset_parameters", None)
                    if callable(reset_parameters):
                        reset_parameters()

    def parse_missing_mode(self, missing_mode):
        MODE_CONFIG = {
            0: ["text", "audio", "vision"],
            1: ["audio", "vision"],       # text missing
            2: ["text", "vision"],        # audio missing
            3: ["text", "audio"],         # vision missing
            4: ["vision"],                # text+audio missing
            5: ["audio"],                 # text+vision missing
            6: ["text"],                  # audio+vision missing
        }

        visible = MODE_CONFIG[missing_mode]

        use_text = "text" in visible
        use_audio = "audio" in visible
        use_vision = "vision" in visible

        return use_text, use_audio, use_vision

    def clean_generated_text(self, text):
        text = text.replace("<|im_start|>", "").replace("<|im_end|>", "")
        for sep in ("### OUTPUT:", "### ANSWER:", "[/INST]", "assistant\n"):
            if sep in text:
                text = text.split(sep)[-1]

        lines = []
        allowed_prefixes = (
            "[Utterance]:",
            "[Semantic Description]:",
            "[Audio Description]:",
            "[Visual Description]:",
            "[Sentiment Score]:",
        )
        for line in text.splitlines():
            line = line.strip()
            if line.startswith(allowed_prefixes):
                lines.append(line)
        if lines:
            return "\n".join(lines).strip()

        for marker in allowed_prefixes:
            if marker in text:
                return (marker + text.split(marker, 1)[1]).strip()
        return text.strip()

    def vit_to_cpu(self):
        self.ln_vision.to("cpu")
        self.ln_vision.float()
        self.visual_encoder.to("cpu")
        self.visual_encoder.float()

    def get_context_emb(self, prompt, img_list):
        device = img_list[0].device
        
        prompt_segs = prompt.split('<VideoHere>')
        assert len(prompt_segs) == len(img_list) + 1, "Unmatched numbers of image placeholders and images."
        seg_tokens = [
            self.llama_tokenizer(
                seg, return_tensors="pt", add_special_tokens=i==0).to(device).input_ids # only add bos to the first seg
            for i, seg in enumerate(prompt_segs)
        ]
        seg_embs = [self.embed_tokens(seg_t) for seg_t in seg_tokens]

        mixed_embs = [emb for pair in zip(seg_embs[:-1], img_list) for emb in pair] + [seg_embs[-1]]
        mixed_embs = torch.cat(mixed_embs, dim=1)
        return mixed_embs

    def prompt_wrap(self, img_embeds, atts_img, prompts, lengths=None):
        if prompts is None or len(prompts) == 0:
            # prompts is not provided, just return the original image embedding
            return img_embeds, atts_img
        elif img_embeds is None:
            # prompt is provided but there is no image embedding. return the prompt embedding in right padding
            self.llama_tokenizer.padding_side = "right"
            prompt_tokens = self.llama_tokenizer(
                prompts,
                return_tensors="pt",
                padding="longest",
                add_special_tokens=False
            ).to(self.device)
            prompt_embeds = self.embed_tokens(prompt_tokens.input_ids)

            #print("text_emb", torch.isnan(prompt_embeds).any(), prompt_embeds.mean(), prompt_embeds.std())
            atts_prompt = prompt_tokens.attention_mask
            return prompt_embeds, atts_prompt
        else:
            # return the multi-modal embedding in right padding
            emb_lists = []
            if isinstance(prompts, str):
                prompts = [prompts] * len(img_embeds)

            for idx, (each_img_embed, each_prompt) in enumerate(zip(img_embeds, prompts)):
                each_video_feature = each_img_embed[-4:] # cls_tk_feats
                each_img_embed = each_img_embed[:-4]
                # each_video_feature = each_img_embed[-3:] # 
                # each_img_embed = each_img_embed[:-3]

                pn = each_img_embed.shape[-2]
                if lengths is not None:
                    each_img_embed = each_img_embed.reshape(-1, each_img_embed.shape[-1])
                    each_img_embed = each_img_embed[:lengths[idx] * pn]
                
                p_segs = each_prompt.split('<VideoHere>')
                interleave_emb = []
                for idx, seg in enumerate(p_segs[:-1]):
                    p_tokens = self.llama_tokenizer(
                        seg, return_tensors="pt", add_special_tokens=False).to(img_embeds.device)
                    p_embed = self.embed_tokens(p_tokens.input_ids)
                    interleave_emb.append(torch.cat([p_embed, each_img_embed[None][:, idx * pn:(idx + 1) * pn]], dim=1))
                wrapped_emb = torch.cat(interleave_emb, dim=1)

                # 插入video features
                f_segs = p_segs[-1].split('<FeatureHere>')
                f_tokens = self.llama_tokenizer(
                    f_segs[0], return_tensors="pt", add_special_tokens=False).to(img_embeds.device)
                f_embed = self.embed_tokens(f_tokens.input_ids)
                f_wrapped_emb = torch.cat([f_embed, each_video_feature[None][:] ], dim=1)

                p_tokens = self.llama_tokenizer(
                    # p_segs替换为f_segs
                    f_segs[-1], return_tensors="pt", add_special_tokens=False).to(img_embeds.device)
                p_embed = self.embed_tokens(p_tokens.input_ids)
                wrapped_emb = torch.cat([wrapped_emb, f_wrapped_emb, p_embed], dim=1)
                emb_lists.append(wrapped_emb)

            emb_lens = [emb.shape[1] for emb in emb_lists]
            pad_emb = self.embed_tokens(torch.tensor(self.llama_tokenizer.pad_token_id, device=img_embeds.device))

            max_length = max(emb_lens) if max(emb_lens) < self.max_context_len else self.max_context_len
            wrapped_embs = pad_emb.expand(len(emb_lens), max_length, -1).clone()
            wrapped_atts = torch.zeros([len(emb_lens), max_length], dtype=torch.int, device=img_embeds.device)
            
            for i, emb in enumerate(emb_lists):
                length = emb_lens[i] if emb_lens[i] < self.max_context_len else self.max_context_len
                wrapped_embs[i, :length] = emb[:, :length]
                wrapped_atts[i, :length] = 1
            return wrapped_embs, wrapped_atts

    def prompt_wrap_modality_tokens(self, prompts, modality_tokens):
        """将连续模态 token 插入 Prompt 中与标签严格对应的占位符位置。"""
        if isinstance(prompts, str):
            prompts = [prompts]
        marker_names = tuple(modality_tokens.keys())
        embed_lists = []

        for sample_idx, prompt in enumerate(prompts):
            cursor = 0
            pieces = []
            while cursor < len(prompt):
                matches = [
                    (prompt.find(marker, cursor), marker)
                    for marker in marker_names
                    if prompt.find(marker, cursor) >= 0
                ]
                if not matches:
                    segment = prompt[cursor:]
                    if segment:
                        token_ids = self.llama_tokenizer(
                            segment,
                            return_tensors="pt",
                            add_special_tokens=False,
                        ).to(self.device).input_ids
                        pieces.append(self.embed_tokens(token_ids))
                    cursor = len(prompt)
                    break

                marker_pos, marker = min(matches, key=lambda item: item[0])
                segment = prompt[cursor:marker_pos]
                if segment:
                    token_ids = self.llama_tokenizer(
                        segment,
                        return_tensors="pt",
                        add_special_tokens=False,
                    ).to(self.device).input_ids
                    pieces.append(self.embed_tokens(token_ids))
                pieces.append(modality_tokens[marker][sample_idx : sample_idx + 1])
                cursor = marker_pos + len(marker)

            if not pieces:
                raise ValueError("Aligned prompt produced an empty embedding sequence")
            embed_lists.append(torch.cat(pieces, dim=1))

        embed_lens = [emb.shape[1] for emb in embed_lists]
        max_length = min(max(embed_lens), self.max_context_len)
        pad_id = torch.tensor(
            self.llama_tokenizer.pad_token_id, device=self.device
        )
        pad_embed = self.embed_tokens(pad_id)
        wrapped_embeds = pad_embed.expand(
            len(embed_lists), max_length, -1
        ).clone()
        wrapped_atts = torch.zeros(
            (len(embed_lists), max_length),
            dtype=torch.long,
            device=self.device,
        )
        for sample_idx, embeddings in enumerate(embed_lists):
            length = min(embeddings.shape[1], max_length)
            wrapped_embeds[sample_idx, :length] = embeddings[0, :length]
            wrapped_atts[sample_idx, :length] = 1
        return wrapped_embeds, wrapped_atts

    def concat_emb_input_output(self, input_embs, input_atts, output_embs, output_atts):
        """
        Concatenate the batched input embedding and batched output embedding together.
        Both the input and the output embedding should be right padded.
        """
        input_lens = []
        cat_embs = []
        cat_atts = []
        for i in range(input_embs.size(0)):
            input_len = input_atts[i].sum()
            input_lens.append(input_len)
            cat_embs.append(
                torch.cat([
                    input_embs[i][:input_len],
                    output_embs[i],
                    input_embs[i][input_len:]
                ])
            )
            cat_atts.append(
                torch.cat([
                    input_atts[i][:input_len],
                    output_atts[i],
                    input_atts[i][input_len:]
                ])
            )
        cat_embs = torch.stack(cat_embs)
        cat_atts = torch.stack(cat_atts)
        return cat_embs, cat_atts, input_lens

    def tokenize_conversation(self, conv_q, conv_a):
        """concatenate conversation and make sure the model is only trained to regress the answer"""

        to_regress_token_ids_list = []
        targets_list = []

        batch_size = len(conv_q)
        for batch_idx in range(batch_size):
            questions, answers = conv_q[batch_idx], conv_a[batch_idx]
            questions = [self.llama_tokenizer(self.llama_tokenizer.bos_token + q,
                                              return_tensors="pt",
                                              add_special_tokens=False).to(self.device) for q in questions[1:]]  # the first question is handled in the prompt wrap function, skip it
            answers = [self.llama_tokenizer(a + self.end_sym,
                                            return_tensors="pt",
                                            add_special_tokens=False).to(self.device) for a in answers]
            cur_id = []
            cur_target = []
            for i in range(len(questions)):
                cur_id.append(answers[i].input_ids)
                cur_target.append(answers[i].input_ids)
                cur_id.append(questions[i].input_ids)
                cur_target.append(torch.ones_like(questions[i].input_ids) * -100)

            cur_id.append(answers[-1].input_ids)
            cur_target.append(answers[-1].input_ids)

            cur_id = torch.cat(cur_id, dim=1)
            cur_target = torch.cat(cur_target, dim=1)
            to_regress_token_ids_list.append(cur_id)
            targets_list.append(cur_target)

        max_len = min(max([target.shape[1] for target in targets_list]), self.max_txt_len)
        to_regress_token_ids = torch.ones([batch_size, max_len],
                                          dtype=cur_id.dtype, device=self.device) * self.llama_tokenizer.pad_token_id
        targets = torch.ones([batch_size, max_len],
                                          dtype=cur_id.dtype, device=self.device) * -100
        for batch_idx in range(batch_size):
            cur_len = to_regress_token_ids_list[batch_idx].shape[1]
            to_regress_token_ids[batch_idx, :cur_len] = to_regress_token_ids_list[batch_idx][0, :max_len]
            targets[batch_idx, :cur_len] = targets_list[batch_idx][0, :max_len]

        to_regress_token_attn = (to_regress_token_ids != self.llama_tokenizer.pad_token_id).to(torch.int)

        return to_regress_token_ids, to_regress_token_attn, targets

    def preparing_embedding(self, samples):
        ### prepare input tokens
        if 'image' in samples:
            # img_embeds, img_atts = self.encode_img(samples["image"])
            img_embeds, img_atts = self.encode_img(samples["image"], samples["video_features"]) 
        else:
            img_embeds = img_atts = None

        if 'conv_q' in samples:
            # handeling conversation datasets
            conv_q, conv_a = samples['conv_q'], samples['conv_a']

            connect_sym = samples['connect_sym'][0]
            conv_q = [q.split(connect_sym)for q in conv_q]
            conv_a = [a.split(connect_sym) for a in conv_a]

            conv_q = [[self.prompt_template.format(item) for item in items] for items in conv_q]

            cond_embeds, cond_atts = self.prompt_wrap(img_embeds, img_atts, [q[0] for q in conv_q])
            regress_token_ids, regress_atts, part_targets = self.tokenize_conversation(conv_q, conv_a)

        else:
                      
            if "instruction_input" in samples:

                # ===== 1️⃣ missing mode =====
                missing_mode = samples.get("missing_mode", 6)
                if isinstance(missing_mode, torch.Tensor):
                    missing_mode = missing_mode[0].item()
                use_text, use_audio, use_vision = self.parse_missing_mode(missing_mode)

                # 部分缺失实验允许目标模态保留未遮蔽的真实帧。例如 m3 配置
                # vision + 0.5 时仍预测视觉描述，但输入 50% 可见视觉时序。
                partial_audio = (
                    self.temporal_missing_ratio > 0
                    and "audio" in self.temporal_missing_modalities
                )
                partial_vision = (
                    self.temporal_missing_ratio > 0
                    and "vision" in self.temporal_missing_modalities
                )
                use_audio = use_audio or partial_audio
                use_vision = use_vision or partial_vision

                audio_feature = samples.get("audio_feature", None)
                vision_feature = samples.get("vision_feature", None)
                audio_attn_mask = samples.get("audio_attn_mask", None)
                vision_attn_mask = samples.get("vision_attn_mask", None)

                feature_tokens = []
                feature_atts = []

                B = None

                # ===== 2️⃣ AUDIO =====
                if audio_feature is not None:
                    audio_feature = audio_feature.to(self.device)

                    if use_audio:
                        if self.use_temporal_resampler:
                            if partial_audio:
                                audio_feature, audio_attn_mask = apply_temporal_span_mask(
                                    audio_feature,
                                    audio_attn_mask,
                                    self.temporal_missing_ratio,
                                    self.temporal_missing_span_count,
                                    randomize=self.training,
                                )
                            audio_token = self.audio_temporal_resampler(
                                audio_feature, audio_attn_mask
                            )
                        else:
                            audio_token = self.audio_proj(audio_feature)
                    else:
                        B = audio_feature.size(0)
                        if self.use_temporal_resampler:
                            audio_token = self.temporal_missing_tokens[0].unsqueeze(0).expand(
                                B, -1, -1
                            )
                        else:
                            mask_id = torch.full(
                                (B,), 1, dtype=torch.long, device=self.device
                            )
                            audio_token = self.mask_embed(mask_id).unsqueeze(1)

                    B = audio_token.size(0)

                    feature_tokens.append(audio_token)

                    audio_att = torch.ones(
                        (audio_token.size(0), audio_token.size(1)),
                        dtype=torch.long,
                        device=self.device
                    )
                    feature_atts.append(audio_att)

                # ===== 3️⃣ VISION =====
                if vision_feature is not None:
                    vision_feature = vision_feature.to(self.device)

                    if use_vision:
                        if self.use_temporal_resampler:
                            if partial_vision:
                                vision_feature, vision_attn_mask = apply_temporal_span_mask(
                                    vision_feature,
                                    vision_attn_mask,
                                    self.temporal_missing_ratio,
                                    self.temporal_missing_span_count,
                                    randomize=self.training,
                                )
                            vision_token = self.vision_temporal_resampler(
                                vision_feature, vision_attn_mask
                            )
                        else:
                            vision_token = self.vision_proj(vision_feature)
                    else:
                        if B is None:
                            B = vision_feature.size(0)
                        if self.use_temporal_resampler:
                            vision_token = self.temporal_missing_tokens[1].unsqueeze(0).expand(
                                B, -1, -1
                            )
                        else:
                            mask_id = torch.full(
                                (B,), 2, dtype=torch.long, device=self.device
                            )
                            vision_token = self.mask_embed(mask_id).unsqueeze(1)

                    feature_tokens.append(vision_token)

                    vision_att = torch.ones(
                        (vision_token.size(0), vision_token.size(1)),
                        dtype=torch.long,
                        device=self.device
                    )
                    feature_atts.append(vision_att)

                # ===== 4️⃣ concat =====
                if len(feature_tokens) > 0:
                    feature_tokens = torch.cat(feature_tokens, dim=1)
                    feature_atts = torch.cat(feature_atts, dim=1)
                else:
                    feature_tokens = None
                    feature_atts = None

                instruction = samples["instruction_input"]            
            
               
                # print("audio_emb", torch.isnan(audio_token).any(), audio_token.mean(), audio_token.std())
                # print("vision_emb", torch.isnan(vision_token).any(), vision_token.mean(), vision_token.std())
            elif self.prompt_list:
                instruction = random.choice(self.prompt_list)
            else:
                instruction = None

            if hasattr(self, 'chat_template') and self.chat_template:
                #logging.info("Applying Chat Format from Config.")
                instruction = [self.prompt_template.format(instruct) for instruct in instruction]

            if 'length' in samples:
                # the input is a image train (like videos)
                bsz, pn, hs = img_embeds.shape
                img_embeds = img_embeds.reshape(len(samples['image']), -1, pn, hs)
                cond_embeds, cond_atts = self.prompt_wrap(img_embeds, img_atts, instruction, samples['length'])
            else:
                aligned_markers = (
                    "<AudioFeatureHere>",
                    "<VisionFeatureHere>",
                    "<AudioMissingHere>",
                    "<VisionMissingHere>",
                )
                uses_aligned_prompt = any(
                    marker in text
                    for marker in aligned_markers
                    for text in instruction
                )
                if uses_aligned_prompt:
                    if audio_feature is None or vision_feature is None:
                        raise ValueError(
                            "Aligned prompt requires audio and vision tensors to "
                            "construct visible or missing modality tokens"
                        )
                    replacements = {
                        "<AudioFeatureHere>": audio_token,
                        "<VisionFeatureHere>": vision_token,
                        "<AudioMissingHere>": audio_token,
                        "<VisionMissingHere>": vision_token,
                    }
                    cond_embeds, cond_atts = self.prompt_wrap_modality_tokens(
                        instruction, replacements
                    )
                else:
                    cond_embeds, cond_atts = self.prompt_wrap(
                        img_embeds, img_atts, instruction
                    )
                if feature_tokens is not None and not uses_aligned_prompt:
                    # Keep Qwen/LLaMA chat tokens at the beginning of the sequence.
                    # Prefixing learned feature embeddings before <|im_start|>/[INST]
                    # breaks the instruction template and causes role/template leakage.
                    cond_embeds = torch.cat([cond_embeds, feature_tokens], dim=1)

                    # feature_atts = torch.ones(
                    #     feature_tokens.size()[:-1],
                    #     dtype=cond_atts.dtype,
                    #     device=cond_atts.device
                    # )

                    cond_atts = torch.cat([cond_atts, feature_atts], dim=1)    

                                # 计算各部分长度
                feat_len = feature_tokens.shape[1] if feature_tokens is not None else 0
                text_len = cond_embeds.shape[1] - feat_len # 减去特征长度就是文本长度
                

            

            ### prepare target tokens
            self.llama_tokenizer.padding_side = "right"
            
            # text = [t + "\n[END]" + self.end_sym for t in samples["answer"]]
            #   # 只加一次
            #text = [t.strip() + " [END]" for t in samples["answer"]]## 去掉首尾空白，然后加一个空格作为分隔，最后加结束标记

            # 既然 [END] 被切碎，我们直接用 Llama 亲生的 EOS 标记
            text = [t.strip() + self.llama_tokenizer.eos_token for t in samples["answer"]]
            
            

            regress_tokens = self.llama_tokenizer(
                text,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                add_special_tokens=False
            ).to(self.device)

            regress_token_ids = regress_tokens.input_ids
            regress_atts = regress_tokens.attention_mask
            part_targets = regress_token_ids.masked_fill(
                regress_token_ids == self.llama_tokenizer.pad_token_id, -100
            )

        regress_embeds = self.embed_tokens(regress_token_ids)

        return cond_embeds, cond_atts, regress_embeds, regress_atts, part_targets, feat_len

    def _build_gated_masks(
        self,
        attention_mask,
        targets,
        input_lens,
        bos_offset,
        description_answers,
    ):
        """构造可见条件与描述 token 的互斥 mask，排除真实情感分数。"""
        condition_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
        description_mask = torch.zeros_like(attention_mask, dtype=torch.bool)

        for index, input_len in enumerate(input_lens):
            condition_end = int(input_len) + bos_offset
            condition_mask[index, :condition_end] = attention_mask[
                index, :condition_end
            ].bool()

            description = description_answers[index].strip()
            if not description:
                raise ValueError(
                    "description_answer cannot be empty when gated sentiment is enabled"
                )
            description_ids = self.llama_tokenizer(
                description,
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids
            description_len = int(description_ids.shape[1])
            available_target_len = int(targets[index].ne(-100).sum().item())
            description_len = min(description_len, available_target_len)
            description_mask[
                index, condition_end : condition_end + description_len
            ] = True

        return condition_mask, description_mask

    @staticmethod
    def _masked_mean(hidden_states, mask):
        mask = mask.unsqueeze(-1).to(hidden_states.dtype)
        return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

    @staticmethod
    def _last_supervised_hidden(hidden_states, targets):
        """提取每条描述最后一个受监督 token（即 <|im_end|>）的表示。"""
        supervised = targets.ne(-100)
        if not bool(supervised.any(dim=1).all()):
            raise ValueError("SPI-SFT requires at least one description token per sample")
        reversed_offset = supervised.flip(dims=[1]).long().argmax(dim=1)
        last_index = supervised.size(1) - 1 - reversed_offset
        batch_index = torch.arange(hidden_states.size(0), device=hidden_states.device)
        return hidden_states[batch_index, last_index]

    def _description_mean_hidden(self, hidden_states, targets):
        """仅对真实描述 token 做均值池化，排除 Prompt、Padding 与 EOS。"""
        description_mask = targets.ne(-100)
        eos_token_id = self.llama_tokenizer.eos_token_id
        if eos_token_id is not None:
            description_mask = description_mask & targets.ne(eos_token_id)
        if not bool(description_mask.any(dim=1).all()):
            raise ValueError(
                "SPI-SFT masked mean pooling needs one non-EOS description token"
            )
        return self._masked_mean(hidden_states, description_mask)

    def _spi_score(self, description_repr):
        """将描述表示映射到数据集允许的连续情感区间。"""
        if self.spi_regression_head is None:
            raise RuntimeError("SPI-SFT regression head is not enabled")
        head_dtype = next(self.spi_regression_head.parameters()).dtype
        raw_score = self.spi_regression_head(
            description_repr.to(head_dtype)
        ).squeeze(-1)
        return self.spi_score_bound * torch.tanh(raw_score)

    def _spi_regression_repr(
        self,
        hidden_states,
        targets,
        attention_mask,
        input_lens,
        bos_offset,
        feat_len,
        missing_mode,
    ):
        """构造描述回归表示；可选拼接可见条件的上下文化表示。"""
        description_repr = self._description_mean_hidden(hidden_states, targets)
        if not self.spi_use_observed_fusion:
            return description_repr
        observed_feature_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
        for index, input_len in enumerate(input_lens):
            condition_end = int(input_len) + bos_offset
            # 旧版条件末尾固定按 Audio→Vision 排列两组 soft tokens。
            # h_obs 只池化真实可见的非文本模态 token：不包含 Prompt、原始
            # 文本 token 或 missing tokens，确保对照严格对应“Observed Feature”。
            if feat_len <= 0 or missing_mode not in (2, 3):
                raise ValueError(
                    "Observed-feature fusion currently supports temporal m2/m3 only"
                )
            per_modality_len = int(feat_len) // 2
            feature_start = condition_end - int(feat_len)
            if missing_mode == 2:  # 缺音频：真实可见特征是后半组 Vision tokens。
                observed_feature_mask[
                    index,
                    feature_start + per_modality_len : condition_end,
                ] = True
            else:  # 缺视觉：真实可见特征是前半组 Audio tokens。
                observed_feature_mask[
                    index,
                    feature_start : feature_start + per_modality_len,
                ] = True
        observed_repr = self._masked_mean(hidden_states, observed_feature_mask)
        return torch.cat([observed_repr, description_repr], dim=-1)

    def _encode_gated_descriptions_separately(self, descriptions):
        """在不含可见模态上下文的序列中编码想象描述。"""
        cleaned = [
            str(text).strip() or "[No reliable missing-modality description]"
            for text in descriptions
        ]
        tokens = self.llama_tokenizer(
            cleaned,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_txt_len,
            add_special_tokens=True,
        )
        device = next(self.llama_model.parameters()).device
        input_ids = tokens.input_ids.to(device)
        attention_mask = tokens.attention_mask.to(device)
        # 双 checkpoint residual 阶段把语义编码器视为冻结特征提取器；
        # 梯度只进入 imagination norm、gate 和 residual 小头。
        with torch.no_grad(), self.maybe_autocast():
            outputs = self.llama_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=None,
                return_dict=True,
                output_hidden_states=True,
            )
        return self._masked_mean(
            outputs.hidden_states[-1], attention_mask.bool()
        )

    @staticmethod
    def _reduce_sample_loss(sample_loss, reduction):
        if reduction == "none":
            return sample_loss
        if reduction == "sum":
            return sample_loss.sum()
        return sample_loss.mean()

    def forward(self, samples, reduction='mean'):
        # import pdb
        # pdb.set_trace()
        # samples['image'].shape -> [1, 3, 448, 448]

        # prepare the embedding to condition and the embedding to regress
        cond_embeds, cond_atts, regress_embeds, regress_atts, part_targets, feat_len = \
            self.preparing_embedding(samples)

        # concat the embedding to condition and the embedding to regress
        inputs_embeds, attention_mask, input_lens = \
            self.concat_emb_input_output(cond_embeds, cond_atts, regress_embeds, regress_atts)

        # Add BOS only for models that define one. Qwen ChatML prompts already carry
        # their own start tokens; using PAD as a fake BOS gives the model noise.
        bos_offset = 0
        if self.llama_tokenizer.bos_token_id is not None:
            bos = torch.ones_like(part_targets[:, :1]) * self.llama_tokenizer.bos_token_id
            bos_embeds = self.embed_tokens(bos)
            bos_atts = cond_atts[:, :1]
            inputs_embeds = torch.cat([bos_embeds, inputs_embeds], dim=1)
            attention_mask = torch.cat([bos_atts, attention_mask], dim=1)
            bos_offset = 1

        # ensemble the final targets
        targets = torch.ones([inputs_embeds.shape[0], inputs_embeds.shape[1]],
                             dtype=torch.long).to(self.device).fill_(-100)

        for i, target in enumerate(part_targets):
            targets[i, input_lens[i]+bos_offset:input_lens[i]+len(target)+bos_offset] = target



        with self.maybe_autocast():
            llm_inputs = dict(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=targets,
                output_hidden_states=True,
            )
            if self.llama_model_supports_loss_reduction:
                llm_inputs["reduction"] = reduction

            outputs = self.llama_model(**llm_inputs)

        # with self.maybe_autocast():
                        
        #     outputs = self.llama_model(
        #         inputs_embeds=inputs_embeds,
        #         attention_mask=attention_mask,
        #         return_dict=True,
        #         labels=None, # 注意：设为 None，不让 LLM 内部算 Loss
        #         output_hidden_states=True,
        #     )

        # logits = outputs.logits
        # # if targets is not None:
        # #     # 打印非 -100 的标签数量
        # #     valid_tokens = (targets != -100).sum().item()
        # #     print(f"DEBUG: Valid tokens in targets: {valid_tokens}")
        # #     if valid_tokens == 0:
        # #         print("ERROR: No valid tokens to compute loss!")

        # # 2. 在外面手动实现你那套“情感回归”需要的 Loss 逻辑
        # if targets is not None:
        #     # 标准的 Causal LM Shift 逻辑：预测下一个 token
        #     # logits: [batch, seq, vocab] -> [batch, seq-1, vocab]
        #     # targets: [batch, seq] -> [batch, seq-1]
        #     shift_logits = logits[..., :-1, :].contiguous()
        #     shift_labels = targets[..., 1:].contiguous()
            
        #     # 这里你可以随心所欲地控制 reduction
        #     from torch.nn import CrossEntropyLoss
        #     loss_fct = CrossEntropyLoss(reduction=reduction) # 这里的 reduction 是你传入的变量
            
        #     shift_logits = shift_logits.view(-1, self.llama_model.config.vocab_size)
        #     shift_labels = shift_labels.view(-1).to(shift_logits.device)
            
        #     loss = loss_fct(shift_logits, shift_labels)

        #     # 如果需要 "none" 模式下的特殊处理（对应你之前的逻辑）
        #     if reduction == "none":
        #         loss = loss.view(logits.size(0), -1).mean(1)

        
        gen_loss = outputs.loss
        if not self.llama_model_supports_loss_reduction:
            gen_loss = self._compute_causal_lm_loss(outputs.logits, targets, reduction)
        # ---------- 1. Generation Loss (文本生成的 Loss 保持不变) ----------
        # MELD单句第一阶段与MOSI-SFT使用相同生成loss；七分类标签不是连续分数。
        # 显式分支避免读取无意义的sentiment伪标签，旧MOSI路径完全不变。
        classification_sft = samples.get("classification_sft", False)
        if torch.is_tensor(classification_sft):
            classification_sft = bool(classification_sft.all().item())
        if classification_sft:
            if self.use_gated_sentiment_head:
                raise ValueError("MELD分类SFT不得启用情感回归门控头")
            marker_ids = self.llama_tokenizer(
                "[Emotion]:", add_special_tokens=False
            ).input_ids
            part_weights = build_suffix_supervision_weights(
                part_targets,
                marker_ids,
                self.classification_emotion_token_weight,
            ).to(outputs.logits.device)
            token_weights = torch.zeros_like(targets, dtype=torch.float32)
            for row_index, input_len in enumerate(input_lens):
                start = int(input_len) + bos_offset
                token_weights[
                    row_index, start : start + part_weights.shape[1]
                ] = part_weights[row_index]

            # Causal LM 在 t-1 位预测 t 位标签，权重必须做同样的 shift。
            shift_logits = outputs.logits[:, :-1, :].contiguous().float()
            shift_targets = targets[:, 1:].contiguous()
            shift_weights = token_weights[:, 1:].contiguous()
            token_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.shape[-1]),
                shift_targets.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(shift_targets)
            weighted_sum = (token_loss * shift_weights).sum(dim=1)
            weight_sum = shift_weights.sum(dim=1).clamp_min(1.0)
            sample_loss = weighted_sum / weight_sum
            if reduction == "none":
                classification_loss = sample_loss
            elif reduction == "sum":
                classification_loss = sample_loss.sum()
            else:
                classification_loss = sample_loss.mean()
            return {
                "loss": classification_loss,
                "description_loss": gen_loss,
            }
        #gen_loss = outputs.loss

        # ---------- 2. Semantic Representation ----------
        hidden_states = outputs.hidden_states[-1] # [Batch, Seq_len, Hidden_dim]
        # 提取最后一个 Token 的隐藏状态作为整体语义表示
        #semantic_repr = hidden_states[:, -1, :].to(next(self.emotion_head.parameters()).dtype)
        # 方案：使用平均池化获取生成文本的整体语义
        # 注意：你需要根据 targets != -100 的索引来找到哪些是生成的文本
        mask = (targets != -100).unsqueeze(-1).float() 
        semantic_repr = (hidden_states * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6)
        semantic_repr = semantic_repr.to(next(self.emotion_head.parameters()).dtype)



        # # ---------- 2. 新增：Contrastive Loss (ITC) ----------
        # # 获取特征部分的表示：取特征输入后的那个 position (注意 BOS 占了 0 号位)
        # # 这里的 feat_len 对应的是多模态特征插入后的长度
        # feat_idx = feat_len  # 因为加了 BOS，所以 index 刚好是 feat_len
        # feat_repr = hidden_states[:, feat_idx, :]
        
        # # 获取文本部分的表示：取整个序列的最后一个有效 Token (通常是 EOS 之前)
        # text_repr = hidden_states[:, -1, :] 

        # # 投影并归一化
        # z_feat = F.normalize(self.feat_contrast_proj(feat_repr.float()), dim=-1)
        # z_text = F.normalize(self.text_contrast_proj(text_repr.float()), dim=-1)

        # # 计算 InfoNCE  # 双向对比：特征找文本 + 文本找特征
        # logits = torch.matmul(z_feat, z_text.t()) / self.itc_temp
        # labels = torch.arange(logits.shape[0]).to(self.device)
        # itc_loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2


        # ---------- 3. Sentiment Prediction (回归预测) ----------
        # emos_logits 此时维度是 [Batch, 1]
        emos_pred = self.emotion_head(semantic_repr).squeeze(dim=-1)

        # 获取 Ground Truth (从 Dataset 传来的 sentiment 分数)
        # 确保数据类型为 float，因为回归需要浮点数
        sentiment_labels = samples["sentiment"].float().to(self.device)

        # 使用 MSE Loss 计算回归损失
        #emos_loss = self.MSEloss(emos_pred, sentiment_labels)

        # ---------- 4. Joint Loss ----------
        lambda_emotion = self.lambda_emo
        lambda_generation = self.lambda_gen
        #lambda_itc = self.lambda_itc

        # 在 MOSI 任务中，通常建议同时优化生成 Loss 和回归 Loss
        # total_loss = lambda_generation * gen_loss + lambda_emotion * emos_loss+self.lambda_itc * itc_loss

        # print(torch.isnan(hidden_states).any())
        # print(torch.isinf(hidden_states).any())
        # print(hidden_states.mean(), hidden_states.std())
        total_loss = gen_loss
        gated_outputs = None
        oracle_shuffled_outputs = None
        sentiment_loss = None
        description_loss = None
        consistency_loss = None
        counterfactual_loss = None
        alignment_loss = None

        if self.use_spi_sft_head:
            description_answers = samples.get("description_answer")
            if description_answers is None:
                raise KeyError(
                    "SPI-SFT training requires samples['description_answer']"
                )
            if any("[Sentiment Score]" in str(text) for text in samples["answer"]):
                raise ValueError(
                    "SPI-SFT answer must contain descriptions only; set "
                    "include_sentiment_in_answer=false"
                )

            # 回归分支覆盖整段 teacher-forcing 描述，严格排除 Prompt、Padding
            # 与 <|im_end|>；CE 建立表达能力，MSE 建立连续情感度量拓扑。
            description_repr = self._spi_regression_repr(
                hidden_states=hidden_states,
                targets=targets,
                attention_mask=attention_mask,
                input_lens=input_lens,
                bos_offset=bos_offset,
                feat_len=feat_len,
                missing_mode=int(samples["missing_mode"][0]),
            )
            spi_pred = self._spi_score(description_repr)
            sentiment_per_sample = F.mse_loss(
                spi_pred, sentiment_labels, reduction="none"
            )
            sentiment_loss = self._reduce_sample_loss(
                sentiment_per_sample, reduction
            )
            description_loss = gen_loss
            total_loss = description_loss + self.spi_lambda_reg * sentiment_loss
            emos_pred = spi_pred

        if self.use_gated_sentiment_head:
            description_answers = samples.get("description_answer")
            if description_answers is None:
                raise KeyError(
                    "Gated sentiment training requires samples['description_answer']"
                )

            condition_mask, description_mask = self._build_gated_masks(
                attention_mask=attention_mask,
                targets=targets,
                input_lens=input_lens,
                bos_offset=bos_offset,
                description_answers=description_answers,
            )
            head_dtype = next(self.gated_sentiment_head.parameters()).dtype
            visible_repr = self._masked_mean(hidden_states, condition_mask).to(
                head_dtype
            )
            if self.gated_separate_imagination_encoding:
                imagination_repr = self._encode_gated_descriptions_separately(
                    description_answers
                ).to(head_dtype)
            else:
                imagination_repr = self._masked_mean(
                    hidden_states, description_mask
                ).to(head_dtype)
            deterministic_direct = self.gated_training_stage in {
                "residual_only",
                "residual_relation",
                "relation_align",
                "relation_residual",
            }
            gated_outputs = self.gated_sentiment_head(
                visible_repr,
                imagination_repr,
                fusion_type=self.gated_fusion_type,
                deterministic_direct=deterministic_direct,
            )
            if self.gated_training_stage == "imagination_probe":
                # 探针的最终预测严格来自描述分支，不允许可见模态或 Direct 旁路。
                gated_outputs["final_pred"] = gated_outputs["imagination_pred"]
            elif self.gated_training_stage in {
                "score_bottleneck",
                "score_direct_control",
            }:
                final_pred, score_correction = (
                    self.gated_sentiment_head.fuse_sentiment_scores(
                        gated_outputs["direct_pred"],
                        gated_outputs["imagination_pred"],
                        direct_only=(
                            self.gated_training_stage == "score_direct_control"
                        ),
                    )
                )
                gated_outputs["final_pred"] = final_pred
                gated_outputs["residual"] = score_correction
                gated_outputs["gate"] = torch.ones_like(score_correction)
            if (
                self.training
                and (self.gated_lambda_cf > 0 or self.gated_lambda_align > 0)
                and imagination_repr.size(0) > 1
            ):
                # 默认保留旧的循环错配；极性 hard-negative 则选择批内标签距离
                # 最大的描述，使 gate 学到真正有情感冲突的样本级负例。
                if self.gated_negative_strategy == "opposite":
                    label_distance = torch.abs(
                        sentiment_labels[:, None] - sentiment_labels[None, :]
                    )
                    label_distance = label_distance.masked_fill(
                        torch.eye(
                            label_distance.size(0),
                            dtype=torch.bool,
                            device=label_distance.device,
                        ),
                        -1.0,
                    )
                    negative_indices = label_distance.argmax(dim=1)
                    negative_imagination_repr = imagination_repr.index_select(
                        0, negative_indices
                    )
                else:
                    negative_imagination_repr = torch.roll(
                        imagination_repr, shifts=1, dims=0
                    )
                # 错误想象应退回冻结 Direct，而不是学习另一个情感捷径。
                counterfactual_outputs = self.gated_sentiment_head(
                    visible_repr,
                    negative_imagination_repr,
                    fusion_type=self.gated_fusion_type,
                    deterministic_direct=deterministic_direct,
                )
                if self.gated_lambda_cf > 0:
                    counterfactual_correction = (
                        counterfactual_outputs["final_pred"]
                        - counterfactual_outputs["direct_pred"].detach()
                    )
                    if self.gated_cf_loss_type == "l1":
                        counterfactual_per_sample = torch.abs(
                            counterfactual_correction
                        )
                    else:
                        counterfactual_per_sample = F.smooth_l1_loss(
                            counterfactual_outputs["final_pred"],
                            counterfactual_outputs["direct_pred"].detach(),
                            reduction="none",
                        )
                    counterfactual_loss = self._reduce_sample_loss(
                        counterfactual_per_sample, reduction
                    )
                if self.gated_lambda_align > 0:
                    # 直接监督匹配 gate：正确配对为 1，批内错配为 0。
                    positive_alignment = F.binary_cross_entropy_with_logits(
                        gated_outputs["gate_logit"],
                        torch.ones_like(gated_outputs["gate_logit"]),
                        reduction="none",
                    )
                    negative_alignment = F.binary_cross_entropy_with_logits(
                        counterfactual_outputs["gate_logit"],
                        torch.zeros_like(counterfactual_outputs["gate_logit"]),
                        reduction="none",
                    )
                    alignment_loss = self._reduce_sample_loss(
                        0.5 * (positive_alignment + negative_alignment),
                        reduction,
                    )
            if self.gated_export_oracle_diagnostics and not self.training:
                # 共用同一次 teacher-forcing 隐状态，只打乱 GT 描述表示；
                # 用于区分生成质量瓶颈和融合头语义利用不足，不参与主指标。
                shuffled_imagination_repr = imagination_repr
                if imagination_repr.size(0) > 1:
                    shuffled_imagination_repr = torch.roll(
                        imagination_repr, shifts=1, dims=0
                    )
                oracle_shuffled_outputs = self.gated_sentiment_head(
                    visible_repr,
                    shuffled_imagination_repr,
                    fusion_type=self.gated_fusion_type,
                    deterministic_direct=deterministic_direct,
                )

            sentiment_per_sample = F.smooth_l1_loss(
                gated_outputs["final_pred"],
                sentiment_labels,
                reduction="none",
            )
            # 可见模态锚点也直接接受监督，避免 gate 学会完全绕过 Direct。
            consistency_per_sample = F.smooth_l1_loss(
                gated_outputs["direct_pred"],
                sentiment_labels,
                reduction="none",
            )

            description_targets = targets.masked_fill(~description_mask, -100)
            description_loss = self._compute_causal_lm_loss(
                outputs.logits, description_targets, reduction
            )
            sentiment_loss = self._reduce_sample_loss(
                sentiment_per_sample, reduction
            )
            consistency_loss = self._reduce_sample_loss(
                consistency_per_sample, reduction
            )
            total_loss = (
                self.gated_lambda_sent * sentiment_loss
                + self.gated_lambda_desc * description_loss
                + self.gated_lambda_cons * consistency_loss
            )
            if counterfactual_loss is not None:
                total_loss = (
                    total_loss
                    + self.gated_lambda_cf * counterfactual_loss
                )
            if alignment_loss is not None:
                total_loss = (
                    total_loss
                    + self.gated_lambda_align * alignment_loss
                )
            emos_pred = gated_outputs["final_pred"]



        #         # 在 return 之前
        # if self.training and use_rl:
        #     # 1. 计算极性一致性 Reward
        #     # 简单逻辑：如果 emos_pred < 0 且生成的文本中包含 "negative", "sad" 等词，reward 为正
        #     text_sentiment = self.get_text_sentiment(samples['gt_text']) # 伪代码
        #     pred_sentiment = torch.sign(emos_pred)
            
        #     reward = (text_sentiment == pred_sentiment).float()
            
        #     # 2. 计算 RL Loss (例如利用 Policy Gradient 调节 gen_loss)
        #     rl_loss = -torch.log(outputs.logits.softmax(dim=-1)) * reward.unsqueeze(-1)
        #     total_loss += 0.05 * rl_loss.mean()

        result = {
            "loss": total_loss,
            "gen_loss": gen_loss,
            #"emos_loss": emos_loss,
            #"itc_loss": itc_loss, 
            "emos_pred": emos_pred,        # 预测的浮点数值
            "sentiment": sentiment_labels, # 真实的浮点数值
        }
        if gated_outputs is not None:
            result.update(
                {
                    "direct_pred": gated_outputs["direct_pred"],
                    "gated_residual": gated_outputs["residual"],
                    "gated_weight": gated_outputs["gate"],
                    "sentiment_loss": sentiment_loss,
                    "description_loss": description_loss,
                    "consistency_loss": consistency_loss,
                }
            )
        if self.use_spi_sft_head:
            result.update(
                {
                    "sentiment_loss": sentiment_loss,
                    "description_loss": description_loss,
                    "prediction_source": "spi_description_head",
                }
            )
        if counterfactual_loss is not None:
            result["counterfactual_loss"] = counterfactual_loss
        if alignment_loss is not None:
            result["alignment_loss"] = alignment_loss
        if oracle_shuffled_outputs is not None:
            result["oracle_shuffled_pred"] = oracle_shuffled_outputs["final_pred"]
            # 同时导出正确/错配 GT 描述的 gate，直接验证关系门控是否学会配对。
            result["oracle_normal_gate"] = gated_outputs["gate"]
            result["oracle_shuffled_gate"] = oracle_shuffled_outputs["gate"]
        return result

    @torch.no_grad()
    def predict_spi_sentiment(self, samples, generated_descriptions):
        """重新编码模型生成的描述，并由 SPI 回归头输出连续分数。"""
        if not self.use_spi_sft_head:
            raise RuntimeError("SPI-SFT regression head is not enabled")

        descriptions = [
            str(text).strip() or "[No reliable missing-modality description]"
            for text in generated_descriptions
        ]
        inference_samples = dict(samples)
        inference_samples["answer"] = descriptions
        inference_samples["description_answer"] = descriptions

        (
            cond_embeds,
            cond_atts,
            regress_embeds,
            regress_atts,
            part_targets,
            feat_len,
        ) = self.preparing_embedding(inference_samples)
        inputs_embeds, attention_mask, input_lens = self.concat_emb_input_output(
            cond_embeds, cond_atts, regress_embeds, regress_atts
        )

        bos_offset = 0
        if self.llama_tokenizer.bos_token_id is not None:
            bos = torch.ones_like(part_targets[:, :1]) * self.llama_tokenizer.bos_token_id
            inputs_embeds = torch.cat([self.embed_tokens(bos), inputs_embeds], dim=1)
            attention_mask = torch.cat([cond_atts[:, :1], attention_mask], dim=1)
            bos_offset = 1

        pseudo_targets = torch.full(
            attention_mask.shape,
            -100,
            dtype=torch.long,
            device=attention_mask.device,
        )
        for index, target in enumerate(part_targets):
            start = int(input_lens[index]) + bos_offset
            pseudo_targets[index, start : start + len(target)] = target

        with self.maybe_autocast():
            outputs = self.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=None,
                output_hidden_states=True,
            )
        description_repr = self._spi_regression_repr(
            hidden_states=outputs.hidden_states[-1],
            targets=pseudo_targets,
            attention_mask=attention_mask,
            input_lens=input_lens,
            bos_offset=bos_offset,
            feat_len=feat_len,
            missing_mode=int(samples["missing_mode"][0]),
        )
        return {
            "final_pred": self._spi_score(description_repr),
            "generated_descriptions": descriptions,
        }

    @torch.no_grad()
    def predict_gated_sentiment(self, samples, generated_descriptions):
        """使用生成或外部描述计算情感分数，验证时绝不读取 GT 描述。"""
        if not self.use_gated_sentiment_head:
            raise RuntimeError("Gated sentiment head is not enabled")

        descriptions = [
            text.strip() or "[No reliable missing-modality description]"
            for text in generated_descriptions
        ]
        if self.gated_imagination_control in {
            "external",
            "global_shuffle",
            "opposite_shuffle",
        }:
            sample_ids = samples.get("sample_id")
            if sample_ids is None:
                raise KeyError("mapped imagination requires samples['sample_id']")
            descriptions = []
            for sample_id in sample_ids:
                sample_key = str(sample_id)
                if sample_key not in self.gated_external_descriptions:
                    raise KeyError(
                        f"No external description for sample_id={sample_key!r}"
                    )
                descriptions.append(
                    self.gated_external_descriptions[sample_key].strip()
                    or "[No reliable missing-modality description]"
                )
        inference_samples = dict(samples)
        inference_samples["answer"] = descriptions
        inference_samples["description_answer"] = descriptions

        (
            cond_embeds,
            cond_atts,
            regress_embeds,
            regress_atts,
            part_targets,
            _,
        ) = self.preparing_embedding(inference_samples)
        inputs_embeds, attention_mask, input_lens = self.concat_emb_input_output(
            cond_embeds, cond_atts, regress_embeds, regress_atts
        )

        bos_offset = 0
        if self.llama_tokenizer.bos_token_id is not None:
            bos = torch.ones_like(part_targets[:, :1]) * self.llama_tokenizer.bos_token_id
            bos_embeds = self.embed_tokens(bos)
            bos_atts = cond_atts[:, :1]
            inputs_embeds = torch.cat([bos_embeds, inputs_embeds], dim=1)
            attention_mask = torch.cat([bos_atts, attention_mask], dim=1)
            bos_offset = 1

        pseudo_targets = torch.full(
            attention_mask.shape,
            -100,
            dtype=torch.long,
            device=attention_mask.device,
        )
        for index, target in enumerate(part_targets):
            start = int(input_lens[index]) + bos_offset
            pseudo_targets[index, start : start + len(target)] = target

        with self.maybe_autocast():
            outputs = self.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=None,
                output_hidden_states=True,
            )

        condition_mask, description_mask = self._build_gated_masks(
            attention_mask=attention_mask,
            targets=pseudo_targets,
            input_lens=input_lens,
            bos_offset=bos_offset,
            description_answers=descriptions,
        )
        hidden_states = outputs.hidden_states[-1]
        head_dtype = next(self.gated_sentiment_head.parameters()).dtype
        visible_repr = self._masked_mean(hidden_states, condition_mask).to(head_dtype)
        if self.gated_separate_imagination_encoding:
            imagination_repr = self._encode_gated_descriptions_separately(
                descriptions
            ).to(head_dtype)
        else:
            imagination_repr = self._masked_mean(
                hidden_states, description_mask
            ).to(head_dtype)
        if self.gated_imagination_control == "zero":
            # 置零保留同一个残差头，只移除逐样本想象语义。
            imagination_repr = torch.zeros_like(imagination_repr)
        elif self.gated_imagination_control == "shuffle":
            # 在固定验证批次内循环错配想象表示，破坏样本级语义对应关系。
            # 最后一个不足两条样本的批次无法错配，因此保持原值并在论文中说明。
            if imagination_repr.size(0) > 1:
                imagination_repr = torch.roll(imagination_repr, shifts=1, dims=0)
        gated_outputs = self.gated_sentiment_head(
            visible_repr,
            imagination_repr,
            fusion_type=self.gated_fusion_type,
            deterministic_direct=True,
        )
        if self.gated_training_stage == "imagination_probe":
            gated_outputs["final_pred"] = gated_outputs["imagination_pred"]
        elif self.gated_training_stage in {"score_bottleneck", "score_direct_control"}:
            final_pred, score_correction = (
                self.gated_sentiment_head.fuse_sentiment_scores(
                    gated_outputs["direct_pred"],
                    gated_outputs["imagination_pred"],
                    direct_only=(self.gated_training_stage == "score_direct_control"),
                )
            )
            gated_outputs["final_pred"] = final_pred
            gated_outputs["residual"] = score_correction
            gated_outputs["gate"] = torch.ones_like(score_correction)
        gated_outputs["generated_descriptions"] = descriptions
        gated_outputs["imagination_control"] = self.gated_imagination_control
        return gated_outputs

    def _compute_causal_lm_loss(self, logits, labels, reduction="mean"):
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss(reduction="none")
        token_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1).to(shift_logits.device),
        ).view(shift_labels.size())

        valid_mask = shift_labels.ne(-100)
        sample_loss = token_loss.sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1)
        if reduction == "none":
            return sample_loss
        if reduction == "sum":
            return sample_loss.sum()
        return sample_loss.mean()

     

    #     with self.maybe_autocast():
    #         outputs = self.llama_model(
    #             inputs_embeds=inputs_embeds,
    #             attention_mask=attention_mask,
    #             return_dict=True,
    #             labels=targets,
    #             reduction=reduction,
    #             output_hidden_states=True,
    #             emotion = samples['emotion'],
    #         )
       


    # # ---------- generation loss ----------
    #     gen_loss = outputs.loss

    #     # ---------- semantic representation ----------
    #     hidden_states = outputs.hidden_states[-1]
    #     # ---------- use condition part representation ----------
    #     batch_size = hidden_states.size(0)

    #     index = torch.arange(batch_size, device=hidden_states.device)

    #     # # input_lens 表示 condition 部分长度  
    #     # semantic_repr = hidden_states[index, input_lens, :] #emotion = f(multimodal input)
    #     # semantic_repr = semantic_repr.to(self.emotion_head[0].weight.dtype)
        
    #     semantic_repr = hidden_states[:, -1, :].to(self.emotion_head[0].weight.dtype) 

    #     # ---------- emotion prediction ----------
    #     emos_logits = self.emotion_head(semantic_repr)

    #     emotion_labels = samples["emotion"].long().to(self.device)

    #     emos_loss = self.CEloss(emos_logits, emotion_labels)

    #     emos_pred = torch.argmax(emos_logits, dim=1) #找出最大值的位置索引

    #     # ---------- joint loss ----------

    #     lambda_emotion = self.lambda_emo
    #     lambda_generation = self.lambda_gen

    #     #total_loss = lambda_generation * gen_loss + lambda_emotion * emos_loss
    #     total_loss= gen_loss

    #     return {
    #         "loss": total_loss,
    #         "gen_loss": gen_loss,
    #         "emos_loss": emos_loss,
    #         "emos_pred": emos_pred,
    #         "emotion": emotion_labels,#原始情感id
    #         "emotion_name": samples["emotion_name"]
    #     }
    #     # import pdb
    #     # pdb.set_trace()
  
    #     # feature_list = []
    #     # with self.maybe_autocast():
    #     #     video_features = torch.squeeze(samples['video_features'])
    #     #     video_list = torch.chunk(video_features, chunks=3, dim=0)

    #     #     feature_list.append(video_features[0].unsqueeze(dim=0).requires_grad_())
    #     #     feature_list.append(video_features[1].unsqueeze(dim=0).requires_grad_())
    #     #     feature_list.append(video_features[2].unsqueeze(dim=0).requires_grad_())

    #     #     # last
    #     #     feature_list.append(outputs.hidden_states[-1][:, 6, :].requires_grad_())
    #     #     feature_list.append(outputs.hidden_states[-1][:, 7, :].requires_grad_())
    #     #     feature_list.append(outputs.hidden_states[-1][:, 8, :].requires_grad_())
    #     #     feature_list.append(outputs.hidden_states[-1][:, 9, :].requires_grad_())

    #     #     emos_pred = self.attention(feature_list) 
    #     #     emos_loss = self.CEloss(emos_pred, samples['emotion'])



    def embed_tokens(self, token_ids):
        if hasattr(self.llama_model.base_model, 'model'): ## lora wrapped model
            embeds = self.llama_model.base_model.model.model.embed_tokens(token_ids)
        else:
            embeds = self.llama_model.base_model.embed_tokens(token_ids)
        return embeds

    @torch.no_grad()
    def generate(
        self,
        images,
        video_features,
        texts,
        num_beams=1,
        max_new_tokens=20,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1,
        length_penalty=1,
        temperature=1,
        do_sample=False,
        stop_words_ids=[2],
    ):
        '''
            function for generate test use
        '''

        stopping_criteria = StoppingCriteriaList([StoppingCriteriaSub(
            stops=[torch.tensor([i]).to(self.device) for i in stop_words_ids])])

        # img_embeds, atts_img = self.encode_img(images.to(self.device))
        img_embeds, atts_img = self.encode_img(images.to(self.device), video_features.to(self.device))

        image_lists = [[image_emb[None]] for image_emb in img_embeds]

        batch_embs = [self.get_context_emb(text, img_list) for text, img_list in zip(texts, image_lists)]

        batch_size = len(batch_embs)
        max_len = max([emb.shape[1] for emb in batch_embs])
        emb_dim = batch_embs[0].shape[2]
        dtype = batch_embs[0].dtype
        device = batch_embs[0].device

        embs = torch.zeros([batch_size, max_len, emb_dim], dtype=dtype, device=device)
        attn_mask = torch.zeros([batch_size, max_len], dtype=torch.int, device=device)
        for i, emb in enumerate(batch_embs):
            emb_len = emb.shape[1]
            embs[i, -emb_len:] = emb[0]
            attn_mask[i, -emb_len:] = 1

        with self.maybe_autocast():
            outputs = self.llama_model.generate(
                inputs_embeds=embs,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                temperature=temperature,
                do_sample=do_sample,
                min_length=min_length,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                # stopping_criteria=stopping_criteria,
            )

        # with self.maybe_autocast():
        #     outputs = self.llama_model.generate(
        #         inputs_embeds=embs,
        #         attention_mask=attn_mask,
        #         max_new_tokens=max_new_tokens,
        #         num_beams=num_beams,
        #         do_sample=do_sample,
        #         # stopping_criteria=stopping_criteria,
        #     )
        answers = []
        for output_token in outputs:
            if output_token[0] == 0:
                output_token = output_token[1:]
            output_texts = self.llama_tokenizer.decode(output_token, skip_special_tokens=True)
            output_texts = output_texts.split('</s>')[0]  # remove the stop sign </s>
            output_texts = output_texts.replace("<s>", "")
            output_texts = output_texts.split(r'[/INST]')[-1].strip()
            answers.append(output_texts)

        return answers



    @torch.no_grad()
    def generate_from_samples(
        self,
        samples,
        num_beams=1,
        max_new_tokens=100,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1.0,
        length_penalty=1.0,
        temperature=1.0,
        do_sample=False,
        stop_words_ids=None, 
        assistant_prefixes=None,
    ):
        """
        Generate missing-modality semantic imagination text.
        This function is aligned with training structure:
            [BOS] + cond → generate
        """

        # 1️⃣ 构造 condition embedding
        cond_embeds, cond_atts, _, _, _, _ = self.preparing_embedding(samples)

        bsz = cond_embeds.size(0)

        if self.llama_tokenizer.bos_token_id is not None:
            bos = torch.full(
                (bsz, 1),
                self.llama_tokenizer.bos_token_id,
                device=cond_embeds.device,
                dtype=torch.long,
            )
            bos_embeds = self.embed_tokens(bos)
            bos_atts = torch.ones((bsz, 1), dtype=cond_atts.dtype, device=self.device)
            inputs_embeds = torch.cat([bos_embeds, cond_embeds], dim=1)
            attention_mask = torch.cat([bos_atts, cond_atts], dim=1)
        else:
            inputs_embeds = cond_embeds
            attention_mask = cond_atts

        if assistant_prefixes is not None:
            if len(assistant_prefixes) != bsz:
                raise ValueError("assistant_prefixes batch size mismatch")
            # 前缀是协议中的固定字段或模型自己的第一轮描述，
            # 不包含任何真实描述/真实标签。它只约束生成格式。
            old_padding_side = self.llama_tokenizer.padding_side
            self.llama_tokenizer.padding_side = "left"
            try:
                prefix_tokens = self.llama_tokenizer(
                    list(assistant_prefixes),
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(inputs_embeds.device)
            finally:
                self.llama_tokenizer.padding_side = old_padding_side
            prefix_embeds = self.embed_tokens(prefix_tokens.input_ids)
            inputs_embeds = torch.cat([inputs_embeds, prefix_embeds], dim=1)
            attention_mask = torch.cat(
                [attention_mask, prefix_tokens.attention_mask.to(attention_mask.dtype)],
                dim=1,
            )




        # # 5️⃣ 调用 HF generate
        # with self.maybe_autocast():
        #     outputs = self.llama_model.generate(
        #         inputs_embeds=inputs_embeds,
        #         attention_mask=attention_mask,
        #         max_new_tokens=max_new_tokens,
        #         min_length=min_length,
        #         num_beams=num_beams,
        #         do_sample=do_sample,
        #         top_p=top_p if do_sample else None,
        #         temperature=temperature if do_sample else None,
        #         repetition_penalty=repetition_penalty,
        #         length_penalty=length_penalty,
        #         use_cache=True,
        #         #stopping_criteria=stopping_criteria,
        #         eos_token_id=self.llama_tokenizer.eos_token_id,
        #         pad_token_id=self.llama_tokenizer.pad_token_id,
        #     )


        # 5️⃣ 调用 HF generate
        with self.maybe_autocast():
            try:
                from unsloth import FastLanguageModel
                FastLanguageModel.for_inference(self.llama_model)
            except Exception:
                pass

            # 动态获取停止词 ID 列表
            stop_ids = [self.llama_tokenizer.eos_token_id]
            
            # 针对 Qwen 等模型，添加额外的停止标记（如果存在）
            # 这样可以防止模型在生成完答案后继续复读
            extra_stop_tokens = ["<|im_end|>", "<|endoftext|>"]
            for token in extra_stop_tokens:
                token_id = self.llama_tokenizer.convert_tokens_to_ids(token)
                if token_id is not None and token_id != self.llama_tokenizer.unk_token_id:
                    stop_ids.append(token_id)

            outputs = self.llama_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                min_length=min_length,
                num_beams=num_beams,
                do_sample=do_sample,
                top_p=top_p if do_sample else None,
                temperature=temperature if do_sample else None,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=4,
                length_penalty=length_penalty,
                use_cache=True,
                # 统一使用动态获取的停止词列表
                eos_token_id=stop_ids, 
                pad_token_id=self.llama_tokenizer.pad_token_id,
            )
        # 6️⃣ 解码
        answers = []
        
        for output_token in outputs:
        
            text = self.llama_tokenizer.decode(
                output_token,
                skip_special_tokens=True
            )

            answers.append(self.clean_generated_text(text))

        return answers




    @torch.no_grad()
    def multi_select(self, images, texts, answers, num_cand=None):
        all_losses = []
        for answer in answers:
            choice_samples = {
                'image': images,
                'instruction_input': texts,
                'answer': answer
            }
            loss = self.forward(choice_samples, reduction='none')['loss'].reshape(-1, 1)
            all_losses.append(loss)
            torch.cuda.empty_cache()
        all_losses = torch.cat(all_losses, dim=-1)
        if num_cand is not None:
            for i in range(all_losses.shape[0]):
                all_losses[i, num_cand[i]:] = 9999
        output_class_ranks = torch.argsort(all_losses, dim=-1)
        return output_class_ranks.tolist()
