import logging
import random

import torch
from torch.cuda.amp import autocast as autocast
import torch.nn as nn

from minigpt4.common.registry import registry
from minigpt4.models.base_model import disabled_train
from minigpt4.models.minigpt_base import MiniGPTBase


@registry.register_model("minigpt_v2")
class MiniGPTv2(MiniGPTBase):
    """
    MiniGPT-v2 model
    """

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain": "configs/models/minigpt_v2.yaml",
    }

    def __init__(
            self,
            vit_model="eva_clip_g",
            img_size=448,
            drop_path_rate=0,
            use_grad_checkpoint=False,
            vit_precision="fp16",
            freeze_vit=True,
            llama_model="",
            prompt_template='[INST] {} [/INST]',
            max_txt_len=300,
            end_sym='\n',
            lora_r=64,
            lora_target_modules=["q_proj", "v_proj"],
            lora_alpha=16,
            lora_dropout=0.05,
            chat_template=False,
            use_grad_checkpoint_llm=False,
            max_context_len=3800,
            low_resource=False,  # use 8 bit and put vit in cpu
            device_8bit=0,  # the device of 8bit model should be set when loading and cannot be changed anymore.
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
        # lora_target_modules = ["q_proj", "v_proj"]
        # lora_r=128
        super().__init__(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            llama_model=llama_model,
            max_txt_len=max_txt_len,
            max_context_len=max_context_len,
            end_sym=end_sym,
            prompt_template=prompt_template,
            low_resource=low_resource,
            device_8bit=device_8bit,
            lora_r=lora_r,
            lora_target_modules=lora_target_modules,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            use_spi_sft_head=use_spi_sft_head,
            spi_head_hidden_dim=spi_head_hidden_dim,
            spi_head_dropout=spi_head_dropout,
            spi_lambda_reg=spi_lambda_reg,
            spi_score_bound=spi_score_bound,
            spi_use_observed_fusion=spi_use_observed_fusion,
            use_temporal_resampler=use_temporal_resampler,
            temporal_num_tokens=temporal_num_tokens,
            temporal_num_heads=temporal_num_heads,
            temporal_dropout=temporal_dropout,
            temporal_missing_ratio=temporal_missing_ratio,
            temporal_missing_modalities=temporal_missing_modalities,
            temporal_missing_span_count=temporal_missing_span_count,
            use_gated_sentiment_head=use_gated_sentiment_head,
            gated_hidden_dim=gated_hidden_dim,
            gated_dropout=gated_dropout,
            gated_training_stage=gated_training_stage,
            gated_lambda_sent=gated_lambda_sent,
            gated_lambda_desc=gated_lambda_desc,
            gated_lambda_cons=gated_lambda_cons,
            gated_lambda_cf=gated_lambda_cf,
            gated_lambda_align=gated_lambda_align,
            gated_cf_loss_type=gated_cf_loss_type,
            gated_fusion_type=gated_fusion_type,
            gated_relation_residual_form=gated_relation_residual_form,
            gated_imagination_control=gated_imagination_control,
            gated_external_description_path=gated_external_description_path,
            gated_export_oracle_diagnostics=gated_export_oracle_diagnostics,
            gated_separate_imagination_encoding=(
                gated_separate_imagination_encoding
            ),
            gated_negative_strategy=gated_negative_strategy,
            classification_emotion_token_weight=(
                classification_emotion_token_weight
            ),
        )

        #img_f_dim = self.visual_encoder.num_features * 4
        img_f_dim = 0
        self.llama_proj = nn.Linear(
            img_f_dim, self.llama_model.config.hidden_size
        )
        
        self.feats_llama_proj1 = nn.Linear(
            1024, self.llama_model.config.hidden_size
        )
        self.feats_llama_proj2 = nn.Linear(
            1024, self.llama_model.config.hidden_size
        )
        self.feats_llama_proj3 = nn.Linear(
            1024, self.llama_model.config.hidden_size
        )
        
        self.cls_tk_llama_proj = nn.Linear(
            1408, self.llama_model.config.hidden_size
        )

        self.chat_template = chat_template

        # MiniGPT-v2 在基类之后还会创建投影层，因此需在所有模块创建完毕后
        # 再执行一次阶段冻结，保证 residual-only 不会遗漏任何可训练参数。
        self.configure_gated_trainable_parameters()
        # SPI-SFT 同样在子类模块全部建立后执行精确参数白名单，防止历史
        # Emotion-LLaMA 投影层被优化器误收录但实际不参与本实验前向。
        self.configure_spi_trainable_parameters()

        if use_grad_checkpoint_llm:
            self.llama_model.gradient_checkpointing_enable()

    def encode_img(self, image, video_features):
        # device = 'cuda:0'
        device = image.device
        if len(image.shape) > 4:
            image = image.reshape(-1, *image.shape[-3:])
        with self.maybe_autocast():
            image_feats = self.visual_encoder(image)    # [1, 1025, 1408]
            image_embeds = self.ln_vision(image_feats).to(device)   # [1, 1025, 1408]
            image_cls_tk = image_embeds[:, :1, :]       # [1, 1, 1408]
            cls_tk_feats = self.cls_tk_llama_proj(image_cls_tk)    # [1, 1, 4096]
            image_embeds = image_embeds[:, 1:, :]       # [1, 1024, 1408]
            bs, pn, hs = image_embeds.shape             
            image_embeds = image_embeds.view(bs, int(pn / 4), int(hs * 4))  # [1, 256, 5632]
            image_inputs_llama = self.llama_proj(image_embeds)    # [1, 256, 4096]
            video_features = video_features.to(device)   # [1, 3, 1024]
            video_features_split = torch.split(video_features, 1, dim=1)
            output1 = self.feats_llama_proj1(video_features_split[0].squeeze(1))
            output2 = self.feats_llama_proj2(video_features_split[1].squeeze(1))
            output3 = self.feats_llama_proj3(video_features_split[2].squeeze(1))      
            video_feats = torch.stack([output1, output2, output3], dim=1)
            inputs_llama = torch.cat((image_inputs_llama, video_feats, cls_tk_feats), dim=1) # cls_tk_feats
            # inputs_llama = torch.cat((image_inputs_llama, video_feats), dim=1)

            atts_llama = torch.ones(inputs_llama.size()[:-1], dtype=torch.long).to(image.device)    
        return inputs_llama, atts_llama

    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        img_size = cfg.get("image_size")
        llama_model = cfg.get("llama_model")

        drop_path_rate = cfg.get("drop_path_rate", 0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_vit = cfg.get("freeze_vit", True)
        low_resource = cfg.get("low_resource", False)

        prompt_template = cfg.get("prompt_template", '[INST] {} [/INST]')
        max_txt_len = cfg.get("max_txt_len", 300)
        end_sym = cfg.get("end_sym", '\n')

        lora_r = cfg.get("lora_r", 64)
        lora_alpha = cfg.get("lora_alpha", 16)
        chat_template = cfg.get("chat_template", False)

        use_grad_checkpoint_llm = cfg.get("use_grad_checkpoint_llm", False)
        max_context_len = cfg.get("max_context_len", 3800)
        # SPI-SFT 描述瓶颈回归头默认关闭，避免改变所有历史配置。
        use_spi_sft_head = cfg.get("use_spi_sft_head", False)
        spi_head_hidden_dim = cfg.get("spi_head_hidden_dim", 256)
        spi_head_dropout = cfg.get("spi_head_dropout", 0.1)
        spi_lambda_reg = cfg.get("spi_lambda_reg", 1.0)
        spi_score_bound = cfg.get("spi_score_bound", 3.0)
        spi_use_observed_fusion = cfg.get("spi_use_observed_fusion", False)
        use_temporal_resampler = cfg.get("use_temporal_resampler", False)
        temporal_num_tokens = cfg.get("temporal_num_tokens", 4)
        temporal_num_heads = cfg.get("temporal_num_heads", 8)
        temporal_dropout = cfg.get("temporal_dropout", 0.1)
        temporal_missing_ratio = cfg.get("temporal_missing_ratio", 0.0)
        temporal_missing_modalities = cfg.get("temporal_missing_modalities", "")
        temporal_missing_span_count = cfg.get("temporal_missing_span_count", 4)
        # gated residual 默认关闭，只有 V2 专用 YAML 才会显式启用。
        use_gated_sentiment_head = cfg.get("use_gated_sentiment_head", False)
        gated_hidden_dim = cfg.get("gated_hidden_dim", 256)
        gated_dropout = cfg.get("gated_dropout", 0.1)
        gated_training_stage = cfg.get("gated_training_stage", "joint")
        gated_lambda_sent = cfg.get("gated_lambda_sent", 1.0)
        gated_lambda_desc = cfg.get("gated_lambda_desc", 0.2)
        gated_lambda_cons = cfg.get("gated_lambda_cons", 0.2)
        gated_lambda_cf = cfg.get("gated_lambda_cf", 0.0)
        gated_lambda_align = cfg.get("gated_lambda_align", 0.0)
        gated_cf_loss_type = cfg.get("gated_cf_loss_type", "smooth_l1")
        gated_fusion_type = cfg.get("gated_fusion_type", "concat")
        gated_relation_residual_form = cfg.get(
            "gated_relation_residual_form", "absolute"
        )
        gated_imagination_control = cfg.get(
            "gated_imagination_control", "normal"
        )
        gated_external_description_path = cfg.get(
            "gated_external_description_path", ""
        )
        gated_export_oracle_diagnostics = cfg.get(
            "gated_export_oracle_diagnostics", False
        )
        gated_separate_imagination_encoding = cfg.get(
            "gated_separate_imagination_encoding", False
        )
        gated_negative_strategy = cfg.get("gated_negative_strategy", "roll")
        classification_emotion_token_weight = cfg.get(
            "classification_emotion_token_weight", 1.0
        )

        model = cls(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            llama_model=llama_model,
            prompt_template=prompt_template,
            max_txt_len=max_txt_len,
            low_resource=low_resource,
            end_sym=end_sym,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            chat_template=chat_template,
            use_grad_checkpoint_llm=use_grad_checkpoint_llm,
            max_context_len=max_context_len,
            use_spi_sft_head=use_spi_sft_head,
            spi_head_hidden_dim=spi_head_hidden_dim,
            spi_head_dropout=spi_head_dropout,
            spi_lambda_reg=spi_lambda_reg,
            spi_score_bound=spi_score_bound,
            spi_use_observed_fusion=spi_use_observed_fusion,
            use_temporal_resampler=use_temporal_resampler,
            temporal_num_tokens=temporal_num_tokens,
            temporal_num_heads=temporal_num_heads,
            temporal_dropout=temporal_dropout,
            temporal_missing_ratio=temporal_missing_ratio,
            temporal_missing_modalities=temporal_missing_modalities,
            temporal_missing_span_count=temporal_missing_span_count,
            use_gated_sentiment_head=use_gated_sentiment_head,
            gated_hidden_dim=gated_hidden_dim,
            gated_dropout=gated_dropout,
            gated_training_stage=gated_training_stage,
            gated_lambda_sent=gated_lambda_sent,
            gated_lambda_desc=gated_lambda_desc,
            gated_lambda_cons=gated_lambda_cons,
            gated_lambda_cf=gated_lambda_cf,
            gated_lambda_align=gated_lambda_align,
            gated_cf_loss_type=gated_cf_loss_type,
            gated_fusion_type=gated_fusion_type,
            gated_relation_residual_form=gated_relation_residual_form,
            gated_imagination_control=gated_imagination_control,
            gated_external_description_path=gated_external_description_path,
            gated_export_oracle_diagnostics=gated_export_oracle_diagnostics,
            gated_separate_imagination_encoding=(
                gated_separate_imagination_encoding
            ),
            gated_negative_strategy=gated_negative_strategy,
            classification_emotion_token_weight=(
                classification_emotion_token_weight
            ),
        )

        # 分阶段 checkpoint 只保存当阶段可训练参数。依次恢复 Direct、关系门控，
        # 最后再加载情感残差，保证三阶段参数都能在训练和评测时完整复原。
        checkpoint_chain = (
            ("Base", cfg.get("base_ckpt", "")),
            ("Relation", cfg.get("relation_ckpt", "")),
            ("Minigpt-4-LLM", cfg.get("ckpt", "")),
        )
        for checkpoint_name, ckpt_path in checkpoint_chain:
            if not ckpt_path:
                continue
            print("Load {} Checkpoint: {}".format(checkpoint_name, ckpt_path))
            ckpt = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(ckpt["model"], strict=False)

        probe_init_seed = cfg.get("gated_probe_init_seed", None)
        if (
            gated_training_stage == "imagination_probe"
            and probe_init_seed is not None
        ):
            # 必须在 checkpoint 链加载之后重置：这样既不会改动 Qwen/LoRA、
            # 模态投影或 Direct 锚点，也不会被上游 checkpoint 的同名键覆盖。
            model.reset_imagination_probe_parameters(int(probe_init_seed))
            print(
                "Reset imagination probe parameters with seed: {}".format(
                    int(probe_init_seed)
                )
            )

        return model
