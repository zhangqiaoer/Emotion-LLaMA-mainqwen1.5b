"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import os
import logging
import contextlib

from omegaconf import OmegaConf
import numpy as np
import torch
import torch.nn as nn
from transformers import LlamaTokenizer



from minigpt4.common.dist_utils import download_cached_file
from minigpt4.common.utils import get_abs_path, is_url
from minigpt4.models.eva_vit import create_eva_vit_g



class BaseModel(nn.Module):
    """Base class for models."""

    def __init__(self):
        super().__init__()

    @property
    def device(self):
        return list(self.parameters())[-1].device

    def load_checkpoint(self, url_or_filename):
        """
        Load from a finetuned checkpoint.

        This should expect no mismatch in the model keys and the checkpoint keys.
        """

        if is_url(url_or_filename):
            cached_file = download_cached_file(
                url_or_filename, check_hash=False, progress=True
            )
            checkpoint = torch.load(cached_file, map_location="cpu")
        elif os.path.isfile(url_or_filename):
            checkpoint = torch.load(url_or_filename, map_location="cpu")
        else:
            raise RuntimeError("checkpoint url or path is invalid")

        if "model" in checkpoint.keys():
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint

        msg = self.load_state_dict(state_dict, strict=False)

        logging.info("Missing keys {}".format(msg.missing_keys))
        logging.info("load checkpoint from %s" % url_or_filename)

        return msg

    @classmethod
    def from_pretrained(cls, model_type):
        """
        Build a pretrained model from default configuration file, specified by model_type.

        Args:
            - model_type (str): model type, specifying architecture and checkpoints.

        Returns:
            - model (nn.Module): pretrained or finetuned model, depending on the configuration.
        """
        model_cfg = OmegaConf.load(cls.default_config_path(model_type)).model
        model = cls.from_config(model_cfg)

        return model

    @classmethod
    def default_config_path(cls, model_type):
        assert (
            model_type in cls.PRETRAINED_MODEL_CONFIG_DICT
        ), "Unknown model type {}".format(model_type)
        return get_abs_path(cls.PRETRAINED_MODEL_CONFIG_DICT[model_type])

    def load_checkpoint_from_config(self, cfg, **kwargs):
        """
        Load checkpoint as specified in the config file.

        If load_finetuned is True, load the finetuned model; otherwise, load the pretrained model.
        When loading the pretrained model, each task-specific architecture may define their
        own load_from_pretrained() method.
        """
        load_finetuned = cfg.get("load_finetuned", True)
        if load_finetuned:
            finetune_path = cfg.get("finetuned", None)
            assert (
                finetune_path is not None
            ), "Found load_finetuned is True, but finetune_path is None."
            self.load_checkpoint(url_or_filename=finetune_path)
        else:
            # load pre-trained weights
            pretrain_path = cfg.get("pretrained", None)
            assert "Found load_finetuned is False, but pretrain_path is None."
            self.load_from_pretrained(url_or_filename=pretrain_path, **kwargs)

    def before_evaluation(self, **kwargs):
        pass

    def show_n_params(self, return_str=True):
        tot = 0
        for p in self.parameters():
            w = 1
            for x in p.shape:
                w *= x
            tot += w
        if return_str:
            if tot >= 1e6:
                return "{:.1f}M".format(tot / 1e6)
            else:
                return "{:.1f}K".format(tot / 1e3)
        else:
            return tot

    def maybe_autocast(self, dtype=None):
        # if on cpu, don't use autocast
        # if on gpu, use autocast with dtype if provided, otherwise infer a stable dtype
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            if dtype is None:
                dtype = torch.float16
                for param in self.parameters():
                    if param.is_floating_point() and param.dtype in (torch.float16, torch.bfloat16):
                        dtype = param.dtype
                        break
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                dtype = torch.float16
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    @classmethod
    def init_vision_encoder(
        cls, model_name, img_size, drop_path_rate, use_grad_checkpoint, precision, freeze
    ):
        logging.info('Loading VIT')

        assert model_name == "eva_clip_g", "vit model must be eva_clip_g for current version of MiniGPT-4"
        if not freeze:
            precision = "fp32"  # fp16 is not for training

        visual_encoder = create_eva_vit_g(
            img_size, drop_path_rate, use_grad_checkpoint, precision
        )

        ln_vision = LayerNorm(visual_encoder.num_features)

        if freeze:
            for name, param in visual_encoder.named_parameters():
                param.requires_grad = False
            visual_encoder = visual_encoder.eval()
            visual_encoder.train = disabled_train
            for name, param in ln_vision.named_parameters():
                param.requires_grad = False
            ln_vision = ln_vision.eval()
            ln_vision.train = disabled_train
            logging.info("freeze vision encoder")

        logging.info('Loading VIT Done')
        return visual_encoder, ln_vision

    def init_llm(cls, model_path, low_resource=False, low_res_device=0, lora_r=0,
                  lora_target_modules=["q_proj", "k_proj"], **lora_kargs):
        logging.info('Loading LLM from %s', model_path)

        model_name = model_path.lower()
        is_qwen = "qwen" in model_name

        if is_qwen:
            from unsloth import FastLanguageModel

            model_dtype = torch.bfloat16
            if not torch.cuda.is_available():
                model_dtype = torch.float32
            elif not torch.cuda.is_bf16_supported():
                logging.warning("CUDA bf16 unsupported, falling back to fp16 for %s", model_path)
                model_dtype = torch.float16

            llama_model, llama_tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_path,
                max_seq_length=cls._infer_max_seq_length(lora_kargs),
                dtype=model_dtype,
                load_in_4bit=low_resource,
                device_map={'': low_res_device} if low_resource else None,
                # 服务器使用本地权重时禁止额外访问 Hugging Face。
                # 否则 Unsloth 的统计请求可能在网络受限环境等待 120 秒后失败。
                local_files_only=os.path.isdir(model_path),
            )

            if lora_r > 0:
                llama_model = FastLanguageModel.get_peft_model(
                    llama_model,
                    r=lora_r,
                    target_modules=lora_target_modules,
                    lora_alpha=lora_kargs.get("lora_alpha", 16),
                    lora_dropout=lora_kargs.get("lora_dropout", 0),
                    bias="none",
                    use_gradient_checkpointing="unsloth",
                    random_state=42,
                )
                llama_model.print_trainable_parameters()
            else:
                for param in llama_model.parameters():
                    param.requires_grad = False

            cls._set_unsloth_single_device_layers(llama_model)
        else:
            from minigpt4.models.modeling_llama import LlamaForCausalLM

            llama_tokenizer = LlamaTokenizer.from_pretrained(model_path, use_fast=False)
            llama_model = LlamaForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16)

            if lora_r > 0:
                from peft import LoraConfig, get_peft_model
                try:
                    from peft import prepare_model_for_kbit_training as prepare_model_for_int8_training
                except ImportError:
                    from peft import prepare_model_for_int8_training

                llama_model = prepare_model_for_int8_training(llama_model)
                loraconfig = LoraConfig(
                    r=lora_r,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=lora_target_modules,
                    **lora_kargs
                )
                logging.info("loraconfig: %s", loraconfig)
                llama_model = get_peft_model(llama_model, loraconfig)
                llama_model.print_trainable_parameters()
            else:
                for param in llama_model.parameters():
                    param.requires_grad = False

        if llama_tokenizer.pad_token is None:
            llama_tokenizer.pad_token = llama_tokenizer.eos_token

        llama_model._supports_minigpt_loss_reduction = False
        logging.info('Loading LLM Done')
        return llama_model, llama_tokenizer

    @staticmethod
    def _infer_max_seq_length(lora_kargs):
        return int(lora_kargs.get("max_seq_length", 2048))

    @staticmethod
    def _set_unsloth_single_device_layers(model):
        base_model = getattr(model, "base_model", model)
        inner_model = getattr(base_model, "model", base_model)
        layers = getattr(getattr(inner_model, "model", inner_model), "layers", None)
        if layers is None:
            return
        for layer in layers:
            if getattr(layer, "_per_layer_device_index", None) is None:
                layer._per_layer_device_index = 0



    def load_from_pretrained(self, url_or_filename):
        if is_url(url_or_filename):
            cached_file = download_cached_file(
                url_or_filename, check_hash=False, progress=True
            )
            checkpoint = torch.load(cached_file, map_location="cpu")
        elif os.path.isfile(url_or_filename):
            checkpoint = torch.load(url_or_filename, map_location="cpu")
        else:
            raise RuntimeError("checkpoint url or path is invalid")

        state_dict = checkpoint["model"]

        msg = self.load_state_dict(state_dict, strict=False)

        # logging.info("Missing keys {}".format(msg.missing_keys))
        logging.info("load checkpoint from %s" % url_or_filename)

        return msg


def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)
