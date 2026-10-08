"""Qwen3.5 MOSI 描述+三分类：只优化语言 CE，无回归头。"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from minigpt4.datasets.datasets.mosi import MOSIImaginationDataset
from minigpt4.models.minigpt_base import TemporalResampler


def category(score):
    # MOSI 原始连续标签按零点映射，不人为扩大 neutral 区间。
    return 'Positive' if score > 0 else 'Negative' if score < 0 else 'Neutral'


class Classifier(nn.Module):
    def __init__(self, path, variant='description', class_weight=3.):
        super().__init__()
        self.variant = variant
        self.class_weight = class_weight
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        complete = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, torch_dtype=torch.float32, local_files_only=True,
        )
        # 保留官方语言主干与 LM head，外置音视频表示走现有 soft-token 接口。
        from transformers import Qwen3_5ForCausalLM
        language = Qwen3_5ForCausalLM(complete.config.text_config)
        language.model = complete.model.language_model
        language.lm_head = complete.lm_head
        del complete
        language.config.use_cache = False
        self.llm = get_peft_model(language, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM',
        ))
        self.llm.gradient_checkpointing_enable()
        self.llm.enable_input_require_grads()
        dim = language.config.hidden_size
        self.audio = TemporalResampler(1024, dim, 4, 8, 0.1)
        self.vision = TemporalResampler(1024, dim, 4, 8, 0.1)
        self.missing = nn.Parameter(torch.randn(2, 4, dim) * 0.02)

    def inputs(self, batch, training):
        device = self.missing.device
        mode = int(batch['missing_mode'][0])
        visible_audio = mode in (0, 1, 3, 5)
        visible_vision = mode in (0, 1, 2, 4)
        size = len(batch['answer'])
        audio = self.audio(batch['audio_feature'].to(device), batch['audio_attn_mask'].to(device)) if visible_audio else self.missing[0][None].expand(size, -1, -1)
        vision = self.vision(batch['vision_feature'].to(device), batch['vision_attn_mask'].to(device)) if visible_vision else self.missing[1][None].expand(size, -1, -1)
        sequences, labels = [], []
        for i, instruction in enumerate(batch['instruction_input']):
            if self.variant == 'direct':
                # 仅替换任务指令，严格保留原始输入和 soft-token 位置。
                observed = instruction.split('### INPUTS:', 1)[1].split('### OUTPUT:', 1)[0]
                instruction = ('Predict sentiment from the observed modalities. '
                    'Output only [Sentiment]: Negative, Neutral, or Positive.\n'
                    '### INPUTS:' + observed + '\n### OUTPUT:')
            # 同步修改字段白名单，避免旧指令禁止新增分类字段。
            instruction = re.sub(r'(Output only these fields in this exact order: [^\n]*)(\.\n)', r'\1, [Sentiment]\2', instruction)
            if self.variant != 'direct':
                instruction += '\nAfter the description, output exactly one final field: [Sentiment]: Negative, Neutral, or Positive. Do not output a numerical score.'
            # 新Prompt独立实验：保留特征追加位置与GT描述语义，不改变旧路线。
            available={'Text':True,'Audio':visible_audio,'Vision':visible_vision}
            definitions={'Audio':'Infer possible vocal characteristics, including pitch, loudness, voice quality, speech rhythm, and pauses.', 'Vision':'Infer possible facial actions and expressive behaviors, including eyebrow, eye, mouth, and facial muscle movements.'}
            names={'Audio':'Audio','Vision':'Visual'}
            missing=[m for m in ['Audio','Vision'] if not available[m]]
            direct=self.variant=='direct'
            system=('You are an expert in multimodal sentiment reasoning under incomplete multimodal observations. When analyzing sentiment, you consider not only the available linguistic, vocal, and facial evidence, but also the plausible semantic characteristics of modalities that are missing.\nYour task is to infer missing-modality semantic evidence from the observed modalities when any modality is absent, and then predict the speaker\'s overall sentiment.\nCRITICAL RULES FOR IMAGINATION:\n1. Generate descriptions ONLY for modalities marked as Missing. DO NOT generate descriptions for Available modalities.\n2. Treat imagined characteristics as hypotheses rather than directly observed facts. Avoid unsupported precise details.\n3. DO NOT mention explicit emotion words or sentiment predictions within the intermediate descriptions.')
            if direct:
                system='You are an expert in multimodal sentiment reasoning under incomplete multimodal observations. Predict sentiment using only observed evidence. Do not generate descriptions.'
            status='\n'.join(f'{m}: '+('Available' if available[m] else 'Missing') for m in available)
            tasks='\n'.join('- '+definitions[m] for m in missing) if not direct else 'Predict sentiment directly without generating imagination.'
            schema='\n'.join(f'Imagined {names[m]} Description: <1 concise sentence>' for m in missing) if not direct else ''
            instruction=f'[Modality Availability]\n{status}\n\n[Observed Inputs]\nCurrent Utterance: {batch["raw_utterance"][i]}\nPerceptual Evidence (Latent):\n- Audio representation: '+('<Audio_Feature_Soft_Tokens>' if visible_audio else '<Audio_Missing_Soft_Tokens>')+'\n- Visual representation: '+('<Visual_Feature_Soft_Tokens>' if visible_vision else '<Visual_Missing_Soft_Tokens>')+f'\n\n[Missing-Modality Semantic Instructions]\n{tasks}\n\n[Sentiment Reasoning]\nIntegrate available evidence'+(' and imagined missing-modality descriptions' if not direct else '')+f' to determine overall sentiment.\n\n[Outputs]\nOutput strictly using the following field structure. Do not include any preamble, introduction, or extra commentary.\n{schema}\nSentiment Category: <sentiment>\nNote: <sentiment> MUST be exactly one of: Negative, Neutral, Positive.'
            prompt = self.tokenizer.apply_chat_template(
                [{'role': 'system', 'content': system},
                 {'role': 'user', 'content': instruction}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            ids = self.tokenizer(prompt, return_tensors='pt', add_special_tokens=False).input_ids.to(device)
            embeds = self.llm.get_input_embeddings()(ids)[0]
            embeds = torch.cat([embeds, audio[i], vision[i]], dim=0)
            target = torch.full((len(embeds),), -100, device=device, dtype=torch.long)
            if training:
                description = '' if self.variant == 'direct' else batch['answer'][i] + '\n'
                description=description.replace('[Audio Description]:','Imagined Audio Description:').replace('[Visual Description]:','Imagined Visual Description:')
                answer = description + 'Sentiment Category: ' + category(float(batch['sentiment'][i])) + '<|im_end|>'
                answer_ids = self.tokenizer(answer, return_tensors='pt', add_special_tokens=False).input_ids.to(device)[0]
                embeds = torch.cat([embeds, self.llm.get_input_embeddings()(answer_ids)], dim=0)
                target = torch.cat([target, answer_ids])
            sequences.append(embeds)
            labels.append(target)
        maximum = max(len(s) for s in sequences)
        padded, masks, targets = [], [], []
        for sequence, target in zip(sequences, labels):
            pad = maximum - len(sequence)
            padded.append(torch.cat([torch.zeros(pad, sequence.size(-1), device=device), sequence]))
            masks.append(torch.cat([torch.zeros(pad, device=device), torch.ones(len(sequence), device=device)]))
            targets.append(torch.cat([torch.full((pad,), -100, device=device), target]))
        return torch.stack(padded), torch.stack(masks).long(), torch.stack(targets).long()

    def forward(self, batch):
        embeds, mask, labels = self.inputs(batch, True)
        if self.variant != 'weighted':
            return self.llm(inputs_embeds=embeds, attention_mask=mask, labels=labels).loss
        logits = self.llm(inputs_embeds=embeds, attention_mask=mask).logits
        # 分类区域包括字段、类别与 EOS；两部分独立均值，防止长描述淹没分类监督。
        class_masks = torch.zeros_like(labels, dtype=torch.bool)
        for i in range(len(batch['answer'])):
            suffix = '[Sentiment]: ' + category(float(batch['sentiment'][i])) + '<|im_end|>'
            count = len(self.tokenizer(suffix, add_special_tokens=False).input_ids)
            class_masks[i, -count:] = True
        losses = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), reduction='none', ignore_index=-100).reshape(labels.size(0), -1)
        valid = labels[:, 1:] != -100
        cls = class_masks[:, 1:] & valid
        desc = ~class_masks[:, 1:] & valid
        return losses[desc].mean() + self.class_weight * losses[cls].mean()


@torch.no_grad()
def evaluate(model, loader, output, epoch, limit=0):
    model.eval()
    records, gold, pred = [], [], []
    for index, batch in enumerate(loader):
        if limit and index >= limit:
            break
        embeds, mask, _ = model.inputs(batch, False)
        generated = model.llm.generate(inputs_embeds=embeds, attention_mask=mask,
            max_new_tokens=160, do_sample=False, use_cache=True,
            pad_token_id=model.tokenizer.pad_token_id,
            eos_token_id=model.tokenizer.convert_tokens_to_ids('<|im_end|>'))
        text = model.tokenizer.decode(generated[0], skip_special_tokens=True)
        match = re.search(r'Sentiment Category:\s*(Negative|Neutral|Positive)\b', text, re.I)
        predicted = match.group(1).title() if match else 'Invalid'
        actual = category(float(batch['sentiment'][0]))
        gold.append(actual)
        pred.append(predicted)
        records.append({'sample_id': batch['sample_id'][0], 'generated': text,
                        'predicted': predicted, 'target': actual})
    metrics = {'epoch': epoch, 'accuracy': accuracy_score(gold, pred),
        'macro_f1': f1_score(gold, pred, labels=['Negative','Neutral','Positive'], average='macro', zero_division=0),
        'weighted_f1': f1_score(gold, pred, average='weighted', zero_division=0),
        'invalid_rate': pred.count('Invalid') / len(pred),
        'confusion_matrix': confusion_matrix(gold, pred, labels=['Negative','Neutral','Positive','Invalid']).tolist()}
    (output / f'valid_epoch{epoch}.json').write_text(json.dumps({'metrics': metrics, 'records': records}, indent=2))
    print(json.dumps(metrics), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='/home/zy/mywork/pretrainedModels/Qwen3.5-2B')
    parser.add_argument('--mode', type=int, default=3)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--variant', choices=['description','direct'], default='description')
    parser.add_argument('--class-weight', type=float, default=3.)
    # 配对复现只改变种子，默认42保持旧实验行为。
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.mode not in [2,3,6]:
        raise ValueError('新Prompt首轮仅验证文本可见的m2/m3/m6，避免缺文本泄漏。')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    (output/'config.json').write_text(json.dumps(vars(args), indent=2))
    loaders = []
    for split in ['train', 'valid']:
        root = '/home/zy/mywork/cmumosi-process'
        dataset = MOSIImaginationDataset(
            jsonl_path=f'{root}/{split}/{split}.json', missing_mode=args.mode,
            audio_feat_dir=f'{root}/feature/{split}audio', vision_feat_dir=f'{root}/feature/{split}video',
            include_sentiment_in_answer=False, use_dynamic_spi_prompt=True,
            preserve_temporal_features=True, generation_target_type='description_only',
        )
        loaders.append(DataLoader(dataset, batch_size=1, shuffle=split=='train', collate_fn=dataset.collater))
    model = Classifier(args.model, args.variant, args.class_weight).cuda()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-5)
    best, stale = -1., 0
    for epoch in range(1 if args.smoke else args.epochs):
        model.train()
        for step, batch in enumerate(loaders[0]):
            if args.smoke and step >= 2: break
            optimizer.zero_grad(set_to_none=True)
            loss = model(batch)
            if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step % 50 == 0: print(f'epoch={epoch} step={step} loss={loss.item():.5f}', flush=True)
        metrics = evaluate(model, loaders[1], output, epoch, 4 if args.smoke else 0)
        if metrics['macro_f1'] > best:
            best, stale = metrics['macro_f1'], 0
            torch.save({k:v.cpu() for k,v in model.state_dict().items() if k in {n for n,p in model.named_parameters() if p.requires_grad}}, output/'checkpoint_best.pth')
        else: stale += 1
        if stale >= 3: break
    (output/'COMPLETED').touch()


if __name__ == '__main__': main()
