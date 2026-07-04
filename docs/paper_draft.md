# Reward-Optimized Semantic Imagination for Missing-Modality Multimodal Sentiment Analysis

## Draft Status

This is a working manuscript draft based on the current codebase and experiment notes in the repository. Results marked as `TO_UPDATE` should be replaced by the final full-run numbers before submission. The current strongest supported story is:

> In missing-modality multimodal sentiment analysis, semantic imagination can produce interpretable missing-modality descriptions together with benchmark-compatible continuous sentiment scores, and GRPO-style reward optimization further aligns the generated descriptions with sentiment prediction.

Detected writing axes: algorithmic research paper; full-paper scaffold; generic ML/NLP venue; Chinese-author notes drafted into English.

## Terminology Ledger

| Term | Canonical Form | Meaning |
| --- | --- | --- |
| MSA | Multimodal sentiment analysis | Sentiment prediction from text, audio, and visual cues. |
| Missing-modality MSA | Missing-modality multimodal sentiment analysis | MSA where one or more modalities are unavailable at inference. |
| Semantic imagination | Semantic imagination | The proposed generation task that reconstructs missing modality descriptions. |
| Structured generative sentiment scoring | Structured generative sentiment scoring | Generating `[Sentiment Score]: x.x` as text and parsing it for MAE/Corr/Acc evaluation. |
| Semantic SFT | Semantic SFT | Supervised fine-tuning to generate missing descriptions and sentiment scores. |
| Semantic GRPO | Semantic GRPO | GRPO-style optimization on top of Semantic SFT. |
| Direct sentiment baseline | Direct sentiment baseline | A model that predicts only `[Sentiment Score]` without generating missing-modality descriptions. |
| Mode 2 | Audio-missing setting | Text and visual information are visible; audio semantics are generated. |
| Mode 3 | Visual-missing setting | Text and audio information are visible; visual semantics are generated. |
| Mode 6 | Audio-visual-missing setting | Text is visible; audio and visual semantics are generated. |

## Abstract

Multimodal sentiment analysis relies on complementary linguistic, acoustic, and visual cues, but real-world systems often receive incomplete modality streams. Existing missing-modality methods usually recover latent features or train robust fusion modules, which can improve prediction but leave the recovered information difficult to inspect. We propose semantic imagination, a structured generative framework that treats missing modalities as missing semantic perspectives rather than only missing feature tensors. Given the available modalities, the model generates natural-language descriptions for the absent acoustic or visual cues and then outputs a continuous sentiment score in a benchmark-compatible format. To align the generated intermediate descriptions with downstream sentiment estimation, we further introduce a GRPO-style optimization stage with a composite reward over sentiment-score accuracy, output format, generation length, and missing-description similarity. Experiments on CMU-MOSI and CMU-MOSEI evaluate the method under multiple missing-modality settings using MAE, Corr, Acc-2, Acc-5, Acc-7, and generation-quality metrics. In current MOSEI validation results, Semantic GRPO improves over Semantic SFT on the main settings and reaches Corr values of 0.7104, 0.7206, and 0.7162 for modes 2, 3, and 6, respectively, exceeding the direct sentiment baseline in correlation while preserving interpretable missing-modality descriptions. These results suggest that reward-optimized semantic imagination can provide a practical bridge between generative multimodal reasoning and standard sentiment-analysis evaluation.

## 1. Introduction

Multimodal sentiment analysis aims to infer affective states from language, voice, and visual behavior. This setting is important because sentiment is often expressed through cross-modal cues: the same utterance can carry different meanings depending on prosody, facial expression, and gesture. However, practical systems rarely receive all modalities with equal quality. Audio may be corrupted, visual streams may be unavailable, and privacy or deployment constraints may leave text as the only reliable signal. Missing-modality robustness is therefore a central requirement for real-world affective computing systems.

Most existing approaches handle missing modalities by improving feature-level robustness. Typical strategies include modality dropout, reconstruction in latent space, cross-modal distillation, or fusion modules that tolerate absent inputs. These methods are useful for prediction, but their recovered representations are usually not interpretable to users or researchers. When a model predicts a sentiment score from incomplete inputs, it is often unclear whether it inferred a plausible acoustic tone, visual expression, or merely exploited dataset priors.

We frame missing-modality sentiment analysis as a semantic generation problem. Instead of asking a model only to predict a final sentiment value, we ask it to imagine the missing modality descriptions and then output a structured continuous sentiment score. This design creates an explicit intermediate layer: for example, when audio is missing, the model can generate an acoustic description before estimating the sentiment score. The intermediate text does not replace the original signal, but it makes the model's inferred cross-modal evidence inspectable.

This paper introduces a Qwen-based semantic imagination framework built on the Emotion-LLaMA/MiniGPT-style training pipeline. The model receives available text, audio features, and visual features according to a missing-mode configuration, inserts learned mask embeddings for unavailable modalities, and generates outputs using a fixed schema such as `[Audio Description]`, `[Visual Description]`, and `[Sentiment Score]`. We compare Semantic SFT with a direct sentiment baseline and further optimize the generative model using a GRPO-style reward that jointly encourages accurate sentiment scores, valid output format, controlled response length, and similarity between generated and reference missing descriptions.

Our contributions are threefold. First, we formulate missing-modality MSA as semantic imagination, where the model generates missing-modality descriptions as interpretable intermediate evidence. Second, we cast continuous sentiment prediction as structured text generation, enabling standard MOSI/MOSEI evaluation from parsed generated scores. Third, we introduce a composite GRPO objective for aligning semantic generation with sentiment scoring, and we evaluate the approach across main missing-modality settings on MOSI and MOSEI.

## 2. Related Work

### 2.1 Multimodal Sentiment Analysis

Multimodal sentiment analysis has been widely studied on datasets such as CMU-MOSI and CMU-MOSEI, where models predict continuous sentiment intensity from text, audio, and visual signals. Earlier systems rely on modality-specific encoders and fusion networks, while recent models increasingly use large language models or multimodal large language models to exploit instruction following and generative reasoning. However, standard benchmark evaluation still depends on numerical metrics such as MAE, Corr, Acc-2, Acc-5, and Acc-7. This creates a gap between generative explanation-style outputs and benchmark-compatible continuous sentiment scores.

### 2.2 Missing-Modality Learning

Missing-modality learning addresses the mismatch between complete training data and incomplete inference inputs. Feature reconstruction and robust fusion methods can reduce performance degradation, but they usually operate in latent spaces that are difficult to audit. For sentiment analysis, this is limiting because the missing modality often has semantic meaning: audio tone, speaking rhythm, facial expression, and visual engagement are all human-readable cues. Our work therefore complements feature-level missing-modality learning by generating explicit missing-modality descriptions.

### 2.3 Generative Multimodal Emotion Reasoning

Multimodal large language models have shown promise for emotion recognition and explanation, including Emotion-LLaMA-style systems that align audio-visual information with language-model reasoning. Many such systems generate emotion labels, free-form explanations, or dialogue responses. In contrast, our framework generates both missing-modality semantic descriptions and continuous sentiment scores, allowing direct evaluation under standard MSA metrics while retaining an interpretable generation trace.

## 3. Method

### 3.1 Task Formulation

Let each sample contain an utterance text `T`, an audio representation `A`, a visual representation `V`, and a sentiment score `y` in `[-3, 3]`. In missing-modality MSA, only a subset of modalities is visible. We define a missing mode `m` that determines the visible and target modalities. For the main settings, mode 2 hides audio, mode 3 hides vision, and mode 6 hides both audio and vision while keeping text visible.

The model is trained to generate a structured answer:

```text
[Audio Description]: ...
[Visual Description]: ...
[Sentiment Score]: x.x
```

Only the fields corresponding to the missing modalities are required in each mode, followed by the final sentiment score. The generated score is parsed and evaluated using standard MSA metrics.

### 3.2 Semantic Imagination Dataset Construction

The semantic imagination dataset converts each MOSI/MOSEI sample into an instruction-following format. The prompt specifies the missing-modality task, lists the visible inputs, and asks the model to estimate the speaker's sentiment score. If a modality is visible, its description or feature is provided; if it is missing, the prompt marks it as missing and the target output contains the corresponding reference description. This construction turns missing-modality recovery into supervised text generation rather than hidden feature reconstruction.

### 3.3 Model Architecture

The model uses a Qwen2.5-1.5B-Instruct backbone within a MiniGPT/Emotion-LLaMA-style framework. Audio and visual feature tensors are projected into the language-model hidden space using modality-specific linear projections. When a modality is unavailable under a given missing mode, the model receives a learned mask embedding instead of the projected modality feature. The prompt is formatted with a chat template, and projected feature tokens are appended after the textual instruction context.

During supervised fine-tuning, the model is optimized with causal language-model loss over the structured target answer. Although the code also defines a regression head over pooled hidden states, the current training objective for the main generative setup uses the generation loss, and the primary evaluation score is parsed from the generated `[Sentiment Score]` field.

### 3.4 Structured Generative Sentiment Scoring

Unlike conventional regression-head MSA methods, the proposed framework predicts sentiment through structured text generation. The generated answer must contain `[Sentiment Score]:` followed by a real-valued score. At evaluation time, a regular expression extracts this value, clips or defaults invalid generations as needed, and computes MAE, correlation, binary accuracy/F1, and multi-class accuracy. This design makes the output compatible with MOSI/MOSEI protocols while preserving the language model's ability to generate interpretable intermediate descriptions.

### 3.5 GRPO-Style Reward Optimization

Semantic SFT teaches the model to imitate reference outputs, but it does not directly optimize the trade-off between sentiment accuracy, output validity, and description quality. We therefore add a GRPO-style optimization stage. For each input, the model samples multiple candidate answers. A reward is computed for each candidate, normalized within the group, and used to scale the candidate negative log-likelihood. A small SFT coefficient is retained to stabilize generation.

The composite reward contains four terms:

```text
R = R_sentiment + R_format + R_length + R_similarity
```

`R_sentiment` rewards proximity between the parsed sentiment score and the ground-truth score. `R_format` rewards valid structured fields, especially the presence of `[Sentiment Score]`. `R_length` discourages empty or overly long generations. `R_similarity` compares generated missing-modality descriptions with reference descriptions using token overlap. This reward is intentionally simple and transparent, allowing ablations that isolate whether improvements come from score supervision alone or from the full semantic-generation reward.

## 4. Experiments

### 4.1 Datasets and Missing-Modality Settings

We evaluate on CMU-MOSI and CMU-MOSEI. MOSI provides a compact benchmark for detailed missing-modality analysis, while MOSEI provides a larger-scale validation set. The current scripts also include SIMS support for Chinese sentiment analysis, which can be used as an optional cross-lingual extension.

The main missing-modality settings are:

| Mode | Visible Modalities | Generated Missing Semantics |
| --- | --- | --- |
| 0 | Text, audio, vision | Text, audio, and visual descriptions |
| 2 | Text, vision | Audio description |
| 3 | Text, audio | Visual description |
| 6 | Text | Audio and visual descriptions |

Modes 1, 4, and 5 remove text and are treated as secondary stress-test settings because current results indicate they are substantially less stable.

### 4.2 Baselines

We compare three systems:

| System | Output | Purpose |
| --- | --- | --- |
| Direct sentiment baseline | `[Sentiment Score]` only | Tests how well the backbone predicts sentiment without semantic imagination. |
| Semantic SFT | Missing descriptions + `[Sentiment Score]` | Tests whether interpretable intermediate generation can remain competitive. |
| Semantic GRPO | Missing descriptions + `[Sentiment Score]` | Tests whether reward optimization improves alignment between descriptions and scores. |

### 4.3 Metrics

For sentiment prediction, we report MAE, Corr, Non0 Acc-2/F1, Has0 Acc-2/F1, Acc-5, and Acc-7. For generation quality, we report BLEU, ROUGE, and BERTScore between generated answers and reference answers. For the final paper, we should also report description-only metrics for the generated missing-modality fields, because full-answer BLEU/ROUGE can be dominated by fixed schema tokens and sentiment-score formatting.

### 4.4 Main Results on MOSEI

Current MOSEI validation notes show that GRPO improves Semantic SFT in the main settings:

| Mode | SFT Corr | GRPO Corr | Delta Corr | SFT MAE | GRPO MAE | Delta MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.6093 | 0.7120 | +0.1027 | 0.7203 | 0.5713 | -0.1490 |
| 2 | 0.6847 | 0.7104 | +0.0257 | 0.6586 | 0.5533 | -0.1053 |
| 3 | 0.6680 | 0.7206 | +0.0526 | 0.6165 | 0.5484 | -0.0681 |
| 6 | 0.6671 | 0.7162 | +0.0491 | 0.6243 | 0.5573 | -0.0670 |

Against the direct sentiment baseline, Semantic GRPO is competitive and currently stronger in correlation on the main MOSEI settings:

| Mode | Direct Corr | GRPO Corr | Direct MAE | GRPO MAE |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.7062 | 0.7120 | 0.5608 | 0.5713 |
| 2 | 0.6987 | 0.7104 | 0.5666 | 0.5533 |
| 3 | 0.7025 | 0.7206 | 0.5671 | 0.5484 |
| 6 | 0.6983 | 0.7162 | 0.5692 | 0.5573 |

These results support the central claim that semantic imagination can provide interpretable missing-modality descriptions without sacrificing sentiment performance. In modes 2, 3, and 6, GRPO also improves MAE over the direct baseline in the current MOSEI notes.

Important caveat: these numbers should be verified against final log files and updated after full-epoch MOSEI runs if the submission uses the full training setting.

### 4.5 MOSI Main Results

TO_UPDATE: insert final MOSI table after collecting logs.

Recommended table format:

| Mode | Direct MAE | Direct Corr | SFT MAE | SFT Corr | GRPO MAE | GRPO Corr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 |  |  |  |  |  |  |
| 2 |  |  |  |  |  |  |
| 3 |  |  |  |  |  |  |
| 6 |  |  |  |  |  |  |

The text should lead with mode 2, mode 3, and mode 6 because they preserve text and therefore match the paper's main use case: inferring missing acoustic or visual semantics from available language and partial multimodal evidence.

### 4.6 Reward Ablation

TO_UPDATE: insert reward ablation table. The minimum useful ablation is on MOSI modes 2, 3, and 6:

| Mode | Semantic SFT | GRPO-score | GRPO-composite |
| --- | ---: | ---: | ---: |
| 2 |  |  |  |
| 3 |  |  |  |
| 6 |  |  |  |

This ablation should answer whether the full reward is better than sentiment-score reward alone. If the full reward improves description metrics but not always Corr, the discussion should frame it as a trade-off between interpretability and pure prediction.

### 4.7 Description Quality and Case Study

TO_UPDATE: add a table for missing-description quality only:

| Dataset | Mode | Method | BLEU | ROUGE | BERTScore | Format Success |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| MOSI | 2 | SFT |  |  |  |  |
| MOSI | 2 | GRPO |  |  |  |  |
| MOSEI | 2 | SFT |  |  |  |  |
| MOSEI | 2 | GRPO |  |  |  |  |

The qualitative case study should show:

| Field | Content |
| --- | --- |
| Input | visible modalities and utterance |
| Ground truth missing description | reference audio/visual description |
| SFT generation | generated missing description and score |
| GRPO generation | generated missing description and score |
| Sentiment label | ground-truth score |

The analysis should focus on whether GRPO makes outputs more schema-compliant, closer to reference descriptions, and more sentiment-consistent.

## 5. Discussion

The results indicate that missing-modality reasoning benefits from making the inferred modality semantics explicit. The direct sentiment baseline is a strong predictor because it optimizes only the final numerical output. However, it cannot explain what acoustic or visual evidence the model inferred when a modality is missing. Semantic imagination adds this intermediate layer, and GRPO helps reduce the performance cost of generating it by directly rewarding sentiment accuracy and structured generation quality.

The current evidence is strongest for text-visible settings. Modes 2, 3, and 6 preserve the utterance and require the model to infer acoustic or visual semantics, which is a realistic deployment scenario for many sentiment-analysis systems. Text-missing settings are less stable in the present experiments, likely because sentiment-bearing lexical content is difficult to recover from audio or visual summaries alone. The final paper should report these settings as stress tests rather than as the main claim.

This work also highlights a practical evaluation bridge for multimodal LLMs. Free-form emotional explanations are hard to compare with classic MSA systems, while pure regression heads lose the interpretability benefits of language generation. Structured generative sentiment scoring keeps both: the model produces text that can be inspected and a continuous score that can be evaluated with MAE, Corr, Acc-2, Acc-5, and Acc-7.

## 6. Limitations

First, generated missing-modality descriptions are approximations of semantic cues, not reconstructions of the original audio or visual signal. They should therefore be interpreted as model-inferred evidence rather than factual recovery. Second, the current similarity reward uses simple token overlap, which is transparent but may under-reward semantically correct paraphrases. Third, the current strongest quantitative evidence comes from MOSI/MOSEI-style sentiment benchmarks; broader validation on conversational emotion datasets and cross-lingual datasets such as SIMS would strengthen the generality claim. Fourth, final conclusions should be based on verified log files from the selected training budget, because quick-validation and full-epoch settings should not be mixed in the same main table.

## 7. Conclusion

We presented a semantic imagination framework for missing-modality multimodal sentiment analysis. The method generates missing acoustic and visual descriptions before producing a structured continuous sentiment score, making the model's inferred evidence more inspectable while preserving compatibility with standard MOSI/MOSEI evaluation. A GRPO-style composite reward further aligns generated descriptions, output format, and sentiment-score accuracy. Current results suggest that Semantic GRPO can outperform Semantic SFT and compete with or exceed a direct sentiment baseline in the main text-visible missing-modality settings. The next step is to consolidate final MOSI/MOSEI logs, add description-only quality metrics, and include reward ablations to fully support the interpretability-performance trade-off.

## Claim-Evidence Map

| Claim | Evidence | Status |
| --- | --- | --- |
| Semantic imagination provides interpretable missing-modality evidence. | The dataset and output schema require generated `[Audio Description]` and/or `[Visual Description]` fields. | Supported by implementation; needs qualitative examples. |
| Structured generated scores can be evaluated with standard MSA metrics. | `MOSIPretrainTask` parses `[Sentiment Score]` and computes MAE, Corr, Acc-2, Acc-5, Acc-7. | Supported by implementation. |
| GRPO improves Semantic SFT on MOSEI main settings. | Current notes show Corr improvements for modes 0/2/3/6 and lower MAE. | Needs verification against final logs. |
| Semantic GRPO can exceed direct sentiment baseline on MOSEI modes 2/3/6. | Current notes show higher Corr and lower MAE for modes 2/3/6. | Needs verification against final logs and consistent training budget. |
| The method generalizes beyond MOSEI. | MOSI scripts and SIMS configs exist. | Needs final MOSI/SIMS results before making a strong claim. |

## Self-Review Checklist

- Clarity: The paper story is focused on missing-modality semantic imagination, not generic Emotion-LLaMA reproduction.
- Flow: Introduction moves from missing-modality problem to interpretability gap to semantic-generation method.
- Terminology: Semantic SFT, Semantic GRPO, and direct sentiment baseline are consistently separated.
- Unsupported claims: No `first-ever` claim is made; novelty is bounded to this formulation and implementation.
- Missing evidence: final MOSI table, reward ablation, description-only quality metrics, and qualitative examples are still required.

## Chinese Notes for Revision

这版论文不要直接投。它现在的作用是把故事线定住：`Direct` 是强 baseline，`Semantic Imagination` 的价值是可解释缺失模态描述，`GRPO` 的价值是把生成描述和最终 sentiment score 对齐。后面最需要补的是三类证据：

1. 主结果表：MOSI/MOSEI 的 Direct vs SFT vs GRPO，至少 mode 2/3/6。
2. 描述质量：只统计缺失模态字段的 BLEU/ROUGE/BERTScore，而不是整段 answer。
3. 样例分析：展示 SFT 和 GRPO 生成的缺失描述是否更贴近 GT，以及 sentiment score 是否更接近标签。

如果最终完整 epoch 的 MOSEI 数字和这里不同，就以最终日志为准，摘要和实验段落要同步改。
