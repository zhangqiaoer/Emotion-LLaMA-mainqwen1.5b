# 阶段三 B：无泄漏损失与两阶段训练

## 最终训练目标

新路线使用：

\[
\mathcal L
=
\lambda_{\mathrm{sent}}\mathcal L_{\mathrm{sent}}
+
\lambda_{\mathrm{desc}}\mathcal L_{\mathrm{desc}}
+
\lambda_{\mathrm{cons}}\mathcal L_{\mathrm{cons}}.
\]

当前默认权重为：

\[
\lambda_{\mathrm{sent}}=1.0,\qquad
\lambda_{\mathrm{desc}}=0.2,\qquad
\lambda_{\mathrm{cons}}=0.2.
\]

- `sentiment loss`：final prediction 与真实情感分数的 Smooth L1；
- `description loss`：只在缺失模态描述 token 上计算语言模型 loss；
- `consistency/anchor loss`：Direct prediction 与真实分数的 Smooth L1，用于保护可见模态锚点。

## 防止标签泄漏

gated V2 的数据答案只包含缺失模态描述，不再把真实 `[Sentiment Score]` 放入生成目标。模型分别构造：

- condition mask：仅覆盖 prompt 与可见模态特征；
- description mask：仅覆盖缺失模态描述；
- sentiment label：只送入回归 loss，不进入语言 token 序列。

验证时先由模型生成描述，再把“模型生成的描述”送入 gated residual 头。不得使用 teacher-forcing 的 GT 描述计算论文指标。

## 两阶段训练

先只跑 MOSI mode6、seed42。

第一阶段：

```bash
cd /home/zy/mywork/Emotion-LLaMA-mainqwen
STAGE=warmup GPU_ID=3 MODE_ORDER="6" \
bash scripts/run_mosi_gated_stages.sh
```

此阶段从原 SPI-SFT validation-best checkpoint 开始，冻结 gate 和 residual，先训练 Direct 锚点与描述生成。

第二阶段必须等 warmup 产生 `checkpoint_best.pth`：

```bash
cd /home/zy/mywork/Emotion-LLaMA-mainqwen
STAGE=joint GPU_ID=3 MODE_ORDER="6" \
bash scripts/run_mosi_gated_stages.sh
```

此阶段从 warmup validation-best checkpoint 开始，开放 gate 和 residual 联合训练。

## 是否扩展到 mode2/mode3

只在 mode6 的 validation 指标同时满足以下条件后扩展：

1. final Corr 明显高于同次训练的 Direct 分支；
2. final MAE 不劣于原 Direct-SFT；
3. gate 不是全 0 或全 1；
4. 解析失败率接近 0；
5. 不存在 NaN、loss 爆炸或预测单点坍缩。

通过后再设置 `MODE_ORDER="2 3"`，不要一开始重跑全部三数据集与七种模式。
