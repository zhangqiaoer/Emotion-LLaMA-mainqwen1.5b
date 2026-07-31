# 阶段三 A：Gated Residual 结构接入

## 审计结论

当前模型的论文主预测来自生成文本中的 `[Sentiment Score]`。虽然模型内部还有 `emotion_head`，但其 MSE loss 已被注释，当前 `total_loss` 实际等于生成 loss；同时该 head 池化答案 token，答案中包含真实情感分数，因此不能作为新结构的 Direct 分支。

新方法必须满足：

1. Direct 分支只读取可见条件 token，不能读取答案 token；
2. imagination 分支只读取缺失模态描述 token，必须排除真实 `[Sentiment Score]`；
3. gate 只控制 residual correction，不直接替代 Direct 锚点；
4. test split 不能参与结构训练或超参数选择。

## 本次提交内容

本次仅新增 `GatedResidualSentimentHead` 及其配置入口，尚未改变 `forward()`、loss 或评测指标。

结构为：

```text
visible representation ──> Direct head ───────────────> direct prediction
          │
          └──────────────┐
                         ├─> gate + residual ─────────> final prediction
imagination representation┘
```

数学形式：

\[
\hat y_d = f_d(h_v),
\qquad
g = \sigma(f_g([h_v;h_i])),
\qquad
\Delta y = f_r([h_v;h_i]),
\]

\[
\hat y = \hat y_d + g\Delta y.
\]

其中 \(h_v\) 是可见条件表示，\(h_i\) 是缺失模态描述表示。

## 兼容性设计

- `use_gated_sentiment_head` 默认值为 `false`；
- 旧 YAML 不会创建新 head，不增加参数，也不改变旧 checkpoint 的推理路径；
- 只有后续 V2 专用 YAML 显式开启时才创建新模块；
- residual 最后一层初始化为 0，gate 初始偏置为 -2，使初始修正保持保守。

下一提交将实现无标签泄漏的 condition/description mask，并接入分阶段损失。
