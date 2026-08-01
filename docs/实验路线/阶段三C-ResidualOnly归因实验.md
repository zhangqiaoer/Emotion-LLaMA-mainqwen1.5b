# 阶段三 C：Residual-only 严格归因实验

## 为什么不能直接采用 joint 结果

mode6 joint 的最佳 validation 为 Corr 0.8572、MAE 0.6468。虽然优于 warmup，但最后一轮逐样本分析显示：

- final 相比同轮 Direct 的 Corr 只增加 0.00008；
- MAE 只减少 0.0023；
- correction 与真实所需修正的相关性仅为 0.011；
- residual 的标准差只有约 0.031。

因此，joint 的提升主要可能来自 Direct 分支、LLM 和投影层继续训练，不能归因于缺失模态想象。

## residual-only 控制变量

新阶段从 warmup validation-best checkpoint 重新开始，并固定：

- LLM 与 LoRA；
- 音频、视觉投影与 missing embedding；
- visible normalization；
- Direct sentiment head；
- 其他 MiniGPT-v2 投影层。

仅训练：

- imagination normalization；
- gate head；
- residual head。

同时设置 description loss 和 Direct anchor loss 权重为 0，只优化 final sentiment loss。此时：

\[
\hat y_d \text{ 固定},\qquad
\hat y=\hat y_d+g(h_v,h_i)\Delta y(h_v,h_i).
\]

若 final 优于同一模型的 Direct prediction，差值才可以归因于 imagination correction。

## 运行命令

```bash
cd /home/zy/mywork/Emotion-LLaMA-mainqwen
STAGE=residual GPU_ID=3 MODE_ORDER="6" SEED=42 \
bash scripts/run_mosi_gated_stages.sh
```

输出目录：

```text
.../checkpoints/save_checkpoint-mosi-qwen1.5b-gated-residual-only/mode6
```

本阶段还会按 epoch 保存逐样本 validation JSONL，确保 best epoch 的 Direct/final/gate/residual 可以被准确复核。
