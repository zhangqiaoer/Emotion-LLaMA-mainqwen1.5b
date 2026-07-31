# 阶段二：Direct 与 SPI 逐样本误差分析

## 本次修改目的

在改动模型结构前，先回答一个关键问题：SPI 生成缺失模态描述后，究竟纠正了哪些 Direct-SFT 样本，又伤害了哪些样本。

评测结果新增以下逐样本字段：

- `sample_id`：用于跨方法严格对齐同一测试样本；
- `missing_mode`：当前缺失模式；
- `sent_gt`：真实情感分数；
- `sent_pred`：从生成文本解析出的主预测分数；
- `sent_head_pred`：现有回归头分数，仅用于诊断；
- `generated`：完整生成文本；
- `parse_success`：是否成功解析出 `[Sentiment Score]`。

Runner 会在保留原结果文件的同时，额外生成 `sample_results_<split>_<job_id>.jsonl`。新文件每次评测覆盖写入，避免重复运行造成样本重复。

## 运行命令

先检查 Direct 与正式 SPI-TGRF 的 checkpoint 路径：

```bash
cd /home/zy/mywork/Emotion-LLaMA-mainqwen
DRY_RUN=1 MODE_ORDER="6 2 3" \
bash scripts/run_mosi_direct_spi_sample_export.sh
```

再运行正式导出：

```bash
cd /home/zy/mywork/Emotion-LLaMA-mainqwen
GPU_ID=3 MODE_ORDER="6 2 3" \
bash scripts/run_mosi_direct_spi_sample_export.sh
```

配对文件位于：

```text
.../checkpoints/paper_sample_export/paired/
├── mode2_paired_predictions.jsonl
├── mode2_paired_predictions.tsv
├── mode3_paired_predictions.jsonl
├── mode3_paired_predictions.tsv
├── mode6_paired_predictions.jsonl
├── mode6_paired_predictions.tsv
└── pair_summary.tsv
```

## 数据使用边界

这些文件来自 test split，只能用于最终误差分析、案例可视化和论文解释，不得用于训练 gate、选择超参数或选择 checkpoint。

新的 gated residual 方法必须只使用 train split 更新参数，使用 validation split 做超参数与 checkpoint 选择，最后只在结构冻结后评测一次 test split。
