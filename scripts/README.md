# Emotion-RL · 实验与评测脚本

本目录属于 Emotion-RL 的实验与评测层，收集现有 GRPO 后训练相关的实验启动、评测、消融与审计脚本。面向扩散生成、稀疏注意力与动态缓存的系统层扩展脚本尚未实现。多数脚本保留了作者服务器路径，运行前请用环境变量或全局替换适配本机环境。

## 目录

- `launchers/`：原仓库根目录的按缺失模式启动脚本（`run_mosi_grpo_modes.sh`、`run_mosi_standard_grpo_modes.sh`、`run_mosei_grpo_modes.sh`、`run_sims_*` 等）。
- `run_*.sh` / `run_*.py`：训练、评测、消融与对照实验入口。
- `launch_*.sh`：队列/批量实验启动。
- `analyze_*.py`：奖励来源、采样温度、可靠性门控等分析。
- `test_*.py`：针对 Prompt、SPI 头、TGRF 奖励等模块的轻量检查。

## 常用入口

```bash
# 标准 GRPO 按缺失模式启动（m2/m3/m6）
GPU_ID=0 MODE_ORDER="2 3 6" bash scripts/launchers/run_mosi_standard_grpo_modes.sh

# 简化 GRPO 基线
GPU_ID=0 MODE_ORDER="0" bash scripts/launchers/run_mosi_grpo_modes.sh

# 标准 GRPO 与 TGRF 对齐对照
bash scripts/run_mosi_standard_grpo_matched_modes.sh

# 奖励消融 / 无 SFT 锚定 / 仅情感奖励
bash scripts/run_mosi_reward_ablation_modes.sh
bash scripts/run_mosi_no_sft_anchor_modes.sh
bash scripts/run_mosi_sentiment_only_modes.sh

# 轨迹 GRPO
bash scripts/run_mosi_trajectory_grpo.sh

# 论文测试集评测与结果抽取
bash scripts/run_paper_test_eval.sh
python scripts/audit_test_predictions.py --help
python scripts/extract_best_epoch_results.py --help
```

各脚本内部通常通过环境变量控制：`GPU_ID`、`MODE_ORDER`、`CFG_PATH`、`SFT_ROOT`、`RUN_ROOT`、`PYTHON_BIN`、`SEED`、`DRY_RUN` 等；先设置 `DRY_RUN=1` 可只打印命令不实际启动。
