# MELD单句SPI-SFT：与MOSI第一阶段统一

- 原始数据只读；固定清单在`/home/zy/mywork/MELD/single_sft_v1`，附source SHA256及排除列表。
- 用户批准train=9750、dev=1081完整描述子集；test=2610全量保留，不参与选模型。
- CSV/AU是零基ID；音频描述/特征是双ID各加一；清单保存official id和feature id。
- 训练使用Qwen2.5-1.5B、LoRA r64/alpha16、同MOSI投影/missing token/平均池化/生成loss/训练循环。
- 不加入对话历史、历史情绪、emotion_cause、32类标签或标注描述作为输入。
- m0生成全部描述；m1–m6只生成指定缺失描述；最后输出七类官方Emotion。
- 不用分类回归头。共享前向新增显式classification_sft分支，只返回生成loss；无此标志的旧实验行为不变。
- dev选Weighted_F1最佳模型；同时保存Accuracy/Macro_F1/UAR/各类召回/invalid_rate。
- 无效/多标签/非末尾Emotion输出算错误，不默认归neutral。
- test缺少描述的样本不伪造参考；当前只做标签评价，未把缺标描述计为零分。
- 两个模式分别训练，不能称为单checkpoint七模式统一模型。
- 训练epoch最大20，patience3；epoch步数按MELD loader计算，不硬抄MOSI550。

先运行`python scripts/test_meld_single.py`，然后用独立RUN_ROOT和SMOKE=1进行2step训练、4条验证；checkpoint及逐样本结果验收后才开始正式实验。

本提交不实现第二阶段、不引入EmoThinker模块。描述质量指标与第二阶段奖励留给后续独立适配，不与分类指标混用。
