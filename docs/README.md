# Emotion-RL 文档

本目录区分框架展示与内部实现：主页介绍 Emotion-RL 的多模态后训练定位；技术文档保留研究细节，不在主 README 展开实验参数与算法推导。

## 文档组织

- `index.md`：Emotion-RL 框架主页与能力边界。
- `GRPO.md`：后训练算法、奖励与配置的内部参考。
- `实验路线/`：历史实验设计与分析记录。
- `getting-started/`、`dataset/`、`training/` 等：继承的上游参考文档，需结合当前代码使用。
- `_config.yml`：Jekyll 文档站配置，展示名称为 Emotion-RL，仓库地址保持兼容。

## 技术路线

当前实现聚焦多模态情感理解、SFT 与 GRPO 后训练。面向 AIHT2027 2.1 的 SGLang-Diffusion、DiffSynth、CUDA/Triton、稀疏注意力与缓存协同属于系统层扩展规划，不是已验证功能。

## 本地构建

安装 Ruby 与 Bundler 后，在本目录执行：

```bash
bundle install
bundle exec jekyll serve
```

访问终端输出的本地地址。是否部署 GitHub Pages 由仓库设置决定；修改文档不会自动发布网站。

## 来源与许可

历史文档来自 Emotion-LLaMA，原始项目说明保留在根目录 `README_UPSTREAM.md`。上游论文、比赛成绩和演示不作为 Emotion-RL 自身成果。保留原有版权与许可条款，文档授权参见 `about/license.md`，代码授权参见根目录 `LICENSE*.md`。
