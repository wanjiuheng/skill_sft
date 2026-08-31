# skill_sft

用 [SkillRL-SFT-Data](https://huggingface.co/datasets/Jianwen/SkillRL-SFT-Data) 数据集，对 **Qwen2.5-3B-Instruct** 和 **Qwen3-1.7B** 做全量 SFT，得到能执行 ALFWorld / WebShop / Search 三类交互任务的 agent 策略。

论文（[SkillRL, arXiv:2602.08234](https://arxiv.org/abs/2602.08234)）的 SFT 阶段用的是 [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory)，本工程沿用同一框架，并按论文附录 B.1 的表 4 复现超参。

## 目录结构

```
skill_sft/
├── data/
│   ├── dataset_info.json              # 登记 3 个 parquet 数据集
│   ├── alfworld/train-00000-of-00001.parquet
│   ├── webshop/train-00000-of-00001.parquet
│   └── search/train-00000-of-00001.parquet
├── configs/
│   ├── qwen2.5-3b_full_sft.yaml        # Qwen2.5-3B-Instruct 全量 SFT 配置
│   └── qwen3-1.7b_full_sft.yaml        # Qwen3-1.7B 全量 SFT 配置
├── scripts/train.sh                    # 一键训练入口
├── CONTEXT.md                          # 术语表
└── README.md
```

## 准备

1. **安装 LLaMA-Factory**（参考其官方 README；需要 Python 3.10+）：

   ```bash
   git clone https://github.com/hiyouga/LLaMA-Factory.git
   cd LLaMA-Factory
   pip install -e ".[torch,metrics]"
   ```

   Qwen3 需要 `transformers >= 4.51.0`，LLaMA-Factory 新版本已自带。

2. **数据**：3 个 parquet 数据集已随仓库放进 `data/`，clone 下来即可直接用，无需额外下载或改路径。

3. **GPU**：单卡 80GB（A100/H100）即可跑 3B / 1.7B 全量微调。

## 训练

```bash
cd skill_sft
bash scripts/train.sh qwen2.5-3b alfworld   # 训练 Qwen2.5-3B-Instruct on ALFWorld
bash scripts/train.sh qwen2.5-3b webshop
bash scripts/train.sh qwen2.5-3b search

bash scripts/train.sh qwen3-1.7b alfworld   # 训练 Qwen3-1.7B on ALFWorld
bash scripts/train.sh qwen3-1.7b webshop
bash scripts/train.sh qwen3-1.7b search
```

两个 yaml 的 `model_name_or_path` 默认指向训练机上的本地模型目录：

- `configs/qwen2.5-3b_full_sft.yaml` → `/models/wanjh2/models/Qwen/Qwen2.5-3B-Instruct`
- `configs/qwen3-1.7b_full_sft.yaml` → `/models/wanjh2/models/Qwen/Qwen3-1.7B`

所以在训练机上 `git pull` 后直接跑即可，无需下载模型。

若换到别的机器、本地路径不同，二选一：
- 直接改 yaml 里的 `model_name_or_path`；
- 或用环境变量覆盖（优先于 yaml）：
  ```bash
  MODEL_PATH=/path/to/your/model bash scripts/train.sh qwen3-1.7b alfworld
  ```
- 想走 HuggingFace 在线拉取，则把 yaml 的 `model_name_or_path` 改回 `Qwen/Qwen3-1.7B` 等官方 id（国内网络先 `export HF_ENDPOINT=https://hf-mirror.com`）。

checkpoint 落在 `saves/<model>-<env>-sft/`。

## 超参（对齐论文 Appendix B.1 表 4）

| 项 | 值 |
|---|---|
| 学习率 | 1e-4 |
| epochs | 3 |
| 有效 batch | 16（`per_device=2 × grad_accum=8`） |
| `cutoff_len` | 8192 |
| 调度器 | cosine + warmup 0.1 |
| 精度 | bf16 |
| 梯度检查点 | 开 |

## 可调项

- **`cutoff_len`**：8192 是保守值（覆盖论文「prompt 6000 + response 1024」）。想省显存可降，想保险可升。
- **`template`**：Qwen2.5 用 `qwen`；Qwen3 默认 `qwen3`（thinking，数据里有 `<think>` CoT）。若想让 Qwen3 不用 thinking 模式，改成 `qwen3_nothink`。
- **batch**：1.7B 显存宽裕，可把 `per_device_train_batch_size` 调到 4、`gradient_accumulation_steps` 调到 4（仍是 16）。
- **验证集**：默认 `val_size: 0`（论文训满全量数据）。想监控 loss 可设 `val_size: 0.05` 并加 `eval_strategy` / `eval_steps`。
- **训练后接 RL**：这个 checkpoint 就是 SkillRL RL 阶段的 warm start（`export MODEL_PATH=saves/...-sft`）。

## 与论文的差异

论文 SFT 基座是 Qwen2.5-7B-Instruct（8×H100）；本工程改为你要的 3B / 1.7B，硬件单卡 80GB。超参沿用 7B 的配方（1e-4 / 3 epochs / batch 16），小模型通常同样适用，必要时可微调学习率。
