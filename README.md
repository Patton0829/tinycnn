# tinycnn · 轻量卷积故障诊断

使用 64×64 单通道时频图训练深度可分离卷积网络。每个曲线点对应一个训练 epoch。

使用 Python 3.11。在当前算法目录安装依赖，然后启动训练。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -u train.py
```

默认读取同级 `diagnose` 目录下的 `data/images/maoming`。可用 `--data-dir` 指定其他位置。该图像目录的上一级应包含 `maoming_index.csv` 和 `maoming_labels.json`。

默认训练 100 轮，使用与 `diagnose` 一致的 449 条训练和 191 条验证样本。用 `--output` 指定 Slurm 作业结果目录，或在 `outputs/` 自动创建结果目录。用 `--epochs` 可调整轮数。

- `acc_data.json`、`loss_data.json` 保存训练曲线，`training.jsonl` 同时保存验证指标。
- `predictions.csv`、`fault_records.jsonl` 保存方向、故障类别、模型置信度及原始样本索引。
- `model.h5` 保存训练后的模型，`class_indices.json` 保存类别顺序。
