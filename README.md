# tinycnn · 轻量卷积故障诊断

使用 64×64 单通道时频图训练深度可分离卷积网络。每个曲线点对应一个训练 epoch。

使用 Python 3.11。在当前算法目录安装依赖，然后启动训练。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -u train.py
```

默认读取仓库内 `data/images/maoming` 的 640 张茂名小波图像。可用 `--data-dir` 指定其他位置。该图像目录的上一级应包含 `maoming_index.csv` 和 `maoming_labels.json`。

默认训练 100 轮，使用与 `diagnose` 一致的 449 条训练和 191 条验证样本。训练默认使用固定目录 `outputs/`。Slurm 作业可用 `--output` 指定结果目录，用 `--epochs` 调整轮数。

- 每轮结束后，终端和 `live.log` 都会显示训练与验证指标。
- `acc_data.json`、`loss_data.json` 每轮更新训练曲线，`training.jsonl` 同时保存验证指标。
- `predictions.csv`、`fault_records.jsonl` 保存方向、故障类别、模型置信度及原始样本索引。

## 训练和诊断产物

模型和结果保存在本算法目录下的 `outputs/`。每个算法保留一份当前模型和一份诊断结果。

```text
tinycnn/outputs/
├── live.log
├── acc_data.json
├── loss_data.json
├── model/
│   ├── model.h5
│   ├── class_indices.json
│   ├── class_labels.json
│   └── manifest.json
└── diagnosis/
    ├── predictions.csv
    ├── fault_records.jsonl
    └── diagnosis_summary.json
```

重复训练成功后，替换 `outputs/model/` 和 `outputs/diagnosis/`。训练中断时，上次成功发布的模型和诊断结果仍可读取。

```bash
.venv/bin/python -u predict.py
```

默认加载 `outputs/model/`，直接使用 `data/images/maoming/` 中训练时划出的全部 191 张验证图，并根据已有标签计算准确率、宏平均 F1 和宏平均召回率。

可以用 `--data-dir` 指定独立测试集。若图片按训练类别名分目录，添加 `--labeled` 可计算测试指标。可以用 `--model` 加载指定的模型目录或模型文件。每次诊断成功后整体替换 `outputs/diagnosis/`，保留当前模型。

`diagnosis_summary.json` 的 `split` 区分 `validation` 和 `test`。`fault_records.jsonl` 包含预测为故障的样本，保留样本 ID、故障类型、动作方向和置信度。
