# 短信垃圾检测（SMS Spam Detection）

在 UCI SMS Spam Collection 公开数据集上，对三类模型进行可复现的对比实验：TF-IDF + 朴素贝叶斯、TextCNN、BERT 微调。项目包含不均衡数据的评估口径、阈值分析，以及一个可直接运行的 Flask + Vue3 演示接口。

> 原始语料 ham 4825 条 / spam 747 条。若全部预测为 ham，准确率就有 **87.33%**，因此本项目以 **recall 与 PR-AUC** 为主要指标，而不是只看 accuracy。

## 实验结果（测试集 1034 条，其中 spam 131 条，阈值 0.5）

| 模型 | 准确率 | 精确率 | 召回率 | F1 | ROC-AUC | PR-AUC | 漏放垃圾短信 |
|---|---|---|---|---|---|---|---|
| TF-IDF + 朴素贝叶斯 | 0.9855 | 0.9833 | 0.9008 | 0.9402 | 0.9931 | 0.9798 | 13 / 131 |
| TextCNN（加正则） | 0.9700 | 0.8846 | 0.8779 | 0.8812 | 0.9860 | 0.9510 | 16 / 131 |
| **BERT（微调 3 轮）** | **0.9942** | 0.9699 | **0.9847** | **0.9773** | **0.9995** | **0.9969** | **2 / 131** |

在短信拦截场景中，漏放一条垃圾短信的代价高于误拦一条正常短信，因此最终选用 **BERT**：131 条垃圾短信只漏 2 条，而 NB 漏 13 条。但 BERT 的成本也明确——模型约 418MB，本机 4 核 CPU 单条推理 **94ms**，NB 则为 **0.037ms**。因此接口保留了 `MODEL_MODE=nb` 降级开关，供高并发或资源受限场景切换。

## 整体流程

```
spam.csv → clean.py 清洗去重 → 分层划分 8:2
       ├─ TF-IDF + NB（基线）
       ├─ TextCNN（Conv1d，卷积核 2/3/4）
       └─ BERT（bert-base-uncased 微调）
       → compare.py 统一评估与 PR 曲线
       → threshold.py 阈值扫描
       → Flask /predict 接口 → Vue3 演示页面
```

两处关键实现：

- **动态 padding**：短信 token 平均长度仅 25、P95 为 54，若统一补到 128，约 81% 的计算消耗在零向量上。改用 `DataCollatorWithPadding` 按批内最长补齐后，CPU 训练时间从约 3 小时降到约 70 分钟，指标无损。
- **类别权重**：按 `负类数 / 正类数 ≈ 6.92` 设置 `CrossEntropyLoss` 的 `weight`，让模型更关注少数类 spam。

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

1. 下载 [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)（或 Kaggle 镜像），保存为 `data/spam.csv`，保留 `v1`（标签）和 `v2`（正文）两列。数据文件不随仓库提交。
2. 清洗数据（可在任意目录下执行）：

   ```bash
   python data/clean.py
   ```

   预期输出：5572 行 → 去重后 5169 行（删除 403 条重复）；去重前 ham 4825 / spam 747。

3. 训练三个模型（在项目根目录执行）：

   ```bash
   python train_nb.py
   python train_textcnn.py
   python train_bert.py
   ```

   `train_bert.py` 会通过 `hf-mirror.com` 自动下载 `bert-base-uncased`。模型权重（约 418MB）不进仓库，只保存在本地 `models/bert_model/`。

4. 评估：

   ```bash
   python compare.py
   python threshold.py
   ```

5. 启动演示服务：

   ```bash
   python api/app.py
   ```

   浏览器打开 <http://127.0.0.1:5000/>，健康检查地址为 <http://127.0.0.1:5000/health>。

   PowerShell 下调用接口：

   ```powershell
   Invoke-RestMethod -Uri http://127.0.0.1:5000/predict -Method Post -ContentType "application/json" -Body '{"text":"FREE entry to win a prize! Call now"}'
   ```

   预期返回：`label = spam`，`spam_probability ≈ 0.9995`。

## 目录说明

| 路径 | 作用 |
|---|---|
| `data/clean.py` | 标签编码、空文本 / 重复 / 标签冲突检查 |
| `evaluate.py` | 三个模型共用的评估函数与混淆矩阵绘制 |
| `train_nb.py`、`train_textcnn.py`、`train_bert.py` | 三个模型的训练脚本，各自保存测试集概率 |
| `compare.py` | 统一对比表与 PR 曲线 |
| `threshold.py` | 三个模型的阈值扫描 |
| `api/app.py`、`api/index.html` | Flask 接口与 Vue3 单文件演示页 |

## 说明

- 数据、模型权重、checkpoint、生成的图表及个人笔记均通过 `.gitignore` 排除，不进入仓库。
- 已在 Python 3.11、transformers 5.20.2、torch 2.14.1（CPU）、scikit-learn 1.7.2 环境下验证。
