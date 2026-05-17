# 中文情感分析项目 (ChnSentiCorp)

基于 ChnSentiCorp 酒店评论数据集的中文情感二分类项目，涵盖从传统 ML 到深度学习的 6 种方法。

## 方法对比

| 方法 | Accuracy | F1 (weighted) | 总参数 | 可训练参数 | 训练数据量 |
|------|----------|---------------|--------|------------|------------|
| MultinomialNB | 0.8867 | 0.8867 | — | — | 9600 |
| LinearSVC | 0.9092 | 0.9091 | — | — | 9600 |
| TextCNN | 0.9142 | 0.9142 | 2,740,402 | — | 9600 |
| BiLSTM+Attn | 0.8992 | 0.8992 | 3,252,994 | — | 9600 |
| BERT Full | 0.9180 | 0.9180 | 102,269,186 | — | 2000 |
| LoRA(r=8) | 0.9140 | 0.9140 | 102,565,636 | 296,450 | 2000 |


## API 文档

### POST /sentiment
使用 sklearn Pipeline (TF-IDF + LinearSVC) 进行推理。

```bash
curl -X POST http://localhost:8998/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "这家酒店环境很好，值得推荐"}'
```

### POST /sentiment_bert
使用 BERT (bert-base-chinese) 进行推理。

```bash
curl -X POST http://localhost:8998/sentiment_bert \
  -H "Content-Type: application/json" \
  -d '{"text": "这家酒店环境很好，值得推荐"}'
```

### 响应格式
```json
{"text": "...", "label": "正面", "confidence": 0.95, "model": "sklearn-LinearSVC"}
```

## 项目结构
```
notebooks/    — NB88~93 系列实验 notebook
outputs/      — metrics JSON, joblib pipeline, figures
scripts/      — notebook 生成脚本
```
