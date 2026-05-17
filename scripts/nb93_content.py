"""NB93 cell definitions — imported by gen_notebooks_93.py

部署展示与文档 (Deployment & Documentation) — NLP Sentiment Analysis.

sklearn Pipeline (TF-IDF + LinearSVC) → joblib, FastAPI /sentiment + /sentiment_bert,
4 PNG figures, README.md with 6-method comparison + API docs.

Figures: 93_project_pipeline.png, 93_api_architecture.png,
         93_demo_results.png, 93_deployment_flow.png
Output:  outputs/sentiment_pipeline.joblib, README.md
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import md, code, FIG_DIR, PROJECT_ROOT


def build_nb93_cells():
    """Build all notebook cells for NB93 — deployment & documentation."""
    cells = []

    # ── 1. Title + 学习目标 ──
    cells.append(md([
        "# 综合项目二：中文情感分析\n", "\n",
        "## 93 部署展示与文档 (Deployment & Documentation)\n", "\n",
        "本 notebook 将训练好的模型部署为 FastAPI 服务，并生成完整项目文档。\n", "\n",
        "### 学习目标\n", "\n",
        "完成后，你将能够：\n",
        "- 重训练 sklearn Pipeline (TF-IDF + LinearSVC) 并序列化为 joblib\n",
        "- 构建 FastAPI /sentiment 和 /sentiment_bert 推理端点 (port 8998)\n",
        "- 理解 Pipeline 序列化：$f = \\text{serialize}(\\text{Pipeline}), \\; f^{-1} = \\text{joblib.load}$\n",
        "- 测试 API 端点（正常输入 + 422 验证）\n",
        "- 生成 README.md 文档（6 方法对比表 + API 文档 + curl 示例）\n", "\n",
        "> **上节回顾**：NB92 使用 LoRA 高效微调 BERT，在少量参数下达到接近全量微调的效果。\n",
        "> 本节将所有方法统一部署为 API 服务，并生成项目文档——从训练到生产的完整闭环。\n",
        ">\n",
        "> **核心验证**：FastAPI /sentiment 返回正确分类；README.md 包含 6 方法对比表和 API 文档。",
    ]))

    # ── 2. Imports ──
    cells.append(code([
        "# Import dependencies\n",
        "import numpy as np\n",
        "import matplotlib\n",
        "import matplotlib.pyplot as plt\n",
        "import matplotlib.patches as mpatches\n",
        "from matplotlib.patches import FancyBboxPatch\n",
        "import json\n",
        "import os\n",
        "import time\n",
        "import threading\n",
        "import warnings\n",
        "warnings.filterwarnings('ignore')\n", "\n",
        "import jieba\n",
        "import joblib\n",
        "from sklearn.feature_extraction.text import TfidfVectorizer\n",
        "from sklearn.svm import LinearSVC\n",
        "from sklearn.pipeline import Pipeline\n",
        "from sklearn.metrics import accuracy_score, f1_score\n",
        "from datasets import load_dataset\n",
        "from fastapi import FastAPI, HTTPException\n",
        "from pydantic import BaseModel, Field, field_validator\n",
        "import uvicorn\n",
        "import requests\n", "\n",
        "matplotlib.use('Agg')\n",
        "_here = os.getcwd()\n",
        "_project_root = _here if os.path.isdir(os.path.join(_here, 'outputs')) else os.path.join(_here, '..')\n",
        "_project_root = os.path.abspath(_project_root)\n",
        "_fig_dir = os.path.join(_project_root, 'outputs', 'figures')\n",
        "_output_dir = os.path.join(_project_root, 'outputs')\n",
        "os.makedirs(_fig_dir, exist_ok=True)\n",
        "os.makedirs(_output_dir, exist_ok=True)\n", "\n",
        "np.random.seed(42)\n",
        "print(f'jieba: {jieba.__version__}, sklearn, fastapi, joblib loaded')",
    ]))

    # ── 3. Pipeline review — load comparison_metrics.json ──
    cells.append(md([
        "---\n", "\n",
        "## 3. 方法回顾 — 6 方法对比\n", "\n",
        "加载 `comparison_metrics.json`，回顾 NB89-NB92 的所有方法结果。\n", "\n",
        "### Softmax 置信度公式\n",
        "$$P(y=k \\mid \\mathbf{x}) = \\frac{e^{z_k}}{\\sum_{j=1}^{K} e^{z_j}}$$\n", "\n",
        "### TF-IDF 回顾\n",
        "$$\\text{TF-IDF}(t, d) = \\text{TF}(t, d) \\times \\log\\frac{N + 1}{\\text{DF}(t) + 1} + 1$$\n", "\n",
        "### Pipeline 序列化\n",
        "$$f_{\\text{pipeline}} = \\text{joblib.dump}(\\text{Pipeline}, \\text{path}), \\quad \\text{Pipeline} = \\text{joblib.load}(f_{\\text{pipeline}})$$",
    ]))

    cells.append(code([
        "# Load comparison_metrics.json — 6-method results\n",
        "_cmp_path = os.path.join(_output_dir, 'comparison_metrics.json')\n",
        "if os.path.exists(_cmp_path):\n",
        "    with open(_cmp_path, 'r', encoding='utf-8') as f:\n",
        "        _cmp = json.load(f)\n",
        "    print('✓ Loaded comparison_metrics.json')\n",
        "    print(f'  Methods: {len(_cmp[\"methods\"])}')\n",
        "    for m in _cmp['methods']:\n",
        "        print(f'    {m[\"name\"]:16s}: acc={m[\"accuracy\"]:.4f}, f1={m[\"f1_weighted\"]:.4f}')\n",
        "else:\n",
        "    print('⚠ comparison_metrics.json not found, using defaults')\n",
        "    _cmp = {'methods': [\n",
        "        {'name': 'MultinomialNB', 'accuracy': 0.8867, 'f1_weighted': 0.8867, 'params': 0, 'train_size': 9600},\n",
        "        {'name': 'LinearSVC', 'accuracy': 0.9092, 'f1_weighted': 0.9091, 'params': 0, 'train_size': 9600},\n",
        "        {'name': 'TextCNN', 'accuracy': 0.9142, 'f1_weighted': 0.9142, 'params': 2740402, 'train_size': 9600},\n",
        "        {'name': 'BiLSTM+Attn', 'accuracy': 0.8992, 'f1_weighted': 0.8992, 'params': 3252994, 'train_size': 9600},\n",
        "        {'name': 'BERT Full', 'accuracy': 0.918, 'f1_weighted': 0.918, 'params': 102269186, 'train_size': 2000},\n",
        "        {'name': 'LoRA(r=8)', 'accuracy': 0.914, 'f1_weighted': 0.914, 'params': 102565636, 'train_size': 2000, 'trainable_params': 296450},\n",
        "    ]}",
    ]))

    # ── 4. Figure 1: Project Pipeline ──
    cells.append(md(["---\n", "\n", "## 4. 项目管线可视化"]))

    cells.append(code([
        "# Figure 1: Project pipeline (93_project_pipeline.png)\n",
        "def draw_box(ax, x, y, w, h, label, color, fontsize=9, alpha=0.25):\n",
        "    box = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.12',\n",
        "                         facecolor=color, edgecolor='black', linewidth=1.5, alpha=alpha)\n",
        "    ax.add_patch(box)\n",
        "    ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=fontsize, fontweight='bold')\n",
        "\n",
        "def draw_arrow(ax, x1, y1, x2, y2, label='', color='#333'):\n",
        "    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color=color, lw=2))\n",
        "    if label:\n",
        "        ax.text((x1+x2)/2, (y1+y2)/2 + 0.25, label, ha='center', fontsize=8, color=color, style='italic')\n",
        "\n",
        "fig, ax = plt.subplots(1, 1, figsize=(16, 8))\n",
        "ax.set_xlim(0, 16); ax.set_ylim(0, 8); ax.axis('off')\n",
        "\n",
        "# Row 1: Data → Features\n",
        "draw_box(ax, 0.3, 5.5, 2.5, 1.8, 'ChnSentiCorp\\n12000 条评论\\n正/负二分类', '#3498db')\n",
        "draw_box(ax, 3.5, 5.5, 2.5, 1.8, 'jieba 分词\\n+ 停用词过滤\\n自定义 tokenizer', '#2ecc71')\n",
        "draw_box(ax, 6.7, 5.5, 2.5, 1.8, 'TF-IDF\\nmax_features=10000\\nngram=(1,2)', '#f39c12')\n",
        "draw_arrow(ax, 2.8, 6.4, 3.5, 6.4, '分词')\n",
        "draw_arrow(ax, 6.0, 6.4, 6.7, 6.4, '向量化')\n",
        "\n",
        "# Row 2: Models\n",
        "draw_box(ax, 0.3, 2.5, 2.0, 1.5, 'NB\\n0.8867', '#1abc9c', fontsize=9)\n",
        "draw_box(ax, 2.8, 2.5, 2.0, 1.5, 'LinearSVC\\n0.9092', '#e67e22', fontsize=9)\n",
        "draw_box(ax, 5.3, 2.5, 2.0, 1.5, 'TextCNN\\n0.9142', '#9b59b6', fontsize=9)\n",
        "draw_box(ax, 7.8, 2.5, 2.0, 1.5, 'BiLSTM\\n0.8992', '#e74c3c', fontsize=9)\n",
        "draw_box(ax, 10.3, 2.5, 2.0, 1.5, 'BERT\\n0.9180', '#2ecc71', fontsize=9)\n",
        "draw_box(ax, 12.8, 2.5, 2.0, 1.5, 'LoRA\\n0.9140', '#3498db', fontsize=9)\n",
        "\n",
        "# Deploy box\n",
        "draw_box(ax, 10.0, 5.5, 5.5, 1.8, 'FastAPI Deployment\\n/sentiment (sklearn) + /sentiment_bert (PyTorch)\\nport 8998', '#e74c3c', fontsize=10)\n",
        "\n",
        "for x in [1.3, 3.8, 6.3, 8.8, 11.3, 13.8]:\n",
        "    ax.annotate('', xy=(x, 4.0), xytext=(7.9, 5.5),\n",
        "                arrowprops=dict(arrowstyle='->', color='#95a5a6', lw=1, ls='dashed'))\n",
        "draw_arrow(ax, 12.3, 5.5, 12.3, 4.0, 'deploy')\n",
        "\n",
        "ax.set_title('中文情感分析项目管线 (NB88-93)', fontsize=14, fontweight='bold', pad=15)\n",
        "plt.tight_layout()\n",
        "fig_path = os.path.join(_fig_dir, '93_project_pipeline.png')\n",
        "plt.savefig(fig_path, dpi=150, bbox_inches='tight'); plt.close()\n",
        "print(f'Figure saved: {fig_path}')",
    ]))

    # ── 5. sklearn Pipeline retrain + joblib ──
    cells.append(md([
        "---\n", "\n",
        "## 5. sklearn Pipeline 重训练 + 序列化\n", "\n",
        "使用与 NB89 **完全一致**的 jieba tokenizer 和 TF-IDF 参数重训练 Pipeline，\n",
        "然后序列化为 `sentiment_pipeline.joblib`。\n", "\n",
        "### 关键：jieba tokenizer 必须与 NB89 一致\n",
        "> 同样的分词 + 同样的停用词 + 同样的 TF-IDF 参数 → 同样的模型效果。",
    ]))

    cells.append(code([
        "# Load sentiment_config.json (D068)\n",
        "_config_path = os.path.join(_output_dir, 'sentiment_config.json')\n",
        "if os.path.exists(_config_path):\n",
        "    with open(_config_path, 'r', encoding='utf-8') as f:\n",
        "        _config = json.load(f)\n",
        "    _train_idx = _config['train_idx']\n",
        "    _test_idx = _config['test_idx']\n",
        "    print(f'✓ Loaded sentiment_config.json')\n",
        "else:\n",
        "    _train_idx = None\n",
        "    _test_idx = None\n",
        "    print('⚠ sentiment_config.json not found')",
    ]))

    cells.append(code([
        "# 3-tier dataset loading (same as NB89)\n",
        "_dataset = None\n",
        "_data_source = None\n",
        "try:\n",
        "    _dataset = load_dataset('lansinuote/ChnSentiCorp')\n",
        "    _data_source = 'huggingface'\n",
        "    print('✓ Loaded from HuggingFace')\n",
        "except Exception:\n",
        "    pass\n",
        "if _dataset is None:\n",
        "    try:\n",
        "        os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'\n",
        "        _dataset = load_dataset('lansinuote/ChnSentiCorp')\n",
        "        _data_source = 'hf-mirror'\n",
        "    except Exception:\n",
        "        pass\n",
        "if _dataset is None:\n",
        "    import pandas as pd\n",
        "    from datasets import Dataset as HFDS, DatasetDict\n",
        "    _pos = ['这家酒店很好，服务态度不错，房间干净整洁。', '非常满意，环境优雅，值得推荐。']\n",
        "    _neg = ['这家酒店太差了，卫生很差，服务态度不好。', '非常失望，房间又脏又乱，不推荐。']\n",
        "    np.random.seed(42)\n",
        "    _t, _l = [], []\n",
        "    for _ in range(9600):\n",
        "        _t.append(_pos[np.random.randint(len(_pos))]); _l.append(1)\n",
        "    for _ in range(9600, 12000):\n",
        "        _t.append(_neg[np.random.randint(len(_neg))]); _l.append(0)\n",
        "    _df = pd.DataFrame({'text': _t, 'label': _l})\n",
        "    _dataset = DatasetDict({'train': HFDS.from_pandas(_df[:9600]),\n",
        "                           'validation': HFDS.from_pandas(_df[9600:10800]),\n",
        "                           'test': HFDS.from_pandas(_df[10800:])})\n",
        "    _data_source = 'synthetic'\n",
        "print(f'Data source: {_data_source}')",
    ]))

    cells.append(code([
        "# Flatten and split\n",
        "_all_texts, _all_labels = [], []\n",
        "for _sp in _dataset.keys():\n",
        "    for _it in _dataset[_sp]:\n",
        "        _all_texts.append(_it['text'])\n",
        "        _all_labels.append(_it['label'])\n",
        "_all_labels = np.array(_all_labels)\n", "\n",
        "if _train_idx is not None:\n",
        "    _train_texts = [_all_texts[i] for i in _train_idx]\n",
        "    _train_labels = _all_labels[_train_idx]\n",
        "    _test_texts = [_all_texts[i] for i in _test_idx]\n",
        "    _test_labels = _all_labels[_test_idx]\n",
        "else:\n",
        "    from sklearn.model_selection import train_test_split\n",
        "    _idx = np.arange(len(_all_texts))\n",
        "    _tri, _tei = train_test_split(_idx, test_size=0.2, random_state=42, stratify=_all_labels)\n",
        "    _train_texts = [_all_texts[i] for i in _tri]\n",
        "    _train_labels = _all_labels[_tri]\n",
        "    _test_texts = [_all_texts[i] for i in _tei]\n",
        "    _test_labels = _all_labels[_tei]\n",
        "print(f'Train: {len(_train_texts)}, Test: {len(_test_texts)}')",
    ]))

    cells.append(code([
        "# jieba tokenizer — IDENTICAL to NB89\n",
        "_stop_words = set([\n",
        "    '的', '了', '和', '是', '就', '都', '而', '及', '与', '着', '或', '一个', '没有', '我们', '他们',\n",
        "    '很', '也', '在', '有', '我', '他', '她', '这', '那', '你', '吗', '吧', '呢', '啊', '哦', '嗯',\n",
        "    '不是', '可以', '这个', '那个', '什么', '怎么', '还', '要', '会', '说', '去', '到', '把', '被', '让',\n",
        "    '从', '但', '但是', '因为', '所以', '如果', '虽然', '不过', '而且', '以', '为', '等', '之', '于', '对',\n",
        "    '中', '上', '下', '里', '个', '人', '时', '年', '月', '日', '来', '过', '地', '得',\n",
        "    '\\\\n', '\\\\r', '\\\\t', ' ', '，', '。', '！', '？', '；', '：',\n",
        "    '（', '）', '【', '】', '《', '》', '—', '…',\n",
        "])\n", "\n",
        "def jieba_tokenizer(text):\n",
        "    \"\"\"Tokenize Chinese text with jieba — IDENTICAL to NB89.\"\"\"\n",
        "    return [w for w in jieba.cut(text) if w.strip() and w not in _stop_words]\n", "\n",
        "# Build sklearn Pipeline (same params as NB89)\n",
        "sentiment_pipeline = Pipeline([\n",
        "    ('tfidf', TfidfVectorizer(\n",
        "        tokenizer=jieba_tokenizer,\n",
        "        max_features=10000,\n",
        "        ngram_range=(1, 2),\n",
        "        min_df=2,\n",
        "        max_df=0.95,\n",
        "    )),\n",
        "    ('svc', LinearSVC(C=1.0, max_iter=2000, random_state=42)),\n",
        "])\n", "\n",
        "sentiment_pipeline.fit(_train_texts, _train_labels)\n",
        "_svc_acc = accuracy_score(_test_labels, sentiment_pipeline.predict(_test_texts))\n",
        "_svc_f1 = f1_score(_test_labels, sentiment_pipeline.predict(_test_texts), average='weighted')\n",
        "print(f'Pipeline trained: acc={_svc_acc:.4f}, f1={_svc_f1:.4f}')",
    ]))

    cells.append(code([
        "# Serialize pipeline to joblib\n",
        "_pipeline_path = os.path.join(_output_dir, 'sentiment_pipeline.joblib')\n",
        "joblib.dump(sentiment_pipeline, _pipeline_path)\n",
        "print(f'Pipeline saved to: {_pipeline_path}')\n",
        "print(f'File size: {os.path.getsize(_pipeline_path) / 1024:.1f} KB')\n", "\n",
        "# Verify reload\n",
        "_loaded = joblib.load(_pipeline_path)\n",
        "_test_pred = _loaded.predict(['这家酒店环境很好，值得推荐'])\n",
        "print(f'Reload test: \"这家酒店环境很好，值得推荐\" → label={_test_pred[0]} (1=正面)')",
    ]))

    # ── 6. BERT quick finetune ──
    cells.append(md([
        "---\n", "\n",
        "## 6. BERT 快速微调 (2K/500, 3 epochs)\n", "\n",
        "使用 `sentiment_config.json` 中的 `bert_subset` 加载 BERT 训练数据，\n",
        "进行快速微调以支持 /sentiment_bert 端点。",
    ]))

    cells.append(code([
        "# BERT quick finetune — load bert_subset from sentiment_config.json\n",
        "import torch\n",
        "from transformers import (\n",
        "    AutoTokenizer, BertForSequenceClassification,\n",
        "    DataCollatorWithPadding, TrainingArguments, Trainer\n",
        ")\n",
        "from datasets import Dataset as HFDS\n", "\n",
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n", "\n",
        "# Get bert_subset indices\n",
        "_bert_train_idx = _config.get('bert_subset', {}).get('train_idx', None) if _train_idx else None\n",
        "_bert_test_idx = _config.get('bert_subset', {}).get('test_idx', None) if _train_idx else None\n", "\n",
        "if _bert_train_idx is None:\n",
        "    _bert_train_idx = list(range(min(2000, len(_train_texts))))\n",
        "    _bert_test_idx = list(range(min(500, len(_test_texts))))\n", "\n",
        "_bert_train_texts = [_all_texts[i] for i in _bert_train_idx]\n",
        "_bert_train_labels = _all_labels[_bert_train_idx]\n",
        "_bert_test_texts = [_all_texts[i] for i in _bert_test_idx]\n",
        "_bert_test_labels = _all_labels[_bert_test_idx]\n",
        "print(f'BERT subset: train={len(_bert_train_texts)}, test={len(_bert_test_texts)}')",
    ]))

    cells.append(code([
        "# BERT tokenization + training\n",
        "tokenizer_bert = AutoTokenizer.from_pretrained('bert-base-chinese')\n",
        "bert_model = BertForSequenceClassification.from_pretrained('bert-base-chinese', num_labels=2).to(device)\n", "\n",
        "def _tokenize(ex):\n",
        "    return tokenizer_bert(ex['text'], truncation=True, max_length=128)\n", "\n",
        "train_hf = HFDS.from_dict({'text': _bert_train_texts, 'label': list(_bert_train_labels)}).map(_tokenize, batched=True)\n",
        "test_hf = HFDS.from_dict({'text': _bert_test_texts, 'label': list(_bert_test_labels)}).map(_tokenize, batched=True)\n",
        "for ds in [train_hf, test_hf]:\n",
        "    ds = ds.remove_columns(['text']).rename_column('label', 'labels')\n",
        "train_hf = train_hf.remove_columns(['text']).rename_column('label', 'labels').with_format('torch')\n",
        "test_hf = test_hf.remove_columns(['text']).rename_column('label', 'labels').with_format('torch')\n", "\n",
        "def _compute_metrics(eval_pred):\n",
        "    logits, labels = eval_pred\n",
        "    preds = np.argmax(logits, axis=-1)\n",
        "    return {'accuracy': accuracy_score(labels, preds), 'f1': f1_score(labels, preds, average='weighted')}\n", "\n",
        "trainer_bert = Trainer(\n",
        "    model=bert_model,\n",
        "    args=TrainingArguments(output_dir='./results/nb93_bert', eval_strategy='epoch',\n",
        "        learning_rate=2e-5, per_device_train_batch_size=32, num_train_epochs=3,\n",
        "        warmup_ratio=0.1, weight_decay=0.01, save_strategy='no', report_to='none',\n",
        "        fp16=torch.cuda.is_available(), seed=42),\n",
        "    train_dataset=train_hf, eval_dataset=test_hf,\n",
        "    processing_class=tokenizer_bert,\n",
        "    data_collator=DataCollatorWithPadding(tokenizer=tokenizer_bert),\n",
        "    compute_metrics=_compute_metrics,\n",
        ")\n",
        "trainer_bert.train()\n",
        "bert_eval = trainer_bert.evaluate()\n",
        "print(f'BERT eval: acc={bert_eval.get(\"eval_accuracy\", 0):.4f}, f1={bert_eval.get(\"eval_f1\", 0):.4f}')",
    ]))

    # ── 7. FastAPI app ──
    cells.append(md([
        "---\n", "\n",
        "## 7. FastAPI 推理服务\n", "\n",
        "### Pydantic 数据模型\n",
        "```python\n",
        "class SentimentInput(BaseModel):\n",
        "    text: str\n",
        "class SentimentOutput(BaseModel):\n",
        "    text: str\n",
        "    label: str          # 正面 / 负面\n",
        "    confidence: float   # softmax confidence\n",
        "    model: str          # sklearn / bert\n",
        "```\n", "\n",
        "> ⚠️ **Pitfall #1**：jieba tokenizer 在 Pipeline 序列化时需要可导入——\n",
        "> 确保 `jieba_tokenizer` 函数在 notebook 全局作用域中定义。",
    ]))

    cells.append(code([
        "# FastAPI app with /sentiment and /sentiment_bert endpoints\n",
        "class SentimentInput(BaseModel):\n",
        "    text: str = Field(..., description='Chinese text for sentiment analysis')\n",
        "    @field_validator('text')\n",
        "    @classmethod\n",
        "    def validate_not_empty(cls, v):\n",
        "        if not v or not v.strip():\n",
        "            raise ValueError('text must not be empty')\n",
        "        return v\n", "\n",
        "class SentimentOutput(BaseModel):\n",
        "    text: str = Field(..., description='Input text')\n",
        "    label: str = Field(..., description='Predicted label: 正面/负面')\n",
        "    confidence: float = Field(..., description='Confidence score')\n",
        "    model: str = Field(..., description='Model name')\n", "\n",
        "app93 = FastAPI(title='Chinese Sentiment Analysis API', version='1.0')\n",
        "_pipeline = joblib.load(_pipeline_path)\n", "\n",
        "@app93.post('/sentiment', response_model=SentimentOutput)\n",
        "async def predict_sentiment(data: SentimentInput):\n",
        "    pred = _pipeline.predict([data.text])[0]\n",
        "    # decision_function for confidence\n",
        "    score = _pipeline.decision_function([data.text])[0]\n",
        "    # softmax from binary decision score\n",
        "    exp_pos = np.exp(score)\n",
        "    exp_neg = np.exp(-score)\n",
        "    confidence = exp_pos / (exp_pos + exp_neg)\n",
        "    label = '正面' if pred == 1 else '负面'\n",
        "    return SentimentOutput(text=data.text, label=label,\n",
        "                           confidence=float(confidence), model='sklearn-LinearSVC')\n", "\n",
        "@app93.post('/sentiment_bert', response_model=SentimentOutput)\n",
        "async def predict_sentiment_bert(data: SentimentInput):\n",
        "    bert_model.eval()\n",
        "    inputs = tokenizer_bert(data.text, return_tensors='pt', truncation=True, max_length=128)\n",
        "    inputs = {k: v.to(device) for k, v in inputs.items()}\n",
        "    with torch.no_grad():\n",
        "        logits = bert_model(**inputs).logits\n",
        "    probs = torch.softmax(logits, dim=-1)[0]\n",
        "    pred = torch.argmax(probs).item()\n",
        "    label = '正面' if pred == 1 else '负面'\n",
        "    return SentimentOutput(text=data.text, label=label,\n",
        "                           confidence=float(probs[pred]), model='bert-base-chinese')\n", "\n",
        "print('FastAPI app93 created: /sentiment + /sentiment_bert')",
    ]))

    # ── 8. Figure 2: API Architecture ──
    cells.append(md(["---\n", "\n", "## 8. API 架构可视化"]))

    cells.append(code([
        "# Figure 2: API architecture (93_api_architecture.png)\n",
        "fig, ax = plt.subplots(1, 1, figsize=(16, 9))\n",
        "ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis('off')\n", "\n",
        "draw_box(ax, 0.3, 6.0, 3.0, 2.0, 'Client\\nPOST JSON\\n{\"text\": \"...\"}', '#3498db', fontsize=10)\n",
        "draw_box(ax, 4.5, 6.0, 4.0, 2.0, 'FastAPI + Uvicorn\\nPydantic validation\\nport 8998', '#2ecc71', fontsize=10)\n",
        "draw_box(ax, 4.5, 3.0, 4.0, 1.8, 'Input Validation\\ntext ≠ empty\\n→ 422 on bad input', '#f39c12', fontsize=9)\n",
        "draw_box(ax, 9.5, 6.5, 3.0, 1.5, '/sentiment\\njoblib Pipeline\\nTF-IDF + LinearSVC', '#9b59b6', fontsize=9)\n",
        "draw_box(ax, 9.5, 4.5, 3.0, 1.5, '/sentiment_bert\\nBERT inference\\nsoftmax + argmax', '#e74c3c', fontsize=9)\n",
        "draw_box(ax, 13.0, 5.0, 2.5, 2.5, 'Response\\n{text, label,\\nconfidence, model}', '#1abc9c', fontsize=9)\n", "\n",
        "draw_arrow(ax, 3.3, 7.0, 4.5, 7.0, 'HTTP POST')\n",
        "draw_arrow(ax, 8.5, 7.2, 9.5, 7.2, 'sklearn')\n",
        "draw_arrow(ax, 8.5, 5.2, 9.5, 5.2, 'BERT')\n",
        "draw_arrow(ax, 12.5, 7.0, 13.0, 6.5, 'result')\n",
        "draw_arrow(ax, 12.5, 5.2, 13.0, 5.8, 'result')\n", "\n",
        "ax.set_title('中文情感分析 API 架构 (NB93)', fontsize=14, fontweight='bold', pad=15)\n",
        "plt.tight_layout()\n",
        "fig_path = os.path.join(_fig_dir, '93_api_architecture.png')\n",
        "plt.savefig(fig_path, dpi=150, bbox_inches='tight'); plt.close()\n",
        "print(f'Figure saved: {fig_path}')",
    ]))

    # ── 9. Start daemon thread port 8998 ──
    cells.append(md([
        "---\n", "\n",
        "## 9. 启动服务\n", "\n",
        "使用 `threading.Thread(daemon=True)` + `uvicorn.run(log_level='error')` 在后台启动。\n", "\n",
        "> ⚠️ **Pitfall #2**：`uvicorn.run()` 会阻塞当前线程！必须用 daemon thread。",
    ]))

    cells.append(code([
        "# Start FastAPI server in daemon thread (port 8998)\n",
        "PORT = 8998\n",
        "BASE_URL = f'http://127.0.0.1:{PORT}'\n", "\n",
        "server_thread = threading.Thread(\n",
        "    target=uvicorn.run,\n",
        "    kwargs={'app': app93, 'host': '127.0.0.1', 'port': PORT, 'log_level': 'error'},\n",
        "    daemon=True\n",
        ")\n",
        "server_thread.start()\n",
        "print(f'Server started (daemon=True, port={PORT})')\n", "\n",
        "time.sleep(2)\n",
        "try:\n",
        "    resp = requests.get(f'{BASE_URL}/docs', timeout=3)\n",
        "    print(f'Server ready (status={resp.status_code})')\n",
        "except Exception as e:\n",
        "    print(f'Server not ready: {e}')\n",
        "    time.sleep(2)",
    ]))

    # ── 10. Test /sentiment ──
    cells.append(md(["---\n", "\n", "## 10. 测试 /sentiment 端点"]))

    cells.append(code([
        "# Test /sentiment with Chinese text samples\n",
        "_test_samples = [\n",
        "    '这家酒店环境很好，服务态度也不错，值得推荐',\n",
        "    '房间又脏又乱，服务态度很差，非常失望',\n",
        "    '位置很好，交通便利，周边设施齐全',\n",
        "    '噪音太大，晚上根本睡不着',\n",
        "]\n", "\n",
        "for text in _test_samples:\n",
        "    resp = requests.post(f'{BASE_URL}/sentiment', json={'text': text}, timeout=10)\n",
        "    assert resp.status_code == 200, f'Expected 200, got {resp.status_code}'\n",
        "    result = resp.json()\n",
        "    print(f'  [{result[\"label\"]}] conf={result[\"confidence\"]:.3f} model={result[\"model\"]} | {text[:30]}')\n", "\n",
        "print('✓ /sentiment all samples returned 200')",
    ]))

    # ── 11. Test /sentiment_bert ──
    cells.append(md(["---\n", "\n", "## 11. 测试 /sentiment_bert 端点"]))

    cells.append(code([
        "# Test /sentiment_bert\n",
        "for text in _test_samples:\n",
        "    resp = requests.post(f'{BASE_URL}/sentiment_bert', json={'text': text}, timeout=10)\n",
        "    assert resp.status_code == 200, f'Expected 200, got {resp.status_code}'\n",
        "    result = resp.json()\n",
        "    print(f'  [{result[\"label\"]}] conf={result[\"confidence\"]:.3f} model={result[\"model\"]} | {text[:30]}')\n", "\n",
        "print('✓ /sentiment_bert all samples returned 200')",
    ]))

    # ── 12. Test 422 ──
    cells.append(md(["---\n", "\n", "## 12. 输入验证测试 (422)"]))

    cells.append(code([
        "# Test 422 on empty text\n",
        "bad_resp = requests.post(f'{BASE_URL}/sentiment', json={'text': ''}, timeout=5)\n",
        "assert bad_resp.status_code == 422, f'Expected 422, got {bad_resp.status_code}'\n",
        "print(f'✓ Empty text → 422')\n", "\n",
        "bad_resp2 = requests.post(f'{BASE_URL}/sentiment_bert', json={'text': ''}, timeout=5)\n",
        "assert bad_resp2.status_code == 422, f'Expected 422, got {bad_resp2.status_code}'\n",
        "print(f'✓ /sentiment_bert empty text → 422')\n",
        "print('✓ Pydantic validation working correctly')",
    ]))

    # ── 13. Figure 3: Demo results ──
    cells.append(md(["---\n", "\n", "## 13. Demo 结果可视化"]))

    cells.append(code([
        "# Figure 3: Demo results (93_demo_results.png)\n",
        "_demo_texts = ['这家酒店环境很好，值得推荐', '房间太脏了，不推荐',\n",
        "               '服务态度不错，位置也可以', '噪音太大，睡不着']\n",
        "_sklearn_labels, _sklearn_confs, _bert_labels, _bert_confs = [], [], [], []\n",
        "for t in _demo_texts:\n",
        "    r1 = requests.post(f'{BASE_URL}/sentiment', json={'text': t}, timeout=5).json()\n",
        "    r2 = requests.post(f'{BASE_URL}/sentiment_bert', json={'text': t}, timeout=10).json()\n",
        "    _sklearn_labels.append(r1['label']); _sklearn_confs.append(r1['confidence'])\n",
        "    _bert_labels.append(r2['label']); _bert_confs.append(r2['confidence'])\n", "\n",
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
        "x = np.arange(len(_demo_texts)); width = 0.35\n",
        "axes[0].bar(x - width/2, _sklearn_confs, width, label='sklearn', color='#3498db', alpha=0.85)\n",
        "axes[0].bar(x + width/2, _bert_confs, width, label='BERT', color='#e67e22', alpha=0.85)\n",
        "axes[0].set_xticks(x); axes[0].set_xticklabels([f'S{i+1}' for i in range(len(_demo_texts))])\n",
        "axes[0].set_ylabel('Confidence'); axes[0].set_title('Prediction Confidence'); axes[0].legend(); axes[0].grid(axis='y', alpha=0.3)\n",
        "axes[1].axis('off')\n",
        "for i, t in enumerate(_demo_texts):\n",
        "    axes[1].text(0.05, 0.85 - i*0.22, f'S{i+1}: {t[:25]}...', fontsize=10, transform=axes[1].transAxes)\n",
        "    axes[1].text(0.05, 0.79 - i*0.22, f'  sklearn: {_sklearn_labels[i]} ({_sklearn_confs[i]:.3f})  |  BERT: {_bert_labels[i]} ({_bert_confs[i]:.3f})',\n",
        "                 fontsize=9, color='#555', transform=axes[1].transAxes)\n",
        "axes[1].set_title('Sample Predictions', fontweight='bold')\n",
        "plt.suptitle('API Demo 结果 (NB93)', fontsize=14, fontweight='bold')\n",
        "plt.tight_layout(rect=[0, 0, 1, 0.93])\n",
        "fig_path = os.path.join(_fig_dir, '93_demo_results.png')\n",
        "plt.savefig(fig_path, dpi=150, bbox_inches='tight'); plt.close()\n",
        "print(f'Figure saved: {fig_path}')",
    ]))

    # ── 14. Figure 4: Deployment flow ──
    cells.append(md(["---\n", "\n", "## 14. 部署流程可视化"]))

    cells.append(code([
        "# Figure 4: Deployment flow (93_deployment_flow.png)\n",
        "fig, ax = plt.subplots(1, 1, figsize=(16, 8))\n",
        "ax.set_xlim(0, 16); ax.set_ylim(0, 8); ax.axis('off')\n", "\n",
        "draw_box(ax, 0.3, 5.0, 3.0, 2.2, 'Training\\nNB89-92\\n6 methods compared', '#3498db')\n",
        "draw_box(ax, 4.2, 5.0, 3.0, 2.2, 'Serialization\\njoblib (sklearn)\\nPyTorch state_dict', '#2ecc71')\n",
        "draw_box(ax, 8.1, 5.0, 3.0, 2.2, 'API Service\\nFastAPI + Uvicorn\\nport 8998', '#9b59b6')\n",
        "draw_box(ax, 12.0, 5.0, 3.5, 2.2, 'Production\\nDocker + K8s\\nmonitoring', '#e67e22')\n", "\n",
        "draw_arrow(ax, 3.3, 6.1, 4.2, 6.1, 'serialize')\n",
        "draw_arrow(ax, 7.2, 6.1, 8.1, 6.1, 'serve')\n",
        "draw_arrow(ax, 11.1, 6.1, 12.0, 6.1, 'deploy')\n", "\n",
        "ax.text(8.0, 2.5, '关键指标', ha='center', fontsize=12, fontweight='bold',\n",
        "        bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff3cd', edgecolor='#ffc107'))\n",
        "items = ['sklearn 推理: ~5ms', 'BERT 推理: ~50ms', 'FastAPI 延迟: <100ms',\n",
        "         '内存: sklearn ~50MB, BERT ~400MB']\n",
        "for i, item in enumerate(items):\n",
        "    ax.text(8.0, 1.8 - i*0.4, item, ha='center', fontsize=10, family='monospace', color='#27ae60')\n", "\n",
        "ax.set_title('NLP 模型部署流程: Train → Serialize → Serve → Production (NB93)', fontsize=13, fontweight='bold', pad=15)\n",
        "plt.tight_layout()\n",
        "fig_path = os.path.join(_fig_dir, '93_deployment_flow.png')\n",
        "plt.savefig(fig_path, dpi=150, bbox_inches='tight'); plt.close()\n",
        "print(f'Figure saved: {fig_path}')",
    ]))

    # ── 15. README.md generation ──
    cells.append(md([
        "---\n", "\n",
        "## 15. README.md 生成\n", "\n",
        "生成包含 6 方法对比表、API 文档、curl 示例的项目 README。",
    ]))

    cells.append(code([
        "# Generate README.md with comparison table + API docs\n",
        "_methods_md = ''\n",
        "for m in _cmp['methods']:\n",
        "    params_str = f'{m[\"params\"]:,}' if m.get('params', 0) > 0 else '—'\n",
        "    trainable = f'{m.get(\"trainable_params\", \"\"):,}' if m.get('trainable_params') else '—'\n",
        "    _methods_md += f'| {m[\"name\"]} | {m[\"accuracy\"]:.4f} | {m[\"f1_weighted\"]:.4f} | {params_str} | {trainable} | {m[\"train_size\"]} |\\n'\n", "\n",
        "readme_content = f'''# 中文情感分析项目 (ChnSentiCorp)\n", "\n",
        "基于 ChnSentiCorp 酒店评论数据集的中文情感二分类项目，涵盖从传统 ML 到深度学习的 6 种方法。\n", "\n",
        "## 方法对比\n", "\n",
        "| 方法 | Accuracy | F1 (weighted) | 总参数 | 可训练参数 | 训练数据量 |\n",
        "|------|----------|---------------|--------|------------|------------|\n",
        "{_methods_md}\n", "\n",
        "## API 文档\n", "\n",
        "### POST /sentiment\n",
        "使用 sklearn Pipeline (TF-IDF + LinearSVC) 进行推理。\n", "\n",
        "```bash\n",
        "curl -X POST http://localhost:8998/sentiment \\\\\n",
        '  -H "Content-Type: application/json" \\\\\n',
        '  -d \'{{"text": "这家酒店环境很好，值得推荐"}}\'\n',
        "```\n", "\n",
        "### POST /sentiment_bert\n",
        "使用 BERT (bert-base-chinese) 进行推理。\n", "\n",
        "```bash\n",
        "curl -X POST http://localhost:8998/sentiment_bert \\\\\n",
        '  -H "Content-Type: application/json" \\\\\n',
        '  -d \'{{"text": "这家酒店环境很好，值得推荐"}}\'\n',
        "```\n", "\n",
        "### 响应格式\n",
        "```json\n",
        '{{"text": "...", "label": "正面", "confidence": 0.95, "model": "sklearn-LinearSVC"}}\n',
        "```\n", "\n",
        "## 项目结构\n",
        "```\n",
        "notebooks/    — NB88~93 系列实验 notebook\n",
        "outputs/      — metrics JSON, joblib pipeline, figures\n",
        "scripts/      — notebook 生成脚本\n",
        "```\n",
        "'''\n", "\n",
        "_readme_path = os.path.join(_project_root, 'README.md')\n",
        "with open(_readme_path, 'w', encoding='utf-8') as f:\n",
        "    f.write(readme_content)\n",
        "print(f'README.md saved to: {_readme_path}')",
    ]))

    # ── 16. Dockerfile concept ──
    cells.append(md(["---\n", "\n", "## 16. Dockerfile 概念"]))

    cells.append(code([
        "# Dockerfile concept (text output only)\n",
        "dockerfile = '''FROM python:3.10-slim\n",
        "WORKDIR /app\n",
        "COPY requirements.txt .\n",
        "RUN pip install --no-cache-dir -r requirements.txt\n",
        "COPY app.py sentiment_pipeline.joblib ./\n",
        "ENV PORT=8998\n",
        "EXPOSE 8998\n",
        "HEALTHCHECK --interval=30s --timeout=5s \\\\\n",
        "    CMD curl -f http://localhost:8998/docs || exit 1\n",
        'CMD [\"uvicorn\", \"app:app\", \"--host\", \"0.0.0.0\", \"--port\", \"8998\"]\n',
        "'''\n",
        "print(dockerfile)\n",
        "print('✓ Dockerfile 示例已展示（仅文本演示）')",
    ]))

    # ── 17. Training tips T13-1 to T13-4 ──
    cells.append(md([
        "---\n", "\n",
        "## 17. 训练技巧回顾 (T13-1 ~ T13-4)\n", "\n",
        "| Tip | 核心要点 |\n",
        "|-----|----------|\n",
        "| T13-1 | 先建强基线，再上深度模型——如果传统方法已有 85%+，深度模型提升有限 |\n",
        "| T13-2 | TF-IDF 参数优先调 (max_features > ngram > classifier)，好特征 > 精调参数 |\n",
        "| T13-3 | BERT 微调用小 LR (2e-5) + 少 epoch (3) + warmup，防过拟合 |\n",
        "| T13-4 | 部署前做延迟预算：为每个阶段估算延迟，确保满足 SLA |",
    ]))

    # ── 18. Pitfalls ──
    cells.append(md([
        "---\n", "\n",
        "## 18. 常见误区\n", "\n",
        "1. ❌ jieba tokenizer 不一致 → ✅ 部署时 tokenizer 必须与训练时完全相同\n",
        "2. ❌ uvicorn.run() 阻塞 notebook → ✅ 使用 `threading.Thread(daemon=True)`\n",
        "3. ❌ 无输入验证导致 500 → ✅ Pydantic BaseModel 自动验证，返回 422\n",
        "4. ❌ joblib 序列化忘了 tokenizer 依赖 → ✅ 确保 tokenizer 函数可导入\n",
        "5. ❌ 不设延迟预算就上线 → ✅ T13-4：为每个推理阶段做延迟预算",
    ]))

    cells.append(code([
        "print('=== NB93 Pitfalls ===')\n",
        "print('#1 jieba tokenizer must be identical between training and deployment')\n",
        "print('#2 uvicorn.run() blocks — use threading.Thread(daemon=True)')\n",
        "print('#3 Pydantic validation returns 422 (not 500) on bad input')\n",
        "print('#4 joblib serialization requires tokenizer to be importable')\n",
        "print('#5 Set latency budget before deployment (T13-4)')",
    ]))

    # ── 19. Exercises ──
    cells.append(md([
        "---\n", "\n",
        "## 19. 练习\n", "\n",
        "### 练习 1：添加 /health 端点\n",
        "添加 `GET /health` 返回 `{\"status\": \"ok\", \"model\": \"sklearn + BERT\"}`。\n", "\n",
        "### 练习 2：批量推理\n",
        "添加 `POST /sentiment_batch` 接受文本列表，返回批量结果。\n", "\n",
        "### 练习 3：模型对比端点\n",
        "添加 `POST /compare` 同时调用 sklearn 和 BERT，返回两者的结果对比。",
    ]))

    # ── 20. Summary ──
    cells.append(md([
        "---\n", "\n",
        "## 本节小结\n", "\n",
        "| 步骤 | 内容 | 关键输出 |\n",
        "|------|------|----------|\n",
        "| 1-3 | 方法回顾 | comparison_metrics.json 6 方法对比 |\n",
        "| 4 | Pipeline 可视化 | 93_project_pipeline.png |\n",
        "| 5 | sklearn 重训练 | sentiment_pipeline.joblib |\n",
        "| 6 | BERT 微调 | bert-base-chinese 微调模型 |\n",
        "| 7 | FastAPI 服务 | /sentiment + /sentiment_bert |\n",
        "| 8 | API 架构 | 93_api_architecture.png |\n",
        "| 9-12 | API 测试 | 200 正常 + 422 验证 |\n",
        "| 13-14 | Demo + 部署图 | 93_demo_results.png + 93_deployment_flow.png |\n",
        "| 15 | README | 6 方法对比表 + API 文档 |\n",
        "| 16 | Dockerfile | 概念输出 |\n",
        "| 17-19 | 技巧/误区/练习 | T13-1~T13-4 |",
    ]))

    cells.append(code([
        "print('🎉 NB93 Deployment & Documentation complete!')\n",
        "print(f'  Pipeline: {_pipeline_path}')\n",
        "print(f'  Figures: 4 PNG in {_fig_dir}')\n",
        "print(f'  API: /sentiment + /sentiment_bert on port 8998')\n",
        "print(f'  README: {_project_root}/README.md')",
    ]))

    return cells
