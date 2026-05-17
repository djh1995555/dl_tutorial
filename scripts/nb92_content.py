"""NB92 cell definitions — imported by gen_notebooks_92.py

LoRA 微调 + 综合方法对比 (LoRA Finetuning + Method Comparison).

Uses sentiment_config.json bert_subset (2000 train / 500 test).
Target: LoRA within 2pp of BERT 91.8% (>=89.8%).

Consumes: baseline_metrics.json, dl_metrics.json, bert_metrics.json
Produces: lora_metrics.json, comparison_metrics.json
Figures:  92_lora_architecture.png, 92_lora_finetuning_curves.png,
          92_lora_confusion_matrix.png, 92_method_accuracy_f1.png,
          92_method_params_vram.png, 92_method_radar.png,
          92_method_efficiency.png
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_utils import md, code, FIG_DIR, PROJECT_ROOT


def build_nb92_cells():
    cells = []

    # 1. Title
    cells.append(md([
        "# 综合项目二：中文情感分析\n", "\n",
        "## 92 LoRA 微调与方法对比 (LoRA + Method Comparison)\n", "\n",
        "本 notebook 使用 LoRA 参数高效微调 BERT 进行中文情感分类，\n",
        "并对本项目中所有 5 种方法进行全面对比。\n", "\n",
        "### 学习目标\n", "\n",
        "完成后，你将能够：\n",
        "- 理解 LoRA 低秩适配的数学原理 ($\\Delta W = BA$, $h = W_0 x + \\frac{\\alpha}{r}BAx$)\n",
        "- 使用 sentiment_config.json 的 bert_subset 标准划分加载 LoRA 训练数据\n",
        '- 配置 LoraConfig(r=8, target_modules=[\'query\',\'value\'], TaskType.SEQ_CLS) 并训练\n',
        "- 分析 LoRA 训练曲线、混淆矩阵，并与全参数 BERT 对比\n",
        "- 综合对比 5 种方法的准确率、参数量、效率等维度\n",
        "- 导出 lora_metrics.json 和 comparison_metrics.json\n", "\n",
        "> **上节回顾**：NB91 使用 BERT 全参数微调在 2000 条数据上达到 ~91.8% 准确率，\n",
        "> 但需要训练 102M 参数。本节使用 LoRA 仅训练 <1% 参数，\n",
        "> 验证是否能在 2 个百分点内逼近全参数微调效果。\n",
        ">\n",
        "> **核心验证**：LoRA 微调 BERT 达到 >=89.8% 准确率（BERT 的 2pp 内）。",
    ]))

    # 2. LoRA原理回顾
    cells.append(md([
        "---\n", "\n",
        "## 2. LoRA 原理回顾\n", "\n",
        "### 低秩适配 (Low-Rank Adaptation)\n", "\n",
        "冻结预训练权重 $W_0$，添加低秩分解 $\\Delta W = BA$：\n", "\n",
        "$$h = W_0 x + \\Delta W x = W_0 x + BAx$$\n", "\n",
        "实际应用中使用缩放因子：\n", "\n",
        "$$h = W_0 x + \\frac{\\alpha}{r} BAx$$\n", "\n",
        "其中：\n",
        "- $B \\in \\mathbb{R}^{d \\times r}$, $A \\in \\mathbb{R}^{r \\times k}$, $r \\ll \\min(d,k)$\n",
        "- $\\alpha$ 是缩放因子，$\\alpha / r$ 控制更新幅度\n",
        "- $B$ 初始化为零矩阵，$A$ 初始化为正态分布\n", "\n",
        "### LoRA 关键优势\n", "\n",
        "| 优势 | 说明 |\n",
        "|------|------|\n",
        "| **参数效率** | 仅训练 $2 \\times r \\times d$ 个参数 |\n",
        "| **内存节省** | 优化器状态从 $O(|\\theta|)$ 降为 $O(|\\theta_{\\text{LoRA}}|)$ |\n",
        "| **即插即用** | 训练后 $W = W_0 + \\frac{\\alpha}{r}BA$，推理零开销 |\n",
        "| **多任务切换** | 不同任务只需切换 $A, B$，基础模型共享 |",
    ]))

    # Imports
    cells.append(code([
        "import numpy as np\n",
        "import torch\n",
        "import matplotlib\n",
        "import matplotlib.pyplot as plt\n",
        "import os\n",
        "import json\n",
        "import time\n",
        "import gc\n",
        "import warnings\n",
        "warnings.filterwarnings('ignore')\n", "\n",
        "matplotlib.use('Agg')\n",
        "_here = os.getcwd()\n",
        '_project_root = _here if os.path.isdir(os.path.join(_here, \'outputs\')) else os.path.join(_here, \'..\')\n',
        "_fig_dir = os.path.abspath(os.path.join(_project_root, 'outputs', 'figures'))\n",
        "_output_dir = os.path.abspath(os.path.join(_project_root, 'outputs'))\n",
        "os.makedirs(_fig_dir, exist_ok=True)\n",
        "os.makedirs(_output_dir, exist_ok=True)\n", "\n",
        "torch.manual_seed(42)\n",
        "np.random.seed(42)\n",
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
        "print(f'PyTorch version: {torch.__version__}')\n",
        "print(f'Device: {device}')",
    ]))

    # LoRA architecture fig
    cells.append(code([
        "# LoRA architecture diagram\n",
        "fig, axes = plt.subplots(1, 2, figsize=(14, 6))\n",
        "ax = axes[0]; ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis('off')\n",
        "ax.add_patch(plt.Rectangle((1.5, 2.0), 7, 4, facecolor='#FFCDD2', edgecolor='#C62828', lw=2.5))\n",
        "ax.text(5, 4.0, 'W0 (102M params)\\nAll trainable', fontsize=12, ha='center', va='center', fontweight='bold', color='#C62828')\n",
        "ax.set_title('Full Fine-tuning', fontsize=14, fontweight='bold', color='#C62828')\n", "\n",
        "ax2 = axes[1]; ax2.set_xlim(0, 10); ax2.set_ylim(0, 8); ax2.axis('off')\n",
        "ax2.add_patch(plt.Rectangle((0.5, 2.5), 4.5, 3, facecolor='#E0E0E0', edgecolor='#9E9E9E', lw=2, hatch='//'))\n",
        "ax2.text(2.75, 4.0, 'W0 (frozen)', fontsize=11, ha='center', va='center', color='#757575')\n",
        "ax2.add_patch(plt.Rectangle((5.8, 4.5), 1.5, 1.5, facecolor='#C8E6C9', edgecolor='#2E7D32', lw=2))\n",
        "ax2.text(6.55, 5.25, 'B\\ndxr', fontsize=9, ha='center', va='center', fontweight='bold', color='#2E7D32')\n",
        "ax2.add_patch(plt.Rectangle((7.8, 3.0), 1.5, 1.5, facecolor='#BBDEFB', edgecolor='#1565C0', lw=2))\n",
        "ax2.text(8.55, 3.75, 'A\\nrxk', fontsize=9, ha='center', va='center', fontweight='bold', color='#1565C0')\n",
        "ax2.text(5.3, 4.0, '+', fontsize=20, ha='center', va='center', fontweight='bold', color='#333')\n",
        "ax2.text(5, 1.0, 'LoRA: only train B*A (<1% params)', fontsize=10, ha='center', color='#2E7D32', fontweight='bold')\n",
        "ax2.set_title('LoRA Fine-tuning', fontsize=14, fontweight='bold', color='#2E7D32')\n", "\n",
        "plt.suptitle('Full Fine-tuning vs LoRA', fontsize=15, fontweight='bold')\n",
        "plt.tight_layout(rect=[0, 0, 1, 0.93])\n",
        "fig_path = os.path.join(_fig_dir, '92_lora_architecture.png')\n",
        "plt.savefig(fig_path, dpi=150, bbox_inches='tight'); plt.close()\n",
        "print(f'Figure saved: {fig_path}')",
    ]))

    # 3. Data loading
    cells.append(md([
        "---\n", "\n",
        "## 3. 数据加载（标准划分）\n", "\n",
        "### 数据契约 (D069)\n", "\n",
        "本 notebook 使用 `sentiment_config.json` 的 `bert_subset`（2000 train / 500 test），\n",
        "与 NB91 完全一致。\n", "\n",
        "### 3-tier 加载策略\n", "\n",
        "| 层级 | 方案 | 适用场景 |\n",
        "|------|------|----------|\n",
        "| Tier 1 | HuggingFace 默认 | 网络通畅 |\n",
        "| Tier 2 | hf-mirror.com | 国内网络 |\n",
        "| Tier 3 | 合成数据 | 完全离线 |",
    ]))

    cells.append(code([
        "# Load sentiment_config.json — bert_subset (D069)\n",
        "_config_path = os.path.join(_project_root, 'outputs', 'sentiment_config.json')\n",
        "if os.path.exists(_config_path):\n",
        "    with open(_config_path, 'r', encoding='utf-8') as f:\n",
        "        _config = json.load(f)\n",
        "    _bert_subset = _config.get('bert_subset', {})\n",
        "    _bert_train_idx = _bert_subset.get('train_idx', None)\n",
        "    _bert_test_idx = _bert_subset.get('test_idx', None)\n",
        "    _seed = _config.get('seed', 42)\n",
        "    print(f'Loaded sentiment_config.json (seed={_seed})')\n",
        "else:\n",
        "    print('sentiment_config.json not found')\n",
        "    _bert_train_idx = None; _bert_test_idx = None; _seed = 42",
    ]))

    cells.append(code([
        "# 3-tier dataset loading\n",
        "import datasets\n",
        "from datasets import load_dataset, Dataset, DatasetDict\n", "\n",
        "_raw_dataset = None; _data_source = None\n",
        "try:\n",
        "    print('[Tier 1] Loading lansinuote/ChnSentiCorp...')\n",
        "    _raw_dataset = load_dataset('lansinuote/ChnSentiCorp')\n",
        "    _data_source = 'huggingface'\n",
        "    print('  OK')\n",
        "except Exception:\n",
        "    pass\n",
        "if _raw_dataset is None:\n",
        "    try:\n",
        "        print('[Tier 2] Loading from hf-mirror.com...')\n",
        "        os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'\n",
        "        _raw_dataset = load_dataset('lansinuote/ChnSentiCorp')\n",
        "        _data_source = 'hf-mirror'\n",
        "        print('  OK')\n",
        "    except Exception:\n",
        "        pass\n",
        "if _raw_dataset is None:\n",
        "    print('[Tier 3] Generating synthetic data...')\n",
        "    import pandas as pd\n",
        "    _pos = ['hotel good service nice', 'satisfied elegant', 'great experience', 'good location', 'spacious room', 'nice breakfast']\n",
        "    _neg = ['terrible hotel', 'disappointing dirty', 'too noisy', 'AC broken', 'rude front desk', 'overpriced old']\n",
        "    np.random.seed(42)\n",
        "    _t, _l = [], []\n",
        "    for _ in range(9600): _t.append(_pos[np.random.randint(len(_pos))]); _l.append(1)\n",
        "    for _ in range(9600, 12000): _t.append(_neg[np.random.randint(len(_neg))]); _l.append(0)\n",
        "    _df = pd.DataFrame({'text': _t, 'label': _l})\n",
        "    _raw_dataset = DatasetDict({'train': Dataset.from_pandas(_df[:9600]), 'validation': Dataset.from_pandas(_df[9600:10800]), 'test': Dataset.from_pandas(_df[10800:])})\n",
        "    _data_source = 'synthetic'\n",
        "print(f'Data source: {_data_source}')",
    ]))

    cells.append(code([
        "# Flatten and apply bert_subset indices\n",
        "_all_texts, _all_labels = [], []\n",
        "for _sp in _raw_dataset.keys():\n",
        "    for _item in _raw_dataset[_sp]:\n",
        "        _all_texts.append(_item['text']); _all_labels.append(_item['label'])\n",
        "_all_labels = np.array(_all_labels)\n",
        "if _bert_train_idx is not None and _bert_test_idx is not None:\n",
        "    _train_texts = [_all_texts[i] for i in _bert_train_idx]\n",
        "    _train_labels = _all_labels[_bert_train_idx]\n",
        "    _test_texts = [_all_texts[i] for i in _bert_test_idx]\n",
        "    _test_labels = _all_labels[_bert_test_idx]\n",
        "    print(f'bert_subset: train={len(_train_texts)}, test={len(_test_texts)}')\n",
        "else:\n",
        "    from sklearn.model_selection import train_test_split\n",
        "    _idx = np.arange(len(_all_texts))\n",
        "    _tr, _te = train_test_split(_idx, test_size=0.2, random_state=42, stratify=_all_labels)\n",
        "    _train_texts = [_all_texts[i] for i in _tr[:2000]]\n",
        "    _train_labels = _all_labels[_tr[:2000]]\n",
        "    _test_texts = [_all_texts[i] for i in _te[:500]]\n",
        "    _test_labels = _all_labels[_te[:500]]\n",
        "    print(f'Fallback: train={len(_train_texts)}, test={len(_test_texts)}')",
    ]))

    # 4. LoRA config
    cells.append(md([
        "---\n", "\n",
        "## 4. LoRA 配置与模型\n", "\n",
        "| 参数 | 值 | 说明 |\n",
        "|------|-----|------|\n",
        "| r | 8 | LoRA 秩 |\n",
        "| lora_alpha | 16 | 2x rank |\n",
        "| lora_dropout | 0.1 | Dropout |\n",
        "| target_modules | ['query','value'] | BERT attention |\n",
        "| task_type | SEQ_CLS | 序列分类 |",
    ]))

    cells.append(code([
        "import transformers\n",
        "from transformers import (AutoTokenizer, BertForSequenceClassification,\n",
        "    DataCollatorWithPadding, TrainingArguments, Trainer)\n",
        "from peft import LoraConfig, get_peft_model, TaskType\n",
        "from sklearn.metrics import (accuracy_score, f1_score, classification_report,\n",
        "    confusion_matrix, ConfusionMatrixDisplay)\n",
        "_peft_ver = __import__('peft').__version__\n",
        "print(f'transformers: {transformers.__version__}, peft: {_peft_ver}')",
    ]))

    cells.append(code([
        "# Tokenize\n",
        "tokenizer = AutoTokenizer.from_pretrained('bert-base-chinese')\n",
        "def tokenize_function(examples):\n",
        "    return tokenizer(examples['text'], truncation=True, max_length=128)\n",
        "train_hf = Dataset.from_dict({'text': _train_texts, 'label': list(_train_labels)})\n",
        "test_hf = Dataset.from_dict({'text': _test_texts, 'label': list(_test_labels)})\n",
        "tokenized_train = train_hf.map(tokenize_function, batched=True)\n",
        "tokenized_test = test_hf.map(tokenize_function, batched=True)\n",
        "tokenized_train = tokenized_train.remove_columns(['text']) if 'text' in tokenized_train.column_names else tokenized_train\n",
        "tokenized_test = tokenized_test.remove_columns(['text']) if 'text' in tokenized_test.column_names else tokenized_test\n",
        "if 'label' in tokenized_train.column_names:\n",
        "    tokenized_train = tokenized_train.rename_column('label', 'labels')\n",
        "if 'label' in tokenized_test.column_names:\n",
        "    tokenized_test = tokenized_test.rename_column('label', 'labels')\n",
        "tokenized_train.set_format('torch'); tokenized_test.set_format('torch')\n",
        "data_collator = DataCollatorWithPadding(tokenizer=tokenizer)\n",
        "print(f'Tokenized: train={len(tokenized_train)}, test={len(tokenized_test)}')",
    ]))

    cells.append(code([
        "# Load BERT + LoRA\n",
        "base_model = BertForSequenceClassification.from_pretrained('bert-base-chinese', num_labels=2)\n",
        "lora_config = LoraConfig(\n",
        "    task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,\n",
        "    lora_dropout=0.1, target_modules=['query', 'value'], bias='none',\n",
        ")\n",
        "lora_model = get_peft_model(base_model, lora_config)\n",
        "lora_model = lora_model.to(device)\n",
        "lora_model.print_trainable_parameters()\n",
        "lora_trainable = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)\n",
        "lora_total = sum(p.numel() for p in lora_model.parameters())\n",
        "lora_pct = 100 * lora_trainable / lora_total\n",
        "assert lora_pct < 1.0, f'LoRA trainable% should be <1%'\n",
        "print(f'Verified: LoRA trainable {lora_pct:.4f}% < 1%')",
    ]))

    # 5. LoRA training
    cells.append(md([
        "---\n", "\n",
        "## 5. LoRA 训练与评估\n", "\n",
        "LoRA: lr=1e-3, 3 epochs.",
    ]))

    cells.append(code([
        "def compute_metrics(eval_pred):\n",
        "    logits, labels = eval_pred\n",
        "    preds = np.argmax(logits, axis=-1)\n",
        "    return {'accuracy': accuracy_score(labels, preds), 'f1_weighted': f1_score(labels, preds, average='weighted')}",
    ]))

    cells.append(code([
        "# LoRA training\n",
        "lora_args = TrainingArguments(\n",
        "    output_dir='./results/nb92_lora', eval_strategy='epoch',\n",
        "    learning_rate=1e-3, per_device_train_batch_size=32, per_device_eval_batch_size=64,\n",
        "    num_train_epochs=3, weight_decay=0.01, warmup_ratio=0.1,\n",
        "    logging_steps=50, save_strategy='epoch', load_best_model_at_end=True,\n",
        "    metric_for_best_model='accuracy', report_to='none', seed=42,\n",
        "    fp16=torch.cuda.is_available(),\n",
        ")\n",
        "lora_trainer = Trainer(model=lora_model, args=lora_args,\n",
        "    train_dataset=tokenized_train, eval_dataset=tokenized_test,\n",
        "    processing_class=tokenizer, data_collator=data_collator,\n",
        "    compute_metrics=compute_metrics)\n",
        "if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()\n",
        "start_time = time.time()\n",
        "lora_train_result = lora_trainer.train()\n",
        "lora_training_time = time.time() - start_time\n",
        "print(f'LoRA training: {lora_training_time:.1f}s, loss: {lora_train_result.training_loss:.4f}')",
    ]))

    cells.append(code([
        "# Evaluate\n",
        "lora_eval = lora_trainer.evaluate()\n",
        "lora_accuracy = lora_eval.get('eval_accuracy', 0)\n",
        "lora_f1 = lora_eval.get('eval_f1_weighted', 0)\n",
        "print(f'LoRA: acc={lora_accuracy:.4f}, f1={lora_f1:.4f}')\n",
        "_bert_target = 0.898\n",
        "if _data_source != 'synthetic':\n",
        "    status = 'PASS' if lora_accuracy >= _bert_target else 'below target'\n",
        "    print(f'Target >= {_bert_target*100:.1f}%: {status}')\n",
        "else:\n",
        "    print('Synthetic data - target not applicable')",
    ]))

    # 6. LoRA results
    cells.append(md(["---\n", "\n", "## 6. LoRA 结果分析\n", "\n", "训练曲线、混淆矩阵、与 BERT 对比。"]))

    cells.append(code([
        "# Training curves\n",
        "log_history = lora_trainer.state.log_history\n",
        "train_losses, eval_accs = [], []\n",
        "for e in log_history:\n",
        "    if 'loss' in e and 'epoch' in e: train_losses.append(e['loss'])\n",
        "    if 'eval_accuracy' in e: eval_accs.append(e['eval_accuracy'])\n",
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
        "if train_losses:\n",
        "    axes[0].plot(range(len(train_losses)), train_losses, 'o-', color='steelblue', lw=2, ms=5, label='LoRA Loss')\n",
        "    axes[0].set_xlabel('Step'); axes[0].set_ylabel('Loss')\n",
        "    axes[0].set_title('LoRA training loss', fontweight='bold'); axes[0].legend(); axes[0].grid(alpha=0.3)\n",
        "if eval_accs:\n",
        "    axes[1].plot(range(1, len(eval_accs)+1), eval_accs, 's-', color='coral', lw=2, ms=8, label='LoRA Acc')\n",
        "    axes[1].axhline(y=0.898, color='orange', ls='--', lw=1.5, alpha=0.7, label='Target 89.8%')\n",
        "    axes[1].axhline(y=0.918, color='green', ls='--', lw=1.5, alpha=0.7, label='BERT 91.8%')\n",
        "    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')\n",
        "    axes[1].set_title('LoRA eval accuracy', fontweight='bold'); axes[1].legend(); axes[1].grid(alpha=0.3)\n",
        "plt.tight_layout()\n",
        "plt.savefig(os.path.join(_fig_dir, '92_lora_finetuning_curves.png'), dpi=150, bbox_inches='tight'); plt.close()",
    ]))

    cells.append(code([
        "# Confusion matrix\n",
        "pred_out = lora_trainer.predict(tokenized_test)\n",
        "_lora_preds = np.argmax(pred_out.predictions, axis=-1)\n",
        "_lora_labels = pred_out.label_ids\n",
        "fig, ax = plt.subplots(figsize=(8, 6))\n",
        "ConfusionMatrixDisplay(confusion_matrix(_lora_labels, _lora_preds),\n",
        "    display_labels=['neg', 'pos']).plot(ax=ax, cmap='Blues', values_format='d')\n",
        "ax.set_title(f'LoRA confusion matrix (acc={lora_accuracy:.4f})', fontweight='bold')\n",
        "plt.savefig(os.path.join(_fig_dir, '92_lora_confusion_matrix.png'), dpi=150, bbox_inches='tight'); plt.close()",
    ]))

    cells.append(code([
        "# LoRA vs BERT\n",
        "_bert_mp = os.path.join(_output_dir, 'bert_metrics.json')\n",
        "_bert_acc = 0.918; _bert_params = 102269186\n",
        "if os.path.exists(_bert_mp):\n",
        "    with open(_bert_mp) as f: _bm = json.load(f)\n",
        "    _bert_acc = _bm.get('accuracy', _bert_acc)\n",
        "    _bert_params = _bm.get('model_params', _bert_params)\n",
        "lora_total_params = sum(p.numel() for p in lora_model.parameters())\n",
        "print(f'BERT: acc={_bert_acc:.4f}, params={_bert_params:,}')\n",
        "print(f'LoRA: acc={lora_accuracy:.4f}, trainable={lora_pct:.4f}%')\n",
        "print(f'Diff: {(lora_accuracy-_bert_acc)*100:+.1f}pp')",
    ]))

    # Export lora_metrics
    cells.append(code([
        "# Export lora_metrics.json\n",
        "_lora_report = classification_report(_lora_labels, _lora_preds, target_names=['neg', 'pos'], output_dict=True)\n",
        "lora_metrics = {\n",
        "    'dataset': 'ChnSentiCorp', 'data_source': _data_source,\n",
        "    'accuracy': round(float(lora_accuracy), 4), 'f1_weighted': round(float(lora_f1), 4),\n",
        "    'training_time': round(lora_training_time, 1),\n",
        "    'model_params': lora_total_params, 'trainable_params': lora_trainable,\n",
        "    'trainable_pct': round(lora_pct, 4), 'lora_rank': 8,\n",
        "    'train_size': len(_train_texts), 'test_size': len(_test_texts), 'seed': _seed,\n",
        "    'hyperparams': {'model': 'bert-base-chinese', 'method': 'LoRA',\n",
        "        'learning_rate': 1e-3, 'epochs': 3, 'batch_size': 32,\n",
        "        'lora_r': 8, 'lora_alpha': 16, 'lora_dropout': 0.1,\n",
        "        'target_modules': ['query', 'value'], 'task_type': 'SEQ_CLS'},\n",
        "    'classification_report': _lora_report,\n",
        "}\n",
        "with open(os.path.join(_output_dir, 'lora_metrics.json'), 'w', encoding='utf-8') as f:\n",
        "    json.dump(lora_metrics, f, indent=2, ensure_ascii=False)\n",
        "print('lora_metrics.json saved')",
    ]))

    # 7. Comprehensive comparison
    cells.append(md([
        "---\n", "\n",
        "## 7. 综合方法对比\n", "\n",
        "5 方法全面对比：NB/SVM、TextCNN、BiLSTM+Attn、BERT、LoRA",
    ]))

    cells.append(code([
        "# Load all metrics\n",
        "def _lj(path, default=None):\n",
        "    if os.path.exists(path):\n",
        "        with open(path, 'r', encoding='utf-8') as f: return json.load(f)\n",
        "    return default or {}\n",
        "_bm = _lj(os.path.join(_output_dir, 'baseline_metrics.json'))\n",
        "_dm = _lj(os.path.join(_output_dir, 'dl_metrics.json'))\n",
        "_btm = _lj(os.path.join(_output_dir, 'bert_metrics.json'), {'accuracy': 0.918, 'model_params': 102269186, 'f1_weighted': 0.918})\n",
        "_lm = _lj(os.path.join(_output_dir, 'lora_metrics.json'))\n",
        "methods = []\n",
        "if _bm and 'models' in _bm:\n",
        "    _nb = _bm['models'].get('MultinomialNB', {})\n",
        "    methods.append({'name': 'MultinomialNB', 'accuracy': _nb.get('accuracy', 0), 'f1': _nb.get('f1_weighted', 0), 'params': 0, 'train_size': _bm.get('train_size', 9600)})\n",
        "    _svm = _bm['models'].get('LinearSVC', {})\n",
        "    methods.append({'name': 'LinearSVC', 'accuracy': _svm.get('accuracy', 0), 'f1': _svm.get('f1_weighted', 0), 'params': 0, 'train_size': _bm.get('train_size', 9600)})\n",
        "if _dm and 'models' in _dm:\n",
        "    _tc = _dm['models'].get('TextCNN', {})\n",
        "    methods.append({'name': 'TextCNN', 'accuracy': _tc.get('accuracy', 0), 'f1': _tc.get('f1_weighted', 0), 'params': _tc.get('parameters', 0), 'train_size': _dm.get('train_size', 9600)})\n",
        "    _bl = _dm['models'].get('BiLSTM+Attention', _dm['models'].get('BiLSTM_Attention', {}))\n",
        "    methods.append({'name': 'BiLSTM+Attn', 'accuracy': _bl.get('accuracy', 0), 'f1': _bl.get('f1_weighted', 0), 'params': _bl.get('parameters', 0), 'train_size': _dm.get('train_size', 9600)})\n",
        "methods.append({'name': 'BERT Full', 'accuracy': _btm.get('accuracy', 0.918), 'f1': _btm.get('f1_weighted', 0.918), 'params': _btm.get('model_params', 102269186), 'train_size': _btm.get('train_size', 2000)})\n",
        "methods.append({'name': 'LoRA(r=8)', 'accuracy': _lm.get('accuracy', lora_accuracy), 'f1': _lm.get('f1_weighted', lora_f1), 'params': _lm.get('model_params', lora_total_params), 'train_size': _lm.get('train_size', 2000), 'trainable': _lm.get('trainable_params', lora_trainable)})\n",
        "print('=== 5-Method Comparison ===')\n",
        "for m in methods:\n",
        "    ps = str(m.get('params',0)) if m.get('params',0)>0 else 'N/A'\n",
        "    print('  %-16s acc=%.4f f1=%.4f params=%s' % (m.get('name',''), m.get('accuracy',0), m.get('f1',0), ps))\n",
    ]))

    # 4 comparison figures
    cells.append(code([
        "# Fig1: Accuracy & F1 bars\n",
        "_colors = ['#78909C', '#8D6E63', '#42A5F5', '#AB47BC', '#66BB6A', '#EF5350']\n",
        "_ns = [m['name'] for m in methods]; _as = [m['accuracy'] for m in methods]; _fs = [m['f1'] for m in methods]\n",
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))\n",
        "bars = axes[0].barh(_ns, _as, color=_colors[:len(_ns)], edgecolor='#333', lw=0.8)\n",
        "axes[0].set_xlabel('Accuracy'); axes[0].set_title('Accuracy comparison', fontweight='bold'); axes[0].set_xlim(0.8, 1.0)\n",
        "for b, a in zip(bars, _as): axes[0].text(b.get_width()+0.002, b.get_y()+b.get_height()/2, f'{a:.4f}', va='center', fontsize=9, fontweight='bold')\n",
        "bars2 = axes[1].barh(_ns, _fs, color=_colors[:len(_ns)], edgecolor='#333', lw=0.8)\n",
        "axes[1].set_xlabel('F1'); axes[1].set_title('F1 comparison', fontweight='bold'); axes[1].set_xlim(0.8, 1.0)\n",
        "for b, f in zip(bars2, _fs): axes[1].text(b.get_width()+0.002, b.get_y()+b.get_height()/2, f'{f:.4f}', va='center', fontsize=9, fontweight='bold')\n",
        "plt.tight_layout()\n",
        "plt.savefig(os.path.join(_fig_dir, '92_method_accuracy_f1.png'), dpi=150, bbox_inches='tight'); plt.close()",
    ]))

    cells.append(code([
        "# Fig2: Params / Trainable%\n",
        "_pn = [m['name'] for m in methods if m['params']>0]\n",
        "_pv = [m['params']/1e6 for m in methods if m['params']>0]\n",
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))\n",
        "if _pv:\n",
        "    axes[0].barh(_pn, _pv, color=['#42A5F5','#AB47BC','#66BB6A','#EF5350'][:len(_pn)], edgecolor='#333', lw=0.8)\n",
        "    axes[0].set_xlabel('Params (M)'); axes[0].set_title('Parameter count', fontweight='bold')\n",
        "axes[1].bar(['BERT Full', 'LoRA(r=8)'], [100.0, lora_pct], color=['#66BB6A','#EF5350'], edgecolor='#333', lw=1.2)\n",
        "axes[1].set_ylabel('Trainable %'); axes[1].set_title('Trainable parameter %', fontweight='bold')\n",
        "plt.tight_layout()\n",
        "plt.savefig(os.path.join(_fig_dir, '92_method_params_vram.png'), dpi=150, bbox_inches='tight'); plt.close()",
    ]))

    cells.append(code([
        "# Fig3: Radar chart\n",
        "_rm = [m for m in methods if m['accuracy']>0]\n",
        "_mp = max((m['params'] for m in methods if m['params']>0), default=1)\n",
        "cats = ['Accuracy', 'F1', 'Param Eff', 'Data Eff']\n",
        "N = len(cats); ang = [n/float(N)*2*np.pi for n in range(N)] + [0]\n",
        "fig, ax = plt.subplots(figsize=(8,8), subplot_kw=dict(polar=True))\n",
        "for i, m in enumerate(_rm):\n",
        "    pe = 1.0-(m['params']/_mp) if m['params']>0 else 0.5\n",
        "    de = min(m['accuracy']/max(m['train_size'],1)*1000/0.5, 1.0)\n",
        "    vals = [m['accuracy'], m['f1'], pe, de, m['accuracy']]\n",
        "    ax.plot(ang, vals, 'o-', lw=2, label=m['name'], color=_colors[i%len(_colors)])\n",
        "    ax.fill(ang, vals, alpha=0.1, color=_colors[i%len(_colors)])\n",
        "ax.set_xticks(ang[:-1]); ax.set_xticklabels(cats); ax.set_ylim(0, 1.05)\n",
        "ax.set_title('Multi-dimensional comparison', fontweight='bold', pad=20)\n",
        "ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))\n",
        "plt.savefig(os.path.join(_fig_dir, '92_method_radar.png'), dpi=150, bbox_inches='tight'); plt.close()",
    ]))

    cells.append(code([
        "# Fig4: Efficiency scatter\n",
        "fig, ax = plt.subplots(figsize=(10, 7))\n",
        "for i, m in enumerate(methods):\n",
        "    sz = max(m['params']/1e5, 50) if m['params']>0 else 30\n",
        "    ax.scatter(m['train_size'], m['accuracy'], s=sz, color=_colors[i%len(_colors)], edgecolors='#333', lw=1, zorder=3, label=m['name'])\n",
        "    ax.annotate(m['name'], (m['train_size'], m['accuracy']), xytext=(10,5), textcoords='offset points', fontsize=9)\n",
        "ax.set_xlabel('Training Data Size'); ax.set_ylabel('Accuracy')\n",
        "ax.set_title('Accuracy vs Training Data (bubble=params)', fontweight='bold')\n",
        "ax.axhline(y=0.9, color='gray', ls='--', lw=1, alpha=0.5); ax.legend(fontsize=9); ax.grid(alpha=0.3)\n",
        "plt.savefig(os.path.join(_fig_dir, '92_method_efficiency.png'), dpi=150, bbox_inches='tight'); plt.close()",
    ]))

    # Export comparison_metrics
    cells.append(code([
        "# Export comparison_metrics.json\n",
        "comp = {'dataset': 'ChnSentiCorp', 'methods': []}\n",
        "for m in methods:\n",
        "    e = {'name': m['name'], 'accuracy': m['accuracy'], 'f1_weighted': m['f1'], 'params': m['params'], 'train_size': m['train_size']}\n",
        "    if 'trainable' in m: e['trainable_params'] = m['trainable']\n",
        "    comp['methods'].append(e)\n",
        "with open(os.path.join(_output_dir, 'comparison_metrics.json'), 'w', encoding='utf-8') as f:\n",
        "    json.dump(comp, f, indent=2, ensure_ascii=False)\n",
        "print(f'comparison_metrics.json saved ({len(methods)} methods)')",
    ]))

    # 8. Training tips
    cells.append(md([
        "---\n", "\n",
        "## 8. 训练技巧 T13-4\n", "\n",
        "> | 参数 | 推荐值 | 说明 |\n",
        "> |------|--------|------|\n",
        "> | LoRA rank | 8-16 | 分类 8 足够 |\n",
        "> | lora_alpha | 2*r | 缩放因子 |\n",
        "> | LR | 1e-3~5e-3 | 比全参数大 |\n",
        "> | Epochs | 3-5 | LoRA 不易过拟合 |\n",
        "> | target_modules | attention | BERT: query+value |",
    ]))

    # 9. Pitfalls
    cells.append(md([
        "---\n", "\n",
        "## 9. 常见误区\n", "\n",
        "1. target_modules=['q_proj','v_proj'] -> BERT 用 ['query','value']\n", "\n",
        "2. LoRA LR=2e-5 -> 应该用 1e-3~5e-3\n", "\n",
        "3. 直接部署 peft 模型 -> 先 merge_and_unload()\n", "\n",
        "4. 忘记 task_type -> 必须 TaskType.SEQ_CLS",
    ]))

    cells.append(code([
        "# Pitfall demonstrations\n",
        "print('=== LoRA Pitfalls ===')\n",
        "print('#1: BERT use target_modules=[query,value], NOT [q_proj,v_proj]')\n",
        "print('#2: LoRA LR=1e-3, NOT 2e-5')\n",
        "print('#3: Always merge_and_unload() before deployment')\n",
        "print('#4: Always set task_type=TaskType.SEQ_CLS for classification')",
    ]))

    # 10. Exercises + summary
    cells.append(md([
        "---\n", "\n",
        "## 10. 练习 + 小结\n", "\n",
        "### 练习 1：LoRA rank 敏感性\n", "\n",
        "对比 r=4, 8, 16。\n", "\n",
        "### 练习 2：target_modules 验证\n", "\n",
        "验证错误 target_modules 导致 LoRA 不生效。",
    ]))

    cells.append(code([
        "# Exercise 1: LoRA rank sensitivity\n",
        "print('=== Exercise 1: LoRA Rank Sensitivity ===')\n",
        "for r in [4, 8, 16]:\n",
        "    base = BertForSequenceClassification.from_pretrained('bert-base-chinese', num_labels=2)\n",
        "    cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=r, lora_alpha=2*r, lora_dropout=0.1, target_modules=['query','value'], bias='none')\n",
        "    lm = get_peft_model(base, cfg)\n",
        "    tr = sum(p.numel() for p in lm.parameters() if p.requires_grad)\n",
        "    tt = sum(p.numel() for p in lm.parameters())\n",
        "    print(f'  r={r}: trainable={tr:,} ({100*tr/tt:.4f}%)')\n",
        "    del base, lm; gc.collect()\n",
        "print('Exercise 1 completed')",
    ]))

    cells.append(code([
        "# Exercise 2: Wrong target_modules\n",
        "print('=== Exercise 2: Wrong target_modules ===')\n",
        "base_c = BertForSequenceClassification.from_pretrained('bert-base-chinese', num_labels=2)\n",
        "cfg_c = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, target_modules=['query','value'], bias='none')\n",
        "lm_c = get_peft_model(base_c, cfg_c)\n",
        "tr_c = sum(p.numel() for p in lm_c.parameters() if p.requires_grad)\n",
        "print(f'Correct [query,value]: trainable={tr_c:,}')\n",
        "base_w = BertForSequenceClassification.from_pretrained('bert-base-chinese', num_labels=2)\n",
        "try:\n",
        "    cfg_w = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, target_modules=['q_proj','v_proj'], bias='none')\n",
        "    lm_w = get_peft_model(base_w, cfg_w)\n",
        "    tr_w = sum(p.numel() for p in lm_w.parameters() if p.requires_grad)\n",
        "    print(f'Wrong [q_proj,v_proj]: trainable={tr_w:,}')\n",
        "except Exception as e:\n",
        "    print(f'Wrong [q_proj,v_proj]: Error - {e}')\n",
        "del base_c, lm_c, base_w; gc.collect()\n",
        "print('Exercise 2 completed')",
    ]))

    cells.append(code([
        "print('NB92 LoRA + Method Comparison complete!')\n",
        "print(f'  LoRA Accuracy: {lora_accuracy:.4f}')\n",
        "print(f'  LoRA F1: {lora_f1:.4f}')\n",
        "print(f'  Trainable%: {lora_pct:.4f}%')",
    ]))

    return cells
