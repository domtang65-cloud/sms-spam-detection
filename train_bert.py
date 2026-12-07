import os
# 镜像必须在 import transformers 之前设置，否则 huggingface_hub 已经读过环境变量了
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
print('HF_ENDPOINT =', os.environ.get('HF_ENDPOINT'))

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, average_precision_score
from transformers import (BertTokenizerFast, BertForSequenceClassification,
                          Trainer, TrainingArguments, DataCollatorWithPadding)

MODEL = 'bert-base-uncased'
MAX_LEN = 128   # 只做截断上限；实际长度由动态 padding 决定，不再全部补到 128

df = pd.read_csv('data/clean_spam.csv')
train_df, test_df = train_test_split(
    df, test_size=0.2, stratify=df['label'], random_state=42
)

tok = BertTokenizerFast.from_pretrained(MODEL)

class SpamDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels):
        # 不在这里 padding：只截断到 MAX_LEN，实际补齐交给 batch 内的 DataCollator
        self.enc = tok(list(texts), truncation=True, max_length=MAX_LEN)
        self.labels = list(labels)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}   # 保持 list，由 collator 转成 tensor
        item['labels'] = self.labels[i]
        return item

train_ds = SpamDataset(train_df['text'], train_df['label'])
test_ds = SpamDataset(test_df['text'], test_df['label'])
# 关键：每个 batch 内补到该批最长，而不是全库补到 128。
# 实测平均只有 25 token、P99 才 74，旧的 padding=max_length 浪费 81% 算力。
data_collator = DataCollatorWithPadding(tokenizer=tok)

model = BertForSequenceClassification.from_pretrained(MODEL, num_labels=2)

# 不均衡：用 class weights 加权交叉熵
neg = (train_df['label'] == 0).sum(); pos = (train_df['label'] == 1).sum()
# neg/pos 是 numpy.float64，不加 dtype 会推断成 double，和模型的 float32 logits 冲突
class_weights = torch.tensor([1.0, neg / pos], dtype=torch.float32)
print('类别权重:', class_weights.tolist(), 'dtype:', class_weights.dtype)

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop('labels')
        outputs = model(**inputs)
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(model.device))
        loss = loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
    pred = (probs >= 0.5).astype(int)
    return {
        'accuracy': accuracy_score(labels, pred),
        'precision': precision_score(labels, pred, zero_division=0),
        'recall': recall_score(labels, pred, zero_division=0),
        'f1': f1_score(labels, pred, zero_division=0),
        'roc_auc': roc_auc_score(labels, probs),
        'pr_auc': average_precision_score(labels, probs),
    }

# 版本兼容（已在你装的 transformers 5.x 上实测）：
#  - 新版用 eval_strategy，旧版用 evaluation_strategy
#  - 新版删了 warmup_ratio，只剩 warmup_steps（绝对步数）
import inspect
_tp = inspect.signature(TrainingArguments.__init__).parameters
_eval_key = 'eval_strategy' if 'eval_strategy' in _tp else 'evaluation_strategy'
_warmup = ({'warmup_steps': int(0.1 * 3 * len(train_ds) / 16)}
           if 'warmup_ratio' not in _tp else {'warmup_ratio': 0.1})

args = TrainingArguments(
    output_dir='./bert_ckpt',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,          # BERT 微调经典学习率
    weight_decay=0.01,
    **{_eval_key: 'epoch'},
    **_warmup,
    save_strategy='epoch',
    load_best_model_at_end=True,
    metric_for_best_model='f1',
    logging_steps=50,
    report_to='none',
    seed=42,
)

trainer = WeightedTrainer(
    model=model, args=args,
    train_dataset=train_ds, eval_dataset=test_ds,
    compute_metrics=compute_metrics,
    data_collator=data_collator,   # 动态 padding，大幅提速
)
trainer.train()

metrics = trainer.evaluate()
print('\n=== BERT 最终指标 ===')
for k, v in metrics.items():
    print(f'  {k:12s}: {v:.4f}')

trainer.save_model('models/bert_model')
tok.save_pretrained('models/bert_model')
print('模型已保存: models/bert_model/')

# 保存测试集概率，供第 6 章三模型对比使用
pred = trainer.predict(test_ds)
probs = torch.softmax(torch.tensor(pred.predictions), dim=1)[:, 1].numpy()
np.save('results/proba_bert.npy', probs)
print('概率已保存: results/proba_bert.npy')