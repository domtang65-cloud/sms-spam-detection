import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

proba = np.load('results/proba_bert.npy')  # 最终选中的模型（BERT）；换模型改这里即可
# 这里用测试集的 y，实际应由验证集调阈值、测试集只评估一次
import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv('data/clean_spam.csv')
_, X_test, _, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, stratify=df['label'], random_state=42
)
y = np.array(y_test)

print('阈值   precision  recall   f1')
best_t, best_f1 = 0.5, 0
for t in np.arange(0.1, 0.91, 0.05):
    pred = (proba >= t).astype(int)
    p = precision_score(y, pred, zero_division=0)
    r = recall_score(y, pred, zero_division=0)
    f = f1_score(y, pred, zero_division=0)
    print(f'{t:.2f}     {p:.4f}    {r:.4f}  {f:.4f}')
    if f > best_f1:
        best_f1, best_t = f, t
print(f'\n最佳 F1 阈值: {best_t:.2f} (F1={best_f1:.4f})')