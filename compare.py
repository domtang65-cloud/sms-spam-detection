import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, average_precision_score
from evaluate import evaluate, plot_cm

df = pd.read_csv('data/clean_spam.csv')
_, X_test, _, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, stratify=df['label'], random_state=42
)
y_test = np.array(y_test)
results, probs_dict = [], {}

# --- NB ---
nb = joblib.load('models/nb_model.pkl')
p_nb = nb.predict_proba(X_test)[:, 1]
results.append(evaluate('TF-IDF+NB', y_test, p_nb))
probs_dict['TF-IDF+NB'] = p_nb

# --- TextCNN / BERT：读第 4、5 章训练脚本保存的概率 ---
for name, path in [('TextCNN', 'results/proba_textcnn.npy'),
                   ('BERT', 'results/proba_bert.npy')]:
    try:
        p = np.load(path)
        results.append(evaluate(name, y_test, p))
        probs_dict[name] = p
    except FileNotFoundError:
        print(f'跳过 {name}：请先跑完对应训练脚本')

out = pd.DataFrame(results)
out.to_csv('results/comparison.csv', index=False)
print('\n对比表:\n', out.to_string(index=False))

# 三模型合一的 PR 曲线（答辩第 5 页直接用这张图）
plt.figure(figsize=(7, 5))
for name, p in probs_dict.items():
    prec, rec, _ = precision_recall_curve(y_test, p)
    ap = average_precision_score(y_test, p)
    plt.plot(rec, prec, label=f'{name} (AP={ap:.3f})')
plt.axhline(y_test.mean(), ls='--', c='gray', label='随机基线')
plt.xlabel('Recall'); plt.ylabel('Precision')
plt.title('三模型 PR 曲线对比（spam 为正类）')
plt.legend(); plt.grid(alpha=.3)
plt.tight_layout()
plt.savefig('results/pr_curve.png', dpi=150)
plt.close()
print('三模型 PR 曲线已保存: results/pr_curve.png')

# 按 PR-AUC 选最佳模型，画它的混淆矩阵
best_name = max(results, key=lambda r: r['pr_auc'])['model']
best_p = probs_dict[best_name]
plot_cm(y_test, (best_p >= 0.5).astype(int), best_name)
print(f'最佳模型（按 PR-AUC）: {best_name}')