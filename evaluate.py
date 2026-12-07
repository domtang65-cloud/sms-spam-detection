import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Windows 中文字体：matplotlib 默认 DejaVu Sans 没有中文字形，不设置就会全是方块
_cjk_fonts = ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi', 'FangSong']
_available = {f.name for f in font_manager.fontManager.ttflist}
for _f in _cjk_fonts:
    if _f in _available:
        plt.rcParams['font.sans-serif'] = [_f]
        break
plt.rcParams['axes.unicode_minus'] = False  # 负号正常显示

from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             precision_recall_curve, confusion_matrix,
                             ConfusionMatrixDisplay)


def evaluate(name, y_true, y_prob, threshold=0.5, save_dir='results'):
    """统一评估：y_prob 是 spam 类的概率"""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    res = {
        'model': name,
        'threshold': threshold,
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_true, y_prob),
        'pr_auc': average_precision_score(y_true, y_prob),
    }
    print(f'\n=== {name} (阈值={threshold}) ===')
    for k, v in res.items():
        if k not in ('model', 'threshold'):
            print(f'  {k:10s}: {v:.4f}')
    return res


def plot_pr_curve(y_true, y_prob, name, save_path='results/pr_curve.png'):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f'{name} (AP={ap:.3f})')
    plt.axhline(y_true.mean(), ls='--', c='gray', label='随机基线')
    plt.xlabel('Recall'); plt.ylabel('Precision')
    plt.title('PR 曲线（spam 为正类）')
    plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print('PR 曲线已保存:', save_path)


def plot_cm(y_true, y_pred, name, save_path='results/confusion_matrix.png'):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=['ham', 'spam']).plot(ax=ax, cmap='Blues')
    plt.title(f'{name} 混淆矩阵')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print('混淆矩阵已保存:', save_path)