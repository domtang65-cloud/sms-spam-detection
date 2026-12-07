"""原始数据清洗：spam.csv -> clean_spam.csv（可从任意工作目录运行）。"""
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE_DIR, 'data', 'spam.csv')
OUT = os.path.join(BASE_DIR, 'data', 'clean_spam.csv')

df = pd.read_csv(RAW, encoding='latin-1')
df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'text'})

# 1) 统一标签为 0/1，spam=1（正类）
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# 2) 去掉空文本
n_before = len(df)
df = df.dropna(subset=['text'])
df = df[df['text'].astype(str).str.strip() != '']
print(f'去掉空文本: {n_before - len(df)} 条')

# 3) 去掉完全重复（text+label 同时重复）
n_before = len(df)
df = df.drop_duplicates(subset=['text', 'label']).reset_index(drop=True)
print(f'去掉重复: {n_before - len(df)} 条')

# 4) 检查冲突样本（同一段文本既标 ham 又标 spam）
conflict = df.groupby('text')['label'].nunique()
conflict = conflict[conflict > 1]
print(f'标签冲突文本数: {len(conflict)} 条')
# 冲突样本直接剔除，避免给模型噪声
df = df[~df['text'].isin(conflict.index)].reset_index(drop=True)

df.to_csv(OUT, index=False, encoding='utf-8')
print('清洗后:', df.shape)
print(df['label'].value_counts())
print('已保存:', OUT)