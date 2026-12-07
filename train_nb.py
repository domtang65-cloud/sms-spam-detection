import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from evaluate import evaluate, plot_pr_curve, plot_cm

df = pd.read_csv('data/clean_spam.csv')

# 分层抽样：保持训练/测试的类别比例一致（不均衡任务必做）
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, stratify=df['label'], random_state=42
)
print('训练/测试:', len(X_train), len(X_test))
print('测试集 spam 占比:', y_test.mean().round(4))

# TF-IDF + 朴素贝叶斯，做成 Pipeline 一起保存
pipe = Pipeline([
    ('tfidf', TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
    ('clf', MultinomialNB(alpha=0.1))
])
pipe.fit(X_train, y_train)

proba = pipe.predict_proba(X_test)[:, 1]   # 取 spam 类概率
res = evaluate('TF-IDF+NB', y_test, proba)
plot_pr_curve(y_test, proba, 'TF-IDF+NB')

joblib.dump(pipe, 'models/nb_model.pkl')
print('模型已保存: models/nb_model.pkl')

# 顺手验证：全预测 ham 的准确率（用来凸显不均衡陷阱）
print('全预测 ham 的准确率:', (1 - y_test.mean()).round(4))