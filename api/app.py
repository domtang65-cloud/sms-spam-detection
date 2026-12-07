import os

# 必须在 import transformers 之前：本地已有模型，绝不去 HF 联网
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import joblib
import torch
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = Flask(__name__)
CORS(app)

# 用 __file__ 算绝对路径：PyCharm 默认把工作目录设成 api/，相对路径会找不到模型，
# transformers 随即把 'models/bert_model' 当成 HF 仓库名去联网，卡在 WinError 10060。
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 最终选型：BERT（recall 0.9847，漏放 2/131）；保留 NB 作为高 QPS 降级方案
# 切换：启动时设环境变量 MODEL_MODE=nb 即可
MODEL_MODE = os.getenv('MODEL_MODE', 'bert').lower()
THRESHOLD = float(os.getenv('SPAM_THRESHOLD', '0.5'))  # 正式上线用验证集调出的阈值

if MODEL_MODE == 'bert':
    MODEL_DIR = os.path.join(BASE_DIR, 'models', 'bert_model')
    print('加载 BERT:', MODEL_DIR)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    torch.set_num_threads(4)

    def predict_proba(texts):
        enc = tok(texts, truncation=True, padding=True,
                  max_length=128, return_tensors='pt')
        with torch.no_grad():
            return model(**enc).logits.softmax(-1)[:, 1].numpy().tolist()
else:
    NB_PATH = os.path.join(BASE_DIR, 'models', 'nb_model.pkl')
    print('加载 NB:', NB_PATH)
    model = joblib.load(NB_PATH)

    def predict_proba(texts):
        return model.predict_proba(texts)[:, 1].tolist()

@app.route('/', methods=['GET'])
def index():
    # 浏览器打开 http://127.0.0.1:5000/ 直接进前端演示页
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), 'index.html')

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model': MODEL_MODE})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json() or {}
    text = data.get('text', '')
    if not isinstance(text, str) or not text.strip():
        return jsonify({'error': 'text 不能为空'}), 400

    proba = float(predict_proba([text])[0])
    label = 'spam' if proba >= THRESHOLD else 'ham'
    return jsonify({
        'label': label,
        'spam_probability': round(proba, 4),
        'threshold': THRESHOLD,
        'model': MODEL_MODE
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)