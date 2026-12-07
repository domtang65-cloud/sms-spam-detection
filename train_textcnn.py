import re
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from evaluate import evaluate, plot_pr_curve

SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('设备:', device)

# ---------- 1. 分词与词表 ----------
def tokenize(text):
    return re.findall(r"[a-z0-9']+", str(text).lower())

df = pd.read_csv('data/clean_spam.csv')
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, stratify=df['label'], random_state=SEED
)

counter = Counter()
for t in X_train:
    counter.update(tokenize(t))
vocab = {'<PAD>': 0, '<UNK>': 1}
for w, c in counter.most_common(5000):
    if c >= 2:
        vocab[w] = len(vocab)
print('词表大小:', len(vocab))

MAX_LEN = 50
def encode(text):
    ids = [vocab.get(w, 1) for w in tokenize(text)][:MAX_LEN]
    return ids + [0] * (MAX_LEN - len(ids))

class SpamDS(Dataset):
    def __init__(self, texts, labels):
        self.X = [encode(t) for t in texts]
        self.y = [int(l) for l in labels]
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return torch.tensor(self.X[i]), torch.tensor(self.y[i], dtype=torch.float)

train_loader = DataLoader(SpamDS(X_train, y_train), batch_size=64, shuffle=True)
test_loader = DataLoader(SpamDS(X_test, y_test), batch_size=128, shuffle=False)

# ---------- 2. 模型 ----------
class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=100, num_channels=100, kernel_sizes=(2, 3, 4), dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_channels, k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)    # 正则化：训练时随机屏蔽部分特征
        self.fc = nn.Linear(num_channels * len(kernel_sizes), 1)

    def forward(self, x):
        # x: [B, L] -> emb: [B, L, E] -> transpose: [B, E, L]
        e = self.emb(x).transpose(1, 2)
        pools = []
        for conv in self.convs:
            c = torch.relu(conv(e))          # [B, C, L-k+1]
            pools.append(c.max(dim=2).values)  # 沿句长最大池化 -> [B, C]
        out = torch.cat(pools, dim=1)         # [B, 3C]
        out = self.dropout(out)               # 只在训练时生效，eval() 时自动关闭
        return self.fc(out).squeeze(1)        # [B]

model = TextCNN(len(vocab)).to(device)

# 不均衡处理：给 spam 类更高权重（neg/pos ≈ 6）
neg = (y_train == 0).sum(); pos = (y_train == 1).sum()
pos_weight = torch.tensor([neg / pos], device=device)
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)  # L2 正则化，惩罚大权重

# ---------- 3. 训练 ----------
EPOCHS = 5   # 从 10 减到 5：loss 3 轮后就接近 0，后面几轮纯属背训练集
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        total_loss += loss.item() * len(xb)
    print(f'epoch {epoch:2d}/{EPOCHS}  loss={total_loss/len(X_train):.4f}')

# ---------- 4. 评估 ----------
model.eval()
probs = []
with torch.no_grad():
    for xb, _ in test_loader:
        p = torch.sigmoid(model(xb.to(device))).cpu().numpy()
        probs.extend(p)
probs = np.array(probs)

evaluate('TextCNN', y_test, probs)
plot_pr_curve(y_test, probs, 'TextCNN', 'results/pr_curve_textcnn.png')
np.save('results/proba_textcnn.npy', probs)   # 供第 6 章三模型对比使用

torch.save({'state_dict': model.state_dict(), 'vocab': vocab, 'max_len': MAX_LEN},
           'models/textcnn.pt')
print('模型已保存: models/textcnn.pt')