# -*- coding: utf-8 -*-
"""TCN（时序卷积）参赛模型：吃"过去 L 个观测"的特征序列，输出方向概率。

为什么值得单独做：XGB/CatBoost 只看到**一个时点**的特征快照；趋势的持续/加速/反转
本质上是时间关系，树模型只能靠几阶差分间接表达。TCN 用膨胀因果卷积在时间维上建模，
并且天然满足因果性（只看 ≤ t）。

实现要点（都对得上协议）：
  · **因果序列**：每行的输入是"同一只股票最近的 L 个面板观测"，不含该行之后的任何数据；
    历史不足 L 个时用**最早那个观测重复补齐**（不引入未来）。
  · 卷积全部 `padding='causal'` + 左填充，感受野覆盖 L。
  · 验证用第 1 段标定集（`cal`），训练早停只看它，**测试段永不参与**。
  · 输入用截面分位特征（0~1），神经网络对尺度敏感，rank 化能让各时点可比。

用法（由 `prediction_v2.experiments.model_benchmark` 调用）：
    from prediction_v2.models.tcn_model import TCNWrap
    m = TCNWrap(kind="clf", n_class=2, L=12, epochs=6)
    _, p = m.fit_predict(X, y, Xte, seq_tr=..., seq_te=...)
"""
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_seq_index(didx, jidx, L=12):
    """给每一行算出它在**同股历史**里的前 L 个行号（因果关系）。

    返回 (n, L) int64：第 k 列是"倒数第 L-k 个观测"的行号；不足则重复最早那个。
    """
    n = len(didx)
    out = np.empty((n, L), dtype=np.int64)
    order = np.lexsort((didx, jidx))              # 先按股票、再按时点排序
    sidx = jidx[order]
    if n:
        bounds = np.flatnonzero(np.r_[True, sidx[1:] != sidx[:-1]])
        for b0, b1 in zip(bounds, np.r_[bounds[1:], n]):
            rows = order[b0:b1]
            m = len(rows)
            for k, r in enumerate(rows):
                lo = max(0, k - L + 1)
                seq = rows[lo:k + 1]
                if len(seq) < L:                  # 前面补最早那个观测
                    seq = np.r_[np.full(L - len(seq), seq[0]), seq]
                out[r] = seq
    return out


class _CausalBlock(nn.Module):
    def __init__(self, cin, cout, k=3, d=1, drop=0.1):
        super().__init__()
        self.pad = (k - 1) * d
        self.c1 = nn.Conv1d(cin, cout, k, dilation=d)
        self.c2 = nn.Conv1d(cout, cout, k, dilation=d)
        self.n1 = nn.BatchNorm1d(cout)
        self.n2 = nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(drop)

    def forward(self, x):                          # x: (B, C, T)
        y = self.c1(F.pad(x, (self.pad, 0)))
        y = self.drop(F.relu(self.n1(y)))
        y = self.c2(F.pad(y, (self.pad, 0)))
        y = self.drop(F.relu(self.n2(y)))
        return x + y if x.shape[1] == y.shape[1] else y


class TCNNet(nn.Module):
    def __init__(self, nin, n_class=2, ch=64, drop=0.15):
        super().__init__()
        self.inp = nn.Conv1d(nin, ch, 1)
        self.b1 = _CausalBlock(ch, ch, 3, 1, drop)
        self.b2 = _CausalBlock(ch, ch, 3, 2, drop)
        self.b3 = _CausalBlock(ch, ch, 3, 4, drop)
        self.head = nn.Sequential(nn.Linear(ch * 2, 64), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(64, n_class))

    def forward(self, x):                          # x: (B, T, C)
        h = x.transpose(1, 2)                      # (B, C, T)
        h = self.inp(h)
        h = self.b3(self.b2(self.b1(h)))
        last = h[:, :, -1]                         # 因果：最后一位就是 t
        mean = h.mean(dim=2)
        return self.head(torch.cat([last, mean], dim=1))


class TCNWrap:
    """与 `SkModel` 同接口，但需要额外的序列下标（由调用方按同一套行顺序生成）。"""

    name = "tcn"

    def __init__(self, kind="clf", n_class=2, seed=0, L=12, epochs=6, ch=64,
                 lr=2e-3, batch=2048, drop=0.15, device=None):
        self.kind = kind
        self.n_class = int(n_class)
        self.seed = int(seed)
        self.L = int(L)
        self.epochs = int(epochs)
        self.ch = int(ch)
        self.lr = float(lr)
        self.batch = int(batch)
        self.drop = float(drop)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_tr = self.seq_cal = self.seq_te = None
        self._seq_all = None
        self._didx = self._jidx = None
        self._net = None
        self._Xc = None

    # 由实验脚本注入：整块面板的 (didx, jidx)，用来按行号取序列
    def set_index(self, didx, jidx, tree="global"):
        self._didx, self._jidx = didx, jidx
        self._seq_all = build_seq_index(didx, jidx, self.L)
        return self

    def predict_rows(self, rows):
        """用最近一次 `fit_rows` 训练好的网络，预测指定面板行。"""
        if self._net is None:
            raise RuntimeError("还没有训练过")
        self._net.eval()
        rows = np.asarray(rows, dtype=np.int64)
        out, bs = [], self.batch * 4
        with torch.no_grad():
            for b0 in range(0, len(rows), bs):
                sel = rows[b0:b0 + bs]
                xb = torch.from_numpy(np.ascontiguousarray(self._Xc[self._seq_all[sel]])).float().to(self.device)
                out.append(self._net(xb).cpu().numpy())
        z = np.concatenate(out) if out else np.zeros((0, self.n_class))
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def fit_rows(self, Xfull, y, rows_tr, rows_cal=(), rows_te=()):
        """在**整块面板** Xfull 上训练，直接给出 `rows_te` 这些行的概率。

        序列下标是面板行号，所以必须用 Xfull 索引；传 X[tr] 这种子集数组会静默错位。
        """
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if self._seq_all is None:
            raise RuntimeError("先调用 set_index(didx, jidx)")
        S = self._seq_all
        # 树模型能吃 NaN，卷积不能 —— 一进来必须填平，否则第一轮 loss 就是 nan。
        # 输入是截面分位（0~1），所以中位数 0.5 是天然的缺省值。
        Xfull = np.clip(np.nan_to_num(np.asarray(Xfull, dtype=np.float32), nan=0.5,
                                      posinf=1.0, neginf=0.0), 0.0, 1.0)
        self._Xc = Xfull
        rows_tr = np.asarray(rows_tr, dtype=np.int64)
        rows_cal = np.asarray(rows_cal, dtype=np.int64)
        rows_te = np.asarray(rows_te, dtype=np.int64)
        net = TCNNet(Xfull.shape[1], self.n_class, self.ch, self.drop).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        lossf = nn.CrossEntropyLoss()

        def _fwd(rows, bs):
            out = []
            with torch.no_grad():
                for b0 in range(0, len(rows), bs):
                    sel = rows[b0:b0 + bs]
                    xb = torch.from_numpy(np.ascontiguousarray(Xfull[S[sel]])).float().to(self.device)
                    out.append(net(xb).cpu().numpy())
            return np.concatenate(out) if out else np.zeros((0, self.n_class))

        best, best_state = -1.0, None
        for ep in range(self.epochs):
            net.train()
            perm = np.random.permutation(len(rows_tr))
            tot, cnt = 0.0, 0
            for b0 in range(0, len(perm), self.batch):
                sel = rows_tr[perm[b0:b0 + self.batch]]
                xb = torch.from_numpy(np.ascontiguousarray(Xfull[S[sel]])).float().to(self.device)
                yb = torch.from_numpy(y[sel].astype(np.int64)).to(self.device)
                opt.zero_grad()
                loss = lossf(net(xb), yb)
                loss.backward()
                opt.step()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                tot += float(loss.detach()) * len(sel)
                cnt += len(sel)
            msg = f"    ep{ep+1} loss {tot/max(1,cnt):.4f}"
            if len(rows_cal) > 500:
                net.eval()
                pred = _fwd(rows_cal, self.batch * 4).argmax(1)
                acc = float(np.mean(pred == y[rows_cal]))
                msg += f" calAcc {acc:.4f}"
                if acc > best:
                    best = acc
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            print(msg, flush=True)
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self._net = net
        logit = _fwd(rows_te, self.batch * 4)
        z = np.exp(logit - logit.max(axis=1, keepdims=True))
        return net, z / z.sum(axis=1, keepdims=True)

class _TCNRegNet(nn.Module):
    """多任务回归头：一次输出 H 个节点的累计收益（共享同一个时序编码器）。"""

    def __init__(self, nin, H, ch=64, drop=0.15):
        super().__init__()
        self.inp = nn.Conv1d(nin, ch, 1)
        self.b1 = _CausalBlock(ch, ch, 3, 1, drop)
        self.b2 = _CausalBlock(ch, ch, 3, 2, drop)
        self.b3 = _CausalBlock(ch, ch, 3, 4, drop)
        self.head = nn.Sequential(nn.Linear(ch * 2, 128), nn.ReLU(), nn.Dropout(drop),
                                  nn.Linear(128, H))

    def forward(self, x):
        h = x.transpose(1, 2)
        h = self.inp(h)
        h = self.b3(self.b2(self.b1(h)))
        return self.head(torch.cat([h[:, :, -1], h.mean(dim=2)], dim=1))


class TCNRegWrap:
    """路径回归版 TCN：输入过去 L 个观测的特征序列，输出 H 个节点的累计绝对收益。

    目标量级很小（对数收益 ~0.01~0.2），直接 MSE 会被数值淹没，所以训练时**乘以 100**
    per-行标准化，预测完再除回去。损失用 Huber（对极端值比 MSE 稳）。
    """

    name = "tcn_reg"

    def __init__(self, seed=0, H=20, L=12, epochs=14, ch=64, lr=2e-3, batch=2048,
                 drop=0.15, device=None):
        self.seed, self.H, self.L = int(seed), int(H), int(L)
        self.epochs, self.ch, self.lr, self.batch = int(epochs), int(ch), float(lr), int(batch)
        self.drop = float(drop)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._seq_all = None
        self._net = None
        self._Xc = None

    def set_index(self, didx, jidx):
        self._seq_all = build_seq_index(didx, jidx, self.L)
        return self

    def fit_rows(self, Xfull, Yfull, rows_tr, pred_idx=(), rows_cal=()):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if self._seq_all is None:
            raise RuntimeError("先调用 set_index(didx, jidx)")
        # 序列模型不能吃 NaN：截面分位特征用中位数 0.5 填，并夹到 [0,1]
        Xfull = np.clip(np.nan_to_num(np.asarray(Xfull, dtype=np.float32), nan=0.5,
                                      posinf=1.0, neginf=0.0), 0.0, 1.0)
        self._Xc = Xfull
        S = self._seq_all
        rows_tr = np.asarray(rows_tr, dtype=np.int64)
        pred_idx = np.asarray(pred_idx, dtype=np.int64)
        keep = np.isfinite(Yfull[rows_tr]).all(axis=1)
        rows_tr = rows_tr[keep]
        Ytr = (np.asarray(Yfull, dtype=np.float32)[rows_tr] * 100.0)
        net = _TCNRegNet(Xfull.shape[1], self.H, self.ch, self.drop).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        lossf = nn.HuberLoss(delta=1.0)

        def _fwd(rows, bs):
            out = []
            with torch.no_grad():
                for b0 in range(0, len(rows), bs):
                    sel = rows[b0:b0 + bs]
                    xb = torch.from_numpy(np.ascontiguousarray(Xfull[S[sel]])).float().to(self.device)
                    out.append(net(xb).cpu().numpy())
            return np.concatenate(out) if out else np.zeros((0, self.H))

        ymean = Ytr.mean(axis=0, keepdims=True)
        ystd = Ytr.std(axis=0, keepdims=True) + 1e-6
        for ep in range(self.epochs):
            net.train()
            perm = np.random.permutation(len(rows_tr))
            tot, cnt = 0.0, 0
            for b0 in range(0, len(perm), self.batch):
                sel = rows_tr[perm[b0:b0 + self.batch]]
                xb = torch.from_numpy(np.ascontiguousarray(Xfull[S[sel]])).float().to(self.device)
                yb = torch.from_numpy((Ytr[perm[b0:b0 + self.batch]] - ymean) / ystd).float().to(self.device)
                opt.zero_grad()
                loss = lossf(net(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach()) * len(sel)
                cnt += len(sel)
            if ep % 4 == 0 or ep == self.epochs - 1:
                print(f"    ep{ep+1} loss {tot/max(1,cnt):.4f}", flush=True)
        net.eval()
        self._net = net
        return (_fwd(pred_idx, self.batch * 4) * ystd + ymean) / 100.0
