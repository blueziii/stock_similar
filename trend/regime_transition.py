# -*- coding: utf-8 -*-
"""未来状态怎么演变：显式持续时间的半马尔可夫链（semi-Markov）。

为什么不能直接用一阶马尔可夫
--------------------------
一阶链（"现在是上涨，下一根还是上涨的概率 0.9"）把"已经涨了多久"完全丢掉，
于是它给出的状态序列**持续期分布是指数型的**：每根都有固定的离开概率，
走出"1 根就结束"的概率最大。真实走势明显不是这样——上涨通常连走 5~15 根。
所以这里用**显式持续时间**的模型：

    hazard[s, b]  = P(这一根结束 | 状态 s 且已经持续了 b 根)      b 分桶（0..NB-2, 末桶为 ">=NB-1"）
    next[s, b, s'] = P(下一根进入 s' | 在 s 已经持续 b 根并刚刚结束)

两者都只用**成熟**样本统计（`regime_model.state_stats`：t + H <= cutoff），
分桶不足时向"同状态跨桶池化"收缩，池化后仍不足就退回无条件状态分布——
并且明确记录它退到了哪一级（不伪造）。

两件输出：

    forward(s0, dur0, H)  → 每一根的状态概率分布 (H, K)，用于 C（条件期望路径）
    viterbi(s0, dur0, H)  → 最可能的那一条状态序列 (H,)，用于 D（历史片段检索）
"""
import numpy as np

from trend.regime_model import N_STATE, DUR_BUCKETS, STATE_NAMES

PRIOR_STRENGTH = 4.0     # 向池化分布收缩的先验强度（等效样本数）
MIN_COUNT = 8            # 桶内样本少于它就整桶回退到池化


class SemiMarkov:
    """从 `state_stats()` 的计数表构造，参数全是训练段的，之后冻结。"""

    def __init__(self, stats):
        self.K = int(stats.get("K", N_STATE))
        self.NB = int(stats.get("NB", DUR_BUCKETS))
        tr = np.asarray(stats["trans"], dtype=float)      # (K, NB, K)
        stay = np.asarray(stats["staying"], dtype=float)  # (K, NB)
        self.drift = np.asarray(stats["drift"], dtype=float)
        self.occ = np.asarray(stats["occ"], dtype=float)
        if self.occ.sum() <= 0:
            self.occ = np.ones(self.K)
        self.occ = self.occ / self.occ.sum()

        # 池化（同状态跨桶）的"离开后去哪"
        leave = tr.sum(axis=1)                            # (K, K)
        pool = leave + 0.5 * self.occ[None, :] * leave.sum(axis=1, keepdims=True).clip(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            pool = np.where(pool.sum(axis=1, keepdims=True) > 0,
                            pool / pool.sum(axis=1, keepdims=True), 1.0 / self.K)
        self.pool_next = pool

        # 离开概率（hazard）与去向
        self.hazard = np.zeros((self.K, self.NB))
        self.next_p = np.zeros((self.K, self.NB, self.K))
        self.level = []                                    # 每个 (s,b) 用的是哪一级估计
        for s in range(self.K):
            for b in range(self.NB):
                lv = tr[s, b].sum()
                st = stay[s, b]
                n = lv + st
                if n >= MIN_COUNT:
                    self.hazard[s, b] = lv / n
                    # 去向：桶内计数 + 池化先验（弱）
                    w = tr[s, b] + PRIOR_STRENGTH * self.pool_next[s]
                    self.next_p[s, b] = w / w.sum()
                    self.level.append("bucket")
                else:
                    # 整桶回退：hazard 用"同状态跨桶池化"的比例
                    hz = lv / n if n > 0 else None
                    if hz is None:
                        hz = 1.0 / max(1.0, float(np.mean(stats.get("mean_dur", [1] * self.K)[s])))
                        self.level.append("uncond")
                    else:
                        self.level.append("pooled")
                    self.hazard[s, b] = np.clip(hz, 0.01, 0.99)
                    self.next_p[s, b] = self.pool_next[s]
        self.hazard = np.clip(self.hazard, 0.005, 0.995)

    # ---------- 前向：每一根的状态分布 ----------
    def forward(self, s0, dur0, H):
        if s0 is None:
            # 当前状态不可识别（历史太短）：退回无条件分布
            return np.tile(self.occ, (H, 1)), np.full(H, -1, dtype=np.int8)
        K, NB = self.K, self.NB
        p = np.zeros((K, NB))
        b0 = int(np.clip(dur0 - 1, 0, NB - 1))
        p[int(s0), b0] = 1.0
        out = np.zeros((H, K))
        for k in range(H):
            nxt = np.zeros((K, NB))
            for s in range(K):
                for b in range(NB):
                    v = p[s, b]
                    if v <= 1e-12:
                        continue
                    hz = self.hazard[s, b]
                    nxt[s, min(b + 1, NB - 1)] += v * (1.0 - hz)
                    if hz > 1e-12:
                        nxt[:, 0] += v * hz * self.next_p[s, b]
            p = nxt
            out[k] = p.sum(axis=1)
        return out, None

    # ---------- 维特比：最可能的状态序列（在展开的 (状态,持续期) 链上） ----------
    def viterbi(self, s0, dur0, H):
        if s0 is None:
            return self.forward(None, 1, H)[0].argmax(axis=1).astype(np.int8)
        K, NB = self.K, self.NB
        b0 = int(np.clip(dur0 - 1, 0, NB - 1))
        logp = np.full((K, NB), -np.inf)
        logp[int(s0), b0] = 0.0
        back = []
        for k in range(H):
            nlog = np.full((K, NB), -np.inf)
            bptr = np.full((K, NB, 2), -1, dtype=np.int16)
            for s in range(K):
                for b in range(NB):
                    v = logp[s, b]
                    if not np.isfinite(v):
                        continue
                    hz = self.hazard[s, b]
                    # 留在原状态
                    nb = min(b + 1, NB - 1)
                    cand = v + np.log(max(1.0 - hz, 1e-12))
                    if cand > nlog[s, nb]:
                        nlog[s, nb] = cand
                        bptr[s, nb] = (s, b)
                    # 离开
                    if hz > 1e-12:
                        for s2 in range(K):
                            if self.next_p[s, b, s2] <= 1e-12:
                                continue
                            c2 = v + np.log(hz) + np.log(self.next_p[s, b, s2])
                            if c2 > nlog[s2, 0]:
                                nlog[s2, 0] = c2
                                bptr[s2, 0] = (s, b)
            logp = nlog
            back.append(bptr)
        # 回溯
        flat = np.argmax(logp)
        s, b = divmod(int(flat), NB)
        seq = np.zeros(H, dtype=np.int8)
        for k in range(H - 1, -1, -1):
            seq[k] = s
            ps, pb = back[k][s, b]
            if ps < 0:
                s, b = max(0, s - 0), 0
            else:
                s, b = int(ps), int(pb)
        return seq

    # ---------- 诊断 ----------
    def describe(self):
        lines = ["  半马尔可夫转移（hazard = 这一根结束的概率）"]
        for s in range(self.K):
            hz = " ".join("b%d:%.2f" % (b, self.hazard[s, b]) for b in range(self.NB))
            nx = " ".join("%s%.0f%%" % (STATE_NAMES[t], self.pool_next[s, t] * 100)
                          for t in range(self.K) if self.pool_next[s, t] > 0.02)
            lines.append("    %-4s %s ｜离开后：%s" % (STATE_NAMES[s], hz, nx))
        lv = {}
        for x in self.level:
            lv[x] = lv.get(x, 0) + 1
        lines.append("  估计级别：%s" % ", ".join("%s %d" % (k, v) for k, v in sorted(lv.items())))
        return "\n".join(lines)


def forecast_states(model, i, j, H):
    """给某个时点/股票预测未来状态。返回 (state_prob (H,K), map_seq (H,))。"""
    s0, dur0 = model.state_at(i, j)
    sm = SemiMarkov(model.stats)
    prob, _ = sm.forward(s0, dur0, H)
    seq = sm.viterbi(s0, dur0, H)
    return prob, seq, s0, dur0


# ---------------------------------------------------------------- 状态演变的样本外验收


def score_state_dist(prob, actual_states):
    """多步状态分布的两条评分（越小越好）：多分类 Brier 与 log-loss。

    prob: (H, K)；actual_states: (H,) int，-1 表示该步无有效标签（不计入）。
    """
    ok = actual_states >= 0
    if ok.sum() == 0:
        return None
    P = prob[ok]
    A = actual_states[ok]
    onehot = np.zeros_like(P)
    onehot[np.arange(A.size), A] = 1.0
    brier = float(np.mean(np.sum((P - onehot) ** 2, axis=1)))
    ll = float(-np.mean(np.log(np.clip(P[np.arange(A.size), A], 1e-9, None))))
    return dict(brier=brier, logloss=ll, n=int(A.size))


def persistence_prob(model, s0, H):
    """基线 1：状态不变（point mass 在当前状态上）。"""
    P = np.zeros((H, N_STATE))
    if s0 is None:
        P[:] = 1.0 / N_STATE
    else:
        P[:, int(s0)] = 1.0
    return P


def uncond_prob(model, H):
    """基线 2：无条件频率。"""
    occ = np.asarray(model.stats["occ"], dtype=float)
    occ = occ / max(occ.sum(), 1)
    return np.tile(occ, (H, 1))


def markov1_prob(model, s0, H):
    """基线 3：一阶马尔可夫（丢掉持续期：每根都有固定的离开概率）。"""
    sm = SemiMarkov(model.stats)
    tr = np.asarray(model.stats["trans"], dtype=float).sum(axis=1)     # (K,K) 离开后的去向计数
    stay = np.asarray(model.stats["staying"], dtype=float).sum(axis=1)  # (K,) 留在原状态计数
    T = np.zeros((N_STATE, N_STATE))
    for s in range(N_STATE):
        row = tr[s] + 0.5 * sm.occ
        row = row / row.sum()
        tot = tr[s].sum() + stay[s]
        p_stay = float(stay[s] / tot) if tot > 0 else float(np.clip(1.0 - sm.hazard[s].mean(), 0.05, 0.95))
        T[s] = (1.0 - p_stay) * row
        T[s, s] += p_stay
        T[s] = T[s] / T[s].sum()
    P = np.zeros((H, N_STATE))
    v = sm.occ.copy() if s0 is None else np.eye(N_STATE)[int(s0)]
    for k in range(H):
        v = v @ T
        P[k] = v
    return P
