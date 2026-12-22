"""策略库：所有策略使用同一接口 target(df) -> 每日目标仓位（0 或 1）
约定：第 t 日的目标仓位只能使用第 t 日收盘及之前的数据。"""
import numpy as np
import pandas as pd


class Strategy:
    name = ""
    desc = ""

    def __init__(self, **params):
        self.params = params

    def target(self, df):
        raise NotImplementedError


class BuyHold(Strategy):
    """**方法**：始终持有，作为基准。
    用于判断主动策略是否真正跑赢"只买不卖"。"""
    name = "买入持有"
    desc = "始终持有，作为基准"

    def target(self, df):
        return pd.Series(1, index=df.index)


class DualMA(Strategy):
    """**方法**：比较短期均线与长期均线。
    短期均线高于长期均线时持有，否则空仓。
    **参数**：fast（短期，默认 20），slow（长期，默认 60）。"""
    name = "双均线"
    desc = "短期均线高于长期均线则持有，否则空仓"

    def target(self, df):
        f, s = self.params.get("fast", 20), self.params.get("slow", 60)
        c = df["close"]
        return (c.rolling(f).mean() > c.rolling(s).mean()).astype(int)


class Momentum(Strategy):
    """**方法**：时间序列动量。过去 N 个交易日涨幅为正则持有，否则空仓。
    **参数**：lookback（回看天数，默认 120）。"""
    name = "动量"
    desc = "过去 N 日涨幅为正则持有"

    def target(self, df):
        n = self.params.get("lookback", 120)
        c = df["close"]
        return (c / c.shift(n) - 1 > 0).astype(int)


class BollingerMR(Strategy):
    """**方法**：布林带均值回归。收盘价跌破下轨（均值减 k 倍标准差）时买入，
    回到中轨以上时卖出，之间保持原仓位。
    **参数**：window（默认 20），k（默认 2.0）。"""
    name = "布林带均值回归"
    desc = "跌破下轨买入，回到中轨卖出"

    def target(self, df):
        w, k = self.params.get("window", 20), self.params.get("k", 2.0)
        c = df["close"].to_numpy(float)
        m = pd.Series(c).rolling(w).mean().to_numpy()
        sd = pd.Series(c).rolling(w).std().to_numpy()
        pos = np.zeros(len(c), dtype=int)
        h = 0
        for i in range(len(c)):
            if np.isnan(m[i]):
                continue
            if h == 0 and c[i] < m[i] - k * sd[i]:
                h = 1
            elif h == 1 and c[i] >= m[i]:
                h = 0
            pos[i] = h
        return pd.Series(pos, index=df.index)


REGISTRY = {s.name: s for s in [BuyHold, DualMA, Momentum, BollingerMR]}

# 参数研究的网格（只在样本内选参数）
GRIDS = {
    "买入持有": {},
    "双均线": {"fast": [5, 10, 20, 30], "slow": [60, 120, 200]},
    "动量": {"lookback": [20, 60, 120, 250]},
    "布林带均值回归": {"window": [10, 20, 40], "k": [1.5, 2.0, 2.5]},
}
