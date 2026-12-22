import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq


# ---------- 数据 ----------
def load_prices(path="prices.csv"):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna().sort_values("date").drop_duplicates("date")
    assert (df["close"] > 0).all(), "存在非正价格，请检查数据"
    return df.reset_index(drop=True)


def realized_vol(prices, window=20):
    """年化已实现波动率"""
    logret = np.log(prices["close"]).diff()
    return logret.rolling(window).std() * np.sqrt(252)


# ---------- 定价 ----------
def bs_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, T, r, sigma):
    # 由平价关系得到，避免重复写公式
    return bs_call(S, K, T, r, sigma) - S + K * np.exp(-r * T)


def forward_price(S, K, T, r):
    """无收益资产远期合约的价值（多头）：S - K e^{-rT}"""
    return S - K * np.exp(-r * T)


def implied_vol_call(price, S, K, T, r):
    lower = max(S - K * np.exp(-r * T), 0.0)
    if not (lower < price < S):
        return np.nan                      # 违反无套利边界，数据有问题
    f = lambda s: bs_call(S, K, T, r, s) - price
    try:
        return brentq(f, 1e-4, 5.0)
    except ValueError:
        return np.nan


# ---------- 单元测试（不依赖外部数据） ----------
def run_tests():
    # 测试1：Hull 教材经典值 S=K=100, T=1, r=5%, σ=20%，看涨约 10.4506
    c = bs_call(100, 100, 1, 0.05, 0.20)
    assert abs(c - 10.4506) < 1e-3, c
    print("测试1 通过：BS 看涨 =", round(c, 4))

    # 测试2：平价关系 c - p = S - K e^{-rT}
    p = bs_put(100, 100, 1, 0.05, 0.20)
    assert abs((c - p) - forward_price(100, 100, 1, 0.05)) < 1e-10
    print("测试2 通过：平价关系成立")

    # 测试3：隐含波动率反解可还原输入的 σ
    iv = implied_vol_call(c, 100, 100, 1, 0.05)
    assert abs(iv - 0.20) < 1e-6, iv
    print("测试3 通过：隐含波动率反解 =", round(iv, 6))

    # 测试4：远期算例 S=960, K=970, r=4.17%, T=0.5，应约为 10.015
    f = forward_price(960, 970, 0.5, 0.0417)
    print("测试4 远期价值 =", round(f, 3))
    assert abs(f - 10.015) < 0.01, f
    print("测试4 通过")


if __name__ == "__main__":
    run_tests()

    prices = load_prices("prices.csv")
    rv = realized_vol(prices, 20)
    print("\n最近一个交易日的 20 日已实现波动率：",
          round(rv.dropna().iloc[-1], 4))
    print("最近收盘价：", prices["close"].iloc[-1])

