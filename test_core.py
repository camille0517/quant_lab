"""运行：python test_core.py  全部通过会显示 '全部测试通过'"""
import numpy as np
import pandas as pd
from strategies import DualMA, BuyHold
from backtest import run_backtest


def make(n=300, seed=1):
    rng = np.random.default_rng(seed)
    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, n))
    dates = pd.bdate_range("2022-01-03", periods=n)
    return pd.DataFrame({"date": dates, "open": open_, "close": close})


def test_no_lookahead():
    """改动最后一天的价格，之前每一天的仓位都不能变化"""
    df = make()
    s1 = DualMA(fast=5, slow=20).target(df)
    df2 = df.copy()
    df2.loc[df2.index[-1], "close"] *= 2
    s2 = DualMA(fast=5, slow=20).target(df2)
    assert s1.iloc[:-1].equals(s2.iloc[:-1]), "发现未来函数"


def test_buy_hold_no_cost():
    """无成本的买入持有，应等于从次日开盘买入到期末收盘的收益"""
    df = make()
    out = run_backtest(df, BuyHold().target(df), cost_bps=0, slip_bps=0)
    expected = df["close"].iloc[-1] / df["open"].iloc[1]
    assert np.isclose(out["eq"].iloc[-1], expected), "回测收益计算有误"


def test_cost_reduces_return():
    df = make()
    t = DualMA(fast=5, slow=20).target(df)
    a = run_backtest(df, t, cost_bps=0, slip_bps=0)["eq"].iloc[-1]
    b = run_backtest(df, t, cost_bps=10, slip_bps=10)["eq"].iloc[-1]
    assert b < a, "交易成本应降低收益"


if __name__ == "__main__":
    test_no_lookahead()
    test_buy_hold_no_cost()
    test_cost_reduces_return()
    print("全部测试通过")
