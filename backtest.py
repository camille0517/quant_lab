"""回测引擎：次日开盘成交、手续费、滑点；绩效指标；样本内外参数研究"""
from itertools import product
import numpy as np
import pandas as pd


def run_backtest(df, target, cost_bps=3.0, slip_bps=5.0):
    """
    target：第 t 日收盘后产生的目标仓位
    执行：第 t+1 日开盘价成交。每笔单边扣除 手续费 + 滑点。
    收益拆分为两段：前一日收盘 -> 当日开盘（隔夜段），当日开盘 -> 当日收盘（日内段）。
    """
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    prev_close = close.shift(1)

    held = target.shift(1).fillna(0.0)           # 当日开盘后的实际仓位
    held_prev = held.shift(1).fillna(0.0)        # 前一日收盘前的仓位
    r_gap = held_prev * (open_ / prev_close - 1)  # 隔夜段
    r_day = held * (close / open_ - 1)            # 日内段
    trade = (held - held_prev).abs()              # 当日是否换仓
    cost = trade * (cost_bps + slip_bps) / 1e4

    out = pd.DataFrame({
        "date": df["date"].values,
        "close": close.values,
        "pos": held.values,
        "trade": trade.values,
        "strat": (r_gap + r_day - cost).fillna(0.0).values,
        "bench": close.pct_change().fillna(0.0).values,
    })
    out["eq"] = (1 + out["strat"]).cumprod()
    out["eq_bench"] = (1 + out["bench"]).cumprod()
    return out


def perf(ret, rf=0.02):
    """绩效指标。夏普比率使用年化无风险利率 rf。"""
    keys = ["total", "ann", "vol", "sharpe", "mdd", "calmar"]
    r = pd.Series(ret, dtype=float).dropna()
    if len(r) < 2:
        return {k: np.nan for k in keys}
    eq = (1 + r).cumprod()
    total = eq.iloc[-1] - 1
    ann = eq.iloc[-1] ** (252 / len(r)) - 1
    vol = r.std() * np.sqrt(252)
    path = np.r_[1.0, eq.to_numpy()]
    mdd = float((path / np.maximum.accumulate(path) - 1).min())
    return {"total": total, "ann": ann, "vol": vol,
            "sharpe": (ann - rf) / vol if vol > 0 else np.nan,
            "mdd": mdd,
            "calmar": ann / abs(mdd) if mdd < 0 else np.nan}


def grid_search(df, cls, grid, in_ratio=0.7, cost_bps=3.0, slip_bps=5.0, rf=0.02):
    """参数研究：只用样本内表现排序；样本外只用于检验，不参与选参"""
    cut = int(len(df) * in_ratio)
    keys = list(grid)
    rows = []
    for vals in product(*[grid[k] for k in keys]):
        params = dict(zip(keys, vals))
        out = run_backtest(df, cls(**params).target(df), cost_bps, slip_bps)
        a = perf(out["strat"].iloc[:cut], rf)
        b = perf(out["strat"].iloc[cut:], rf)
        rows.append({"参数": str(params) if params else "无参数",
                     "样本内年化": a["ann"], "样本内夏普": a["sharpe"],
                     "样本外年化": b["ann"], "样本外夏普": b["sharpe"],
                     "样本外最大回撤": b["mdd"]})
    return pd.DataFrame(rows).sort_values("样本内夏普", ascending=False).reset_index(drop=True)
