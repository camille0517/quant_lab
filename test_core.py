"""核心规则测试：运行 python -m pytest test_core.py -v"""
import numpy as np
import pandas as pd
import pytest

import paper as P


@pytest.fixture
def env(tmp_path, monkeypatch):
    """使用临时数据库，避免污染真实账户"""
    monkeypatch.setattr(P, "DB", str(tmp_path / "test.db"))
    n = 200
    dates = pd.bdate_range("2023-01-02", periods=n)
    raw = pd.DataFrame({"date": dates, "open": 10.0, "close": 10.0})
    minute = pd.DataFrame({"datetime": [d + pd.Timedelta(hours=9, minutes=31) for d in dates],
                           "open": 10.0})
    return raw, minute


def test_lot_check(env):
    with pytest.raises(ValueError):
        P.place_order("t", "买入", 150, "2023-01-02")


def test_buy_fills_next_day(env):
    raw, minute = env
    P.get_account("t")
    P.place_order("t", "买入", 100, "d0")
    P.step("t", 1, raw, minute)
    acc = P.get_account("t")
    assert acc["shares"] == 100
    assert acc["day_idx"] == P.START_IDX + 1


def test_missing_bar_defers(env):
    raw, minute = env
    m = minute[minute["datetime"].dt.normalize() != raw["date"].iloc[P.START_IDX + 1]]
    P.get_account("t")
    P.place_order("t", "买入", 100, "d0")
    P.step("t", 1, raw, m)
    assert P.get_account("t")["shares"] == 0
    assert P.orders_df("t")["状态"].iloc[0] == "待成交"


def test_limit_and_t1_rules():
    # 涨停不能买
    ok, *_ = P._fill(100000, 0, "买入", 100, 11.0, 10.0, 0)
    assert not ok
    # 跌停不能卖
    ok, *_ = P._fill(0, 100, "卖出", 100, 9.0, 10.0, 0)
    assert not ok
    # T+1：当日买入的份额不能卖
    ok, *_ = P._fill(0, 100, "卖出", 100, 10.0, 10.0, 100)
    assert not ok
    # 正常卖出
    ok, *_ = P._fill(0, 100, "卖出", 100, 10.0, 10.0, 0)
    assert ok
