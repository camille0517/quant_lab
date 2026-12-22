"""日线历史回放模拟交易。使用虚拟资金，不连接券商。"""

import math
import os
import sqlite3
from contextlib import closing
from decimal import Decimal, ROUND_HALF_UP
from numbers import Integral

import pandas as pd


DB = os.path.join("data", "paper_daily_v1.db")
INIT_CASH = 100000.0
FEE_RATE = 0.0003
MIN_FEE = 5.0
SLIP = 0.0005
LOT = 100
LIMIT = Decimal("0.10")
TICK = Decimal("0.001")
WARMUP_BARS = 120


def _conn():
    os.makedirs(os.path.dirname(DB) or ".", exist_ok=True)
    conn = sqlite3.connect(DB, timeout=10)
    try:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS accounts (
            player TEXT PRIMARY KEY,
            cash REAL NOT NULL,
            shares INTEGER NOT NULL,
            day_idx INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            player TEXT NOT NULL,
            placed_idx INTEGER NOT NULL,
            placed_date TEXT NOT NULL,
            side TEXT NOT NULL,
            qty INTEGER NOT NULL,
            status TEXT NOT NULL,
            note TEXT NOT NULL,
            UNIQUE (player, placed_idx)
        );
        CREATE TABLE IF NOT EXISTS fills (
            order_id INTEGER PRIMARY KEY,
            player TEXT NOT NULL,
            fill_date TEXT NOT NULL,
            side TEXT NOT NULL,
            qty INTEGER NOT NULL,
            price REAL NOT NULL,
            fee REAL NOT NULL,
            cash_after REAL NOT NULL,
            shares_after INTEGER NOT NULL
        );
        """)
    except Exception:
        conn.close()
        raise

    return conn


def get_account(player, start_idx):
    with closing(_conn()) as c, c:
        c.execute(
            "INSERT OR IGNORE INTO accounts VALUES (?, ?, ?, ?)",
            (player, INIT_CASH, 0, int(start_idx)),
        )
        cash, shares, day_idx = c.execute(
            "SELECT cash, shares, day_idx FROM accounts WHERE player=?",
            (player,),
        ).fetchone()
    return {"cash": cash, "shares": shares, "day_idx": day_idx}


def place_order(player, side, qty, date_str, *, expected_day, last_day):
    if side not in ("买入", "卖出"):
        raise ValueError("方向必须是买入或卖出。")
    if not isinstance(qty, Integral) or qty <= 0 or qty % LOT:
        raise ValueError(f"数量必须是 {LOT} 份的正整数倍。")

    with closing(_conn()) as c, c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute(
            "SELECT day_idx, shares FROM accounts WHERE player=?",
            (player,),
        ).fetchone()
        if row is None:
            raise ValueError("回放账户不存在，请刷新页面。")

        day, shares = row
        if day != expected_day:
            raise ValueError("回放日期已变化，请重新确认。")
        if day >= last_day:
            raise ValueError("已到回放终点，不能再下单。")
        if c.execute(
            "SELECT 1 FROM orders WHERE player=? AND placed_idx=?",
            (player, day),
        ).fetchone():
            raise ValueError("本回放日已有一笔订单，请先推进回放。")
        if side == "卖出" and qty > shares:
            raise ValueError(f"卖出数量超过持仓，当前持有 {shares:,} 份。")

        order = c.execute(
            "INSERT INTO orders "
            "(player, placed_idx, placed_date, side, qty, status, note) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (player, day, date_str, side, int(qty), "待成交", "等待下一回放日开盘撮合"),
        )
        return order.lastrowid


def _valid_price(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _fill(cash, shares, side, qty, open_price, prev_close):
    """返回：是否成交、说明、现金、持仓、费用、成交价。"""
    px = _valid_price(open_price)
    if px is None:
        return False, "缺少有效不复权开盘价，不补值、不顺延", cash, shares, 0.0, None

    ref_value = _valid_price(prev_close)
    if ref_value is None:
        return False, "缺少上一回放日有效收盘价，无法估算涨跌停", cash, shares, 0.0, None

    ref = Decimal(str(ref_value))
    up = float((ref * (1 + LIMIT)).quantize(TICK, rounding=ROUND_HALF_UP))
    down = float((ref * (1 - LIMIT)).quantize(TICK, rounding=ROUND_HALF_UP))

    if side == "买入" and px >= up:
        return False, "触及估算涨停价，未模拟买入", cash, shares, 0.0, None
    if side == "卖出" and px <= down:
        return False, "触及估算跌停价，未模拟卖出", cash, shares, 0.0, None
    if side == "卖出" and qty > shares:
        return False, "可卖持仓不足", cash, shares, 0.0, None

    if side == "买入":
        price = min(px * (1 + SLIP), up)
    else:
        price = max(px * (1 - SLIP), down)

    amount = round(qty * price, 2)
    fee = round(max(amount * FEE_RATE, MIN_FEE), 2)

    if side == "买入":
        needed = round(amount + fee, 2)
        if needed > cash:
            return False, f"资金不足：需要 ¥{needed:,.2f}", cash, shares, 0.0, None
        return True, "按不复权日线开盘价计入滑点后撮合", round(cash - needed, 2), shares + qty, fee, price

    return True, "按不复权日线开盘价计入滑点后撮合", round(cash + amount - fee, 2), shares - qty, fee, price


def step(player, prices, *, expected_day):
    """仅推进一个回放日。上一日的订单当日成交或终止，不顺延。"""
    with closing(_conn()) as c, c:
        c.execute("BEGIN IMMEDIATE")
        account = c.execute(
            "SELECT cash, shares, day_idx FROM accounts WHERE player=?",
            (player,),
        ).fetchone()
        if account is None:
            return False

        cash, shares, day = account
        if day != expected_day or not 0 <= day < len(prices) - 1:
            return False

        next_day = day + 1
        bar = prices.iloc[next_day]
        fill_date = pd.Timestamp(bar["date"]).strftime("%Y-%m-%d")

        order = c.execute(
            "SELECT id, side, qty FROM orders "
            "WHERE player=? AND placed_idx=? AND status='待成交'",
            (player, day),
        ).fetchone()

        if order is not None:
            oid, side, qty = order
            ok, note, cash, shares, fee, price = _fill(
                cash, shares, side, qty, bar["open"], prices["close"].iloc[day],
            )
            c.execute(
                "UPDATE orders SET status=?, note=? WHERE id=?",
                ("已成交" if ok else "未成交", f"{fill_date}：{note}", oid),
            )
            if ok:
                c.execute(
                    "INSERT INTO fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (oid, player, fill_date, side, qty, price, fee, cash, shares),
                )

        c.execute(
            "UPDATE accounts SET cash=?, shares=?, day_idx=? WHERE player=?",
            (cash, shares, next_day, player),
        )
        return True


def orders_df(player):
    with closing(_conn()) as c:
        return pd.read_sql_query(
            "SELECT id AS 订单号, placed_date AS 提交日期, side AS 方向, "
            "qty AS 份额, status AS 状态, note AS 说明 "
            "FROM orders WHERE player=? ORDER BY id DESC LIMIT 50",
            c, params=(player,),
        )


def fills_df(player):
    with closing(_conn()) as c:
        return pd.read_sql_query(
            "SELECT order_id AS 订单号, fill_date AS 成交日期, side AS 方向, "
            "qty AS 份额, price AS 模拟成交价, fee AS 佣金, "
            "cash_after AS 成交后现金, shares_after AS 成交后持仓 "
            "FROM fills WHERE player=? ORDER BY order_id DESC LIMIT 50",
            c, params=(player,),
        )
