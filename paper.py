"""模拟交易：当日下单，下一交易日开盘成交；账户保存在 SQLite，刷新网页不丢失"""
import os
import sqlite3
import pandas as pd

DB = os.path.join("data", "paper.db")
INIT_CASH = 100000.0
FEE_RATE, MIN_FEE = 0.0003, 5.0
SLIP = 0.0005          # 滑点 5 个基点
LOT = 100
START_IDX = 120        # 从第 120 个交易日开始，保证均线有足够历史


def _conn():
    os.makedirs("data", exist_ok=True)
    c = sqlite3.connect(DB)
    c.executescript("""
    CREATE TABLE IF NOT EXISTS accounts(player TEXT PRIMARY KEY, cash REAL, shares INTEGER, day_idx INTEGER);
    CREATE TABLE IF NOT EXISTS orders(id INTEGER PRIMARY KEY AUTOINCREMENT, player TEXT, placed_idx INTEGER,
        placed_date TEXT, side TEXT, qty INTEGER, status TEXT, note TEXT);
    CREATE TABLE IF NOT EXISTS fills(id INTEGER PRIMARY KEY AUTOINCREMENT, player TEXT, day_idx INTEGER,
        date TEXT, side TEXT, qty INTEGER, price REAL, fee REAL, cash_after REAL, shares_after INTEGER);
    """)
    return c


def get_account(player, start_idx=START_IDX):
    c = _conn()
    row = c.execute("SELECT cash, shares, day_idx FROM accounts WHERE player=?", (player,)).fetchone()
    if row is None:
        c.execute("INSERT INTO accounts VALUES(?,?,?,?)", (player, INIT_CASH, 0, start_idx))
        c.commit()
        row = (INIT_CASH, 0, start_idx)
    c.close()
    return {"cash": row[0], "shares": row[1], "day_idx": row[2]}


def place_order(player, side, qty, date_str):
    c = _conn()
    d = c.execute("SELECT day_idx FROM accounts WHERE player=?", (player,)).fetchone()[0]
    c.execute("INSERT INTO orders(player,placed_idx,placed_date,side,qty,status,note) VALUES(?,?,?,?,?,?,?)",
              (player, d, date_str, side, qty, "待成交", "等待下一交易日开盘成交"))
    c.commit()
    c.close()


def _fill(cash, shares, side, qty, open_px):
    """返回 (是否成交, 说明, 现金, 持股, 手续费, 成交价)"""
    if side == "买入":
        price = open_px * (1 + SLIP)
        amt = qty * price
        fee = max(amt * FEE_RATE, MIN_FEE)
        if amt + fee > cash:
            return False, f"资金不足，需要 {amt + fee:,.0f} 元", cash, shares, 0.0, price
        return True, f"成交，价格 {price:.3f}", cash - amt - fee, shares + qty, fee, price
    price = open_px * (1 - SLIP)
    if qty > shares:
        return False, f"持股不足，当前只有 {shares} 股", cash, shares, 0.0, price
    amt = qty * price
    fee = max(amt * FEE_RATE, MIN_FEE)
    return True, f"成交，价格 {price:.3f}", cash + amt - fee, shares - qty, fee, price


def step(player, n, prices):
    """前进 n 个交易日。每前进到新的一天，先按当日开盘价处理前一日下的单。"""
    c = _conn()
    cash, shares, day = c.execute(
        "SELECT cash, shares, day_idx FROM accounts WHERE player=?", (player,)).fetchone()
    last = len(prices) - 1
    for _ in range(n):
        if day >= last:
            break
        day += 1
        px = prices["open"].iloc[day]
        date_str = prices["date"].iloc[day].strftime("%Y-%m-%d")
        pend = c.execute("SELECT id, side, qty FROM orders WHERE player=? AND status='待成交' "
                         "AND placed_idx<?", (player, day)).fetchall()
        for oid, side, qty in pend:
            ok, msg, cash, shares, fee, price = _fill(cash, shares, side, qty, px)
            c.execute("UPDATE orders SET status=?, note=? WHERE id=?",
                      ("已成交" if ok else "未成交", msg, oid))
            if ok:
                c.execute("INSERT INTO fills(player,day_idx,date,side,qty,price,fee,cash_after,shares_after) "
                          "VALUES(?,?,?,?,?,?,?,?,?)",
                          (player, day, date_str, side, qty, price, fee, cash, shares))
    c.execute("UPDATE accounts SET cash=?, shares=?, day_idx=? WHERE player=?",
              (cash, shares, day, player))
    c.commit()
    c.close()


def reset(player):
    c = _conn()
    for t in ["accounts", "orders", "fills"]:
        c.execute(f"DELETE FROM {t} WHERE player=?", (player,))
    c.commit()
    c.close()


def orders_df(player):
    c = _conn()
    df = pd.read_sql("SELECT placed_date AS 下单日, side AS 方向, qty AS 股数, status AS 状态, note AS 说明 "
                     "FROM orders WHERE player=? ORDER BY id DESC LIMIT 50", c, params=(player,))
    c.close()
    return df


def fills_df(player):
    c = _conn()
    df = pd.read_sql("SELECT date AS 成交日, side AS 方向, qty AS 股数, price AS 价格, fee AS 手续费, "
                     "cash_after AS 现金余额, shares_after AS 持股 FROM fills WHERE player=? ORDER BY id DESC",
                     c, params=(player,))
    c.close()
    return df


def equity_series(player, prices, day):
    """从起点到当前日，每天的总资产（只用当天及之前的数据）"""
    c = _conn()
    fl = pd.read_sql("SELECT day_idx, cash_after, shares_after FROM fills WHERE player=? "
                     "ORDER BY day_idx, id", c, params=(player,)).to_dict("records")
    c.close()
    cash, sh, k, rows = INIT_CASH, 0, 0, []
    for d in range(START_IDX, day + 1):
        while k < len(fl) and fl[k]["day_idx"] <= d:
            cash, sh = fl[k]["cash_after"], fl[k]["shares_after"]
            k += 1
        rows.append((prices["date"].iloc[d], cash + sh * prices["close"].iloc[d]))
    return pd.DataFrame(rows, columns=["date", "total"])


def leaderboard(prices):
    c = _conn()
    rows = c.execute("SELECT player, cash, shares, day_idx FROM accounts").fetchall()
    c.close()
    out = []
    for p, cash, sh, d in rows:
        tot = cash + sh * prices["close"].iloc[d]
        out.append({"玩家": p, "所在日期": prices["date"].iloc[d].strftime("%Y-%m-%d"),
                    "总资产": round(tot, 0), "收益率": tot / INIT_CASH - 1})
    return pd.DataFrame(out).sort_values("收益率", ascending=False).reset_index(drop=True) if out else pd.DataFrame()
