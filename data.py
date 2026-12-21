"""数据层：获取、本地缓存、清洗、质量检查"""
import os
import numpy as np
import pandas as pd

DATA_DIR = "data"


def make_demo(n=800, seed=42):
    """模拟行情，仅用于演示，页面上会明确标注"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    close = 3.5 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    prev = np.r_[close[0], close[:-1]]
    open_ = prev * np.exp(rng.normal(0, 0.004, n))
    return pd.DataFrame({"date": dates, "open": open_.round(4), "close": close.round(4)})


def fetch_etf(code, start, end):
    """AKShare 获取场内 ETF 前复权日线（含开盘价）"""
    import akshare as ak
    raw = ak.fund_etf_hist_em(symbol=code, period="daily",
                              start_date=start, end_date=end, adjust="qfq")
    return pd.DataFrame({"date": pd.to_datetime(raw["日期"]),
                         "open": raw["开盘"].astype(float),
                         "close": raw["收盘"].astype(float)})


def get_prices(code, start, end, refresh=False):
    """优先读本地缓存；缓存文件名包含代码和日期范围，避免读到错误区间"""
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"etf_{code}_{start}_{end}.csv")
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path), f"ETF {code} 本地缓存"
    df = fetch_etf(code, start, end)
    df.to_csv(path, index=False)
    return df, f"ETF {code} AKShare 获取（已缓存到 data/）"


def clean(df):
    """统一清洗：排序、去重、转换类型、补齐缺失的开盘价"""
    d = df.copy()
    if "open" not in d.columns:
        d["open"] = d["close"]
    d["date"] = pd.to_datetime(d["date"])
    for c in ["open", "close"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["date", "close"]).sort_values("date").drop_duplicates("date")
    d["open"] = d["open"].fillna(d["close"])
    return d.reset_index(drop=True)


def quality_report(d):
    """数据质量检查，结果以表格展示"""
    close, open_ = d["close"], d["open"]
    ret = close.pct_change().abs()
    gap_days = d["date"].diff().dt.days.fillna(0)
    bad_price = (close <= 0) | (open_ <= 0)
    checks = [
        ("交易日数", str(len(d)), "至少 120 个才便于计算均线和划分样本内外", len(d) >= 120),
        ("日期区间", f"{d['date'].iloc[0]:%Y-%m-%d} 至 {d['date'].iloc[-1]:%Y-%m-%d}", "", True),
        ("非正价格", str(int(bad_price.sum())), "应为 0", bool(bad_price.sum() == 0)),
        ("单日涨跌幅超过 ±11%", str(int((ret > 0.11).sum())),
         "A 股 ETF 涨跌停一般为 ±10%，超过可能是数据错误或未复权", bool((ret > 0.11).sum() == 0)),
        ("开盘价偏离收盘价超过 ±10%", str(int(((open_ / close - 1).abs() > 0.10).sum())),
         "一般很少，过多需要检查", bool(((open_ / close - 1).abs() > 0.10).sum() == 0)),
        ("日期缺口超过 7 天", str(int((gap_days > 7).sum())), "可能存在数据缺失", bool((gap_days > 7).sum() == 0)),
    ]
    return pd.DataFrame([{"检查项": a, "结果": b, "说明": c, "通过": "✅" if ok else "⚠️"}
                         for a, b, c, ok in checks])
