"""行情获取、缓存、清洗和质量检查。

前复权日线用于信号和回测；不复权日线用于历史回放撮合。
撮合专用清洗不使用收盘价填补开盘价。
"""

import os

import numpy as np
import pandas as pd


DATA_DIR = "data"


def make_demo(n=800, seed=42):
    """演示行情，不用于交易工作台撮合。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    close = 3.5 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    prev = np.r_[close[0], close[:-1]]
    open_ = prev * np.exp(rng.normal(0, 0.004, n))
    return pd.DataFrame({
        "date": dates,
        "open": open_.round(4),
        "close": close.round(4),
    })


def fetch_etf(code, start, end, adjust="qfq"):
    import akshare as ak

    raw = ak.fund_etf_hist_em(
        symbol=code,
        period="daily",
        start_date=start,
        end_date=end,
        adjust=adjust,
    )
    if raw is None or raw.empty:
        raise ValueError(f"ETF {code} 在所选区间没有返回日线。")

    missing = {"日期", "收盘"} - set(raw.columns)
    if missing:
        raise ValueError(f"日线缺少列：{', '.join(sorted(missing))}")

    # 缺少整列或某天的开盘价时保留 NaN，不用收盘价补。
    source_open = raw.get("开盘", pd.Series(np.nan, index=raw.index))

    return pd.DataFrame({
        "date": pd.to_datetime(raw["日期"], errors="coerce"),
        "open": pd.to_numeric(source_open, errors="coerce"),
        "close": pd.to_numeric(raw["收盘"], errors="coerce"),
    })


def get_prices(code, start, end, refresh=False, adjust="qfq"):
    """缓存下载后的数据，不缓存清洗补值后的数据。"""
    os.makedirs(DATA_DIR, exist_ok=True)
    tag = adjust or "raw"
    path = os.path.join(
        DATA_DIR, f"etf_daily_v2_{code}_{tag}_{start}_{end}.csv"
    )
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path), f"ETF {code} 本地缓存（{tag}）"

    df = fetch_etf(code, start, end, adjust=adjust)
    df.to_csv(path, index=False)
    return df, f"ETF {code} AKShare 日线（{tag}，已缓存）"


def fetch_etf_minute(code):
    import akshare as ak

    raw = ak.fund_etf_hist_min_em(symbol=code, period="1", adjust="")
    return pd.DataFrame({
        "datetime": pd.to_datetime(raw["时间"], errors="coerce"),
        "open": pd.to_numeric(raw["开盘"], errors="coerce"),
        "close": pd.to_numeric(raw["收盘"], errors="coerce"),
    })


def get_minute(code, refresh=False):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"min_{code}.csv")
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path, parse_dates=["datetime"]), f"ETF {code} 分钟线本地缓存"

    df = fetch_etf_minute(code)
    df.to_csv(path, index=False)
    return df, f"ETF {code} 分钟线 AKShare 获取（已缓存）"


def fetch_etf_60m(code, start, end):
    """获取前复权 60 分钟 ETF 行情。start/end 格式：YYYY-MM-DD。"""
    import akshare as ak

    raw = ak.fund_etf_hist_min_em(
        symbol=code,
        period="60",
        adjust="qfq",
        start_date=f"{start} 00:00:00",
        end_date=f"{end} 15:00:00",
    )
    if raw is None or raw.empty:
        raise ValueError(f"ETF {code} 在所选区间没有返回 60 分钟行情。")

    mapping = {"时间": "datetime", "开盘": "open", "收盘": "close"}
    missing = set(mapping) - set(raw.columns)
    if missing:
        raise ValueError(f"AKShare 返回的行情缺少列：{', '.join(sorted(missing))}")

    return raw[list(mapping)].rename(columns=mapping)


def clean(df, *, for_execution=False):
    """普通清洗兼容旧回测；撮合清洗保留缺价，不补值。"""
    d = df.copy()
    if "open" not in d.columns:
        d["open"] = np.nan

    d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()
    for col in ("open", "close"):
        values = pd.to_numeric(d[col], errors="coerce")
        d[col] = values.where(values.gt(0) & np.isfinite(values))

    d = d.dropna(subset=["date"])
    d = d.sort_values("date", kind="stable").drop_duplicates("date", keep="last")

    if not for_execution:
        d = d.dropna(subset=["close"]).copy()
        d["open"] = d["open"].fillna(d["close"])

    return d.reset_index(drop=True)


def clean_minute(m):
    d = m.copy()
    d["datetime"] = pd.to_datetime(d["datetime"], errors="coerce")
    d["open"] = pd.to_numeric(d["open"], errors="coerce")
    d = d.loc[d["open"].gt(0) & np.isfinite(d["open"])]
    return (
        d.dropna(subset=["datetime"])
        .sort_values("datetime")
        .drop_duplicates("datetime")
        .reset_index(drop=True)
    )


def _report(checks):
    return pd.DataFrame([
        {"检查项": name, "结果": result, "说明": note, "通过": "✅" if ok else "⚠️"}
        for name, result, note, ok in checks
    ])


def quality_report(d):
    if d.empty:
        return _report([("交易日数", 0, "没有可用日线", False)])

    close, open_ = d["close"], d["open"]
    large_moves = int(close.pct_change().abs().gt(0.11).sum())
    gaps = int(d["date"].diff().dt.days.gt(7).sum())
    missing_open = int(open_.isna().sum())

    return _report([
        ("交易日数", len(d), "均线和样本内外检验需要历史数据", len(d) >= 120),
        ("日期区间", f"{d['date'].iloc[0]:%Y-%m-%d} 至 {d['date'].iloc[-1]:%Y-%m-%d}", "", True),
        ("缺少有效开盘价", missing_open, "撮合数据不允许补值", missing_open == 0),
        ("单日涨跌幅超过 ±11%", large_moves, "请核查异常波动", large_moves == 0),
        ("日期缺口超过 7 天", gaps, "也可能由节假日造成", gaps == 0),
    ])


def minute_quality_report(m, exec_time="09:31"):
    t = m["datetime"].dt.strftime("%H:%M")
    day = m["datetime"].dt.normalize()
    per_day = m.groupby(day).size()
    in_session = t.between("09:30", "11:30") | t.between("13:00", "15:00")
    missing = int((~t.eq(exec_time).groupby(day).any()).sum())
    outside = int((~in_session).sum())

    return _report([
        ("分钟根数", len(m), "", len(m) > 0),
        ("交易日数", len(per_day), "", len(per_day) > 0),
        ("非交易时段根数", outside, "检查时间标签", outside == 0),
        (f"缺少 {exec_time} 的交易日", missing, "仅用于分钟线检查，不影响日线回放", missing == 0),
    ])
