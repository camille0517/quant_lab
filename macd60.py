import numpy as np
import pandas as pd
import streamlit as st
import datetime as dt
import data as D


WARMUP = 60
BAR_ENDS = {"10:30", "11:30", "14:00", "15:00"}


def load_bars(file):
    """读取用户上传的 CSV。"""
    return validate_bars(pd.read_csv(file))


def validate_bars(df):
    """统一校验 CSV 和 AKShare 行情，时间必须是北京时间的 K 线结束时间。"""

    cols = ["datetime", "open", "close"]
    if not set(cols).issubset(df.columns):
        raise ValueError("CSV 必须包含 datetime、open、close 三列。")

    df = df[cols].copy()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    ts = df["datetime"]
    if (
        not pd.api.types.is_datetime64_any_dtype(ts.dtype)
        or ts.dt.tz is not None
        or ts.isna().any()
    ):
        raise ValueError("datetime 请使用不带时区后缀的北京时间。")

    for col in ["open", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    prices = df[["open", "close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("open 和 close 必须是有效的正数。")

    if ts.duplicated().any():
        raise ValueError("存在重复的 K 线时间。")
    if not ts.eq(ts.dt.floor("min")).all() or not ts.dt.strftime("%H:%M").isin(BAR_ENDS).all():
        raise ValueError("K 线结束时间只能是 10:30、11:30、14:00、15:00。")

    counts = ts.groupby(ts.dt.normalize()).size()
    if not counts.eq(4).all():
        raise ValueError("CSV 中存在不满 4 根 K 线的日期，请补齐或移除不完整日期。")
    if len(counts) < 20:
        raise ValueError(
            f"当前只有 {len(counts)} 个完整交易日，至少需要 20 个。"
            "请扩大查询区间；如果行情接口仍只返回近期数据，请上传更长的 CSV。"
        )

    return df.sort_values("datetime").reset_index(drop=True)

@st.cache_data(ttl=3600, show_spinner=False)
def load_real_bars(code, start, end):
    raw = D.fetch_etf_60m(code, start, end)
    bars = validate_bars(raw)

    bar_days = pd.DatetimeIndex(
        bars["datetime"].dt.normalize().unique()
    ).sort_values()

    # 日线这里只用于核对日期，不参与 60 分钟信号或收益计算。
    daily, _ = D.get_prices(
        code, start.replace("-", ""), end.replace("-", ""), adjust="qfq"
    )
    daily_days = pd.DatetimeIndex(
        pd.to_datetime(daily["date"])
    ).normalize().dropna().unique().sort_values()
    daily_days = daily_days[
        (daily_days >= pd.Timestamp(start)) & (daily_days <= pd.Timestamp(end))
    ]

    if len(daily_days) == 0:
        raise ValueError("所选区间没有可用于核对的 ETF 日线日期。")

    extra = bar_days.difference(daily_days)
    if len(extra):
        sample = ", ".join(extra[:5].strftime("%Y-%m-%d"))
        raise ValueError(f"以下 60 分钟行情日期不在所选区间的日线记录中：{sample}。")

    first, last = bar_days[0], bar_days[-1]
    expected = daily_days[(daily_days >= first) & (daily_days <= last)]
    missing = expected.difference(bar_days)
    if len(missing):
        sample = ", ".join(missing[:5].strftime("%Y-%m-%d"))
        raise ValueError(
            f"60 分钟行情在实际覆盖区间内缺少 {len(missing)} 个日线交易日，"
            f"例如 {sample}。为避免跨缺失日模拟成交，已停止回测。"
        )

    n_before = int((daily_days < first).sum())
    n_after = int((daily_days > last).sum())
    return bars, n_before, n_after


def macd_features(bars):
    close = bars["close"]
    fast = close.ewm(span=12, adjust=False, min_periods=12).mean()
    slow = close.ewm(span=26, adjust=False, min_periods=26).mean()
    dif = fast - slow
    dea = dif.ewm(span=9, adjust=False, min_periods=9).mean()

    prices = close.to_numpy()
    d = dif.to_numpy()
    confirmed = np.zeros(len(bars), dtype=bool)
    prev_pivot = None

    for i in range(4, len(bars)):
        # 在第 i 根收盘时，才有足够信息确认 i-2 是否为局部低点。
        j = i - 2
        neighbors = prices[[j - 2, j - 1, j + 1, j + 2]]
        if not np.isfinite(d[j]) or not (prices[j] < neighbors).all():
            continue
        if prev_pivot is not None:
            confirmed[i] = (
                j - prev_pivot <= 48
                and prices[j] < prices[prev_pivot]
                and d[j] > d[prev_pivot]
            )
        prev_pivot = j

    return pd.DataFrame({
        "DIF": dif,
        "DEA": dea,
        "MACD柱": 2 * (dif - dea),
        "趋势成立": (dif > dea) & (dif > 0),
        "本根确认底背离": confirmed,
        "近12根有底背离": (
            pd.Series(confirmed).rolling(12, min_periods=1).max().astype(bool)
        ),
    })


def make_targets(features, require_divergence):
    """目标仓位是信号状态，不等于实际成交后的仓位。"""
    held_signal = 0
    targets, reasons = [], []

    for i, (trend, recent_div) in enumerate(
        features[["趋势成立", "近12根有底背离"]].itertuples(index=False, name=None)
    ):
        if i < WARMUP - 1:
            reason = "指标预热"
        elif not trend:
            reason = "趋势条件不成立，目标空仓"
            held_signal = 0
        elif held_signal:
            reason = "趋势仍成立，维持持有"
        elif require_divergence and not recent_div:
            reason = "趋势成立，但没有近期已确认的底背离"
        else:
            held_signal = 1
            reason = "趋势与近期底背离均满足" if require_divergence else "趋势条件成立"

        targets.append(held_signal)
        reasons.append(reason)

    return pd.DataFrame({"收盘目标": targets, "本根收盘理由": reasons})


def simulate(bars, target, cost_bps, t_plus_one=True):
    """上一根收盘目标 -> 本根开盘执行；满仓/空仓，双边比例成本。"""
    fee = cost_bps / 10_000
    pos, eq = 0, 1.0
    bought_on, prev_close = None, None
    rows = []

    for i, (ts, op, cl) in enumerate(
        bars[["datetime", "open", "close"]].itertuples(index=False, name=None)
    ):
        day = ts.normalize()
        desired = int(target.iloc[i - 1]) if i else 0
        action = "无"
        fill = np.nan

        # 开盘前的价格变动由原仓位承担，包括隔夜和午休缺口。
        if pos and prev_close is not None:
            eq *= op / prev_close

        if desired == 1 and pos == 0:
            eq /= 1 + fee
            pos, bought_on, action, fill = 1, day, "买入", op
        elif desired == 0 and pos == 1:
            if t_plus_one and bought_on == day:
                action = "T+1：卖出受限"
            else:
                eq *= 1 - fee
                pos, action, fill = 0, "卖出", op

        # 开盘成交后的仓位承担本根开盘到收盘的涨跌。
        if pos:
            eq *= cl / op

        rows.append((desired, action, fill, pos, eq))
        prev_close = cl

    return pd.DataFrame(
        rows, columns=["开盘参考目标", "开盘执行", "模拟成交参考价", "实际仓位", "净值"]
    )


def render_macd60():
    st.caption(
        "60 分钟研究版：当根收盘出信号，下一根开盘模拟执行。"
        "这里不连接模拟账户，也不使用左侧栏的日线数据。"
    )

    source = st.radio(
        "60 分钟数据来源",
        ["上传 CSV", "真实 ETF（AKShare）"],
        horizontal=True,
        key="macd60_source",
    )

    c1, c2 = st.columns(2)
    cost = c1.number_input(
        "单边总成本：手续费 + 滑点（基点）", 0.0, 100.0, 8.0
    )
    t1 = c2.checkbox("启用 T+1 卖出限制", value=True)

    if source == "上传 CSV":
        file = st.file_uploader(
            "上传单一 ETF 的 60 分钟 CSV", type=["csv"], key="macd60_csv"
        )
        if file is None:
            st.info("CSV 需要 datetime、open、close 三列，datetime 填 K 线结束时间。")
            return

        try:
            bars = load_bars(file)
        except (ValueError, TypeError) as ex:
            st.error(f"CSV 无法使用：{ex}")
            return

        st.caption(f"数据来源：上传文件 {file.name}（由上传者确认标的和价格口径）")

    else:
        # 不请求当天数据，避免盘中上传或下载到尚未收完的 K 线。
        china_tz = dt.timezone(dt.timedelta(hours=8))
        yesterday = dt.datetime.now(china_tz).date() - dt.timedelta(days=1)

        c3, c4, c5 = st.columns(3)
        code = c3.text_input("ETF 代码", "510300", key="macd60_code").strip()
        start = c4.date_input(
            "开始日期",
            yesterday - dt.timedelta(days=180),
            max_value=yesterday,
            key="macd60_start",
        )
        end = c5.date_input(
            "结束日期", yesterday, max_value=yesterday, key="macd60_end"
        )

        if len(code) != 6 or not code.isascii() or not code.isdigit():
            st.error("请输入 6 位数字 ETF 代码，例如 510300。")
            return
        if start > end:
            st.error("开始日期不能晚于结束日期。")
            return

        try:
            with st.spinner("正在获取 60 分钟行情，并与日线核对日期……"):
                bars, n_before, n_after = load_real_bars(
                    code, start.isoformat(), end.isoformat()
                )
        except Exception as ex:
            st.error(f"真实行情加载失败：{ex}")
            st.info("可以切回「上传 CSV」继续测试。页面不会自动用模拟行情替换真实行情。")
            return

        st.caption(f"数据来源：ETF {code} · AKShare 60 分钟线 · 前复权")
        if n_before or n_after:
            st.warning(
                f"接口未覆盖全部请求区间：开头少 {n_before} 个、"
                f"末尾少 {n_after} 个日线记录日。以下结果只使用实际返回的数据。"
            )

    first = bars["datetime"].iloc[0]
    last = bars["datetime"].iloc[-1]
    n_days = bars["datetime"].dt.normalize().nunique()
    st.caption(
        f"实际覆盖：{first:%Y-%m-%d} 至 {last:%Y-%m-%d}，"
        f"共 {n_days} 个交易日、{len(bars)} 根 K 线。"
    )

    # 从这里接回原来的 features = macd_features(bars) 及后续代码。

    features = macd_features(bars)

    # C 允许在零轴下入场，但仍要求 DIF 高于 DEA。
    early_features = features.assign(
        **{"趋势成立": features["DIF"] > features["DEA"]}
    )

    targets = {
        "A：MACD 趋势": make_targets(features, False),
        "B：趋势 + 底背离": make_targets(features, True),
        "C：MACD 早入场": make_targets(early_features, False),
    }

    results = {
        name: simulate(bars, decision["收盘目标"], cost, t1)
        for name, decision in targets.items()
    }
    # 同一起点、同样的买入成本。预热结束后，基准在第 61 根开盘买入。
    hold = pd.Series((np.arange(len(bars)) >= WARMUP - 1).astype(int))
    results["买入持有"] = simulate(bars, hold, cost, t1)

    daily = pd.DataFrame({name: result["净值"] for name, result in results.items()})
    daily["交易日"] = bars["datetime"].dt.normalize()
    daily = daily.iloc[WARMUP:].groupby("交易日").last()

    st.subheader("扣费后净值对比")
    st.line_chart(daily)

    cut = int(len(daily) * 0.7)
    st.caption(
        f"输入：{bars['datetime'].dt.normalize().nunique()} 个交易日，"
        f"共 {len(bars)} 根 K 线；预热：{WARMUP} 根。"
        f"实际评估：{len(daily)} 个交易日"
        f"（前段 {cut} 天，后段 {len(daily) - cut} 天）。"
    )

    summary = []
    for name in daily.columns:
        for period, path, base in [
            ("全段", daily[name], 1.0),
            ("前 70%", daily[name].iloc[:cut], 1.0),
            ("后 30%", daily[name].iloc[cut:], daily[name].iloc[cut - 1]),
        ]:
            values = np.r_[base, path.to_numpy()]
            drawdown = (values / np.maximum.accumulate(values) - 1).min()
            summary.append({
                "策略": name,
                "区间": period,
                "扣费后收益": f"{values[-1] / base - 1:.2%}",
                "日末最大回撤": f"{drawdown:.2%}",
            })
    st.dataframe(pd.DataFrame(summary), hide_index=True)
    st.caption(
        f"后段从 {daily.index[cut]:%Y-%m-%d} 开始，仓位延续、不重置。"
        "只有在看后段结果之前冻结规则和参数，后段才能作为样本外检验。"
    )

    st.subheader("全段交易概览（不含预热）")

    trade_rows = []
    for strategy_name in targets:
        evaluated = results[strategy_name].iloc[WARMUP:]
        actions = evaluated["开盘执行"]

        trade_rows.append({
            "策略": strategy_name,
            "开盘参考目标为持有的根数": int(
                evaluated["开盘参考目标"].eq(1).sum()
            ),
            "实际买入次数": int(actions.eq("买入").sum()),
            "实际卖出次数": int(actions.eq("卖出").sum()),
            "T+1 受限次数": int(actions.eq("T+1：卖出受限").sum()),
            "收盘持仓比例": f"{evaluated['实际仓位'].mean():.1%}",
            "期末是否持仓": "是" if evaluated["实际仓位"].iloc[-1] else "否",
        })

    st.dataframe(pd.DataFrame(trade_rows), hide_index=True)


    st.subheader("调仓决策卡")
    name = st.selectbox("查看策略", list(targets), key="macd60_audit_strategy")
    day = st.selectbox(
        "查看交易日", list(daily.index[::-1]),
        format_func=lambda x: x.strftime("%Y-%m-%d"),
        key="macd60_audit_date",
    )

    trace = pd.concat([bars, features, targets[name], results[name]], axis=1)
    trace["执行所参考的K线结束时间"] = bars["datetime"].shift(1)
    trace["执行所参考的信号理由"] = trace["本根收盘理由"].shift(1)
    trace = trace.rename(columns={
        "datetime": "本根K线结束时间", "open": "本根开盘价", "close": "本根收盘价"
    })
    shown = [
        "本根K线结束时间", "本根开盘价", "执行所参考的K线结束时间",
        "执行所参考的信号理由", "开盘参考目标", "开盘执行",
        "模拟成交参考价", "实际仓位", "本根收盘价", "DIF", "DEA", "MACD柱",
        "本根确认底背离", "近12根有底背离", "收盘目标", "本根收盘理由",
    ]
    st.dataframe(
        trace.loc[bars["datetime"].dt.normalize().eq(day), shown].round(5),
        hide_index=True,
    )
    st.caption(
        "表里的开盘执行来自上一根信号，不是本根收盘信号。"
        "当前未建模涨跌停、停牌成交限制、整手、最低佣金或盘口流动性；"
        "无法仅凭上传文件识别整日缺失。"
    )
