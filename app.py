import ast
import datetime as dt
import hashlib
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import paper as P
from backtest import grid_search, perf, run_backtest
from fe_lab import render_lab
from macd60 import render_macd60
from strategies import GRIDS, REGISTRY
from ui import inject_css, page_home_v2, top_bar


st.set_page_config(
    page_title="二级市场量化平台",
    page_icon="📈",
    layout="wide",
)

RF = 0.02
LAYOUT = dict(
    margin=dict(l=10, r=10, t=50, b=10),
    hovermode="x unified",
)
CHINA_TZ = dt.timezone(dt.timedelta(hours=8))


# ---------- 全局数据 ----------
def global_data_panel():
    st.sidebar.header("🗂 数据")
    src = st.sidebar.radio(
        "数据来源",
        ["真实 ETF（AKShare）", "模拟数据（演示）", "上传 CSV"],
    )

    qfq, raw, code = None, None, None
    label = ""

    if src.startswith("真实"):
        code = st.sidebar.text_input(
            "ETF 代码",
            "510300",
            help="历史回放暂只支持 510300。",
        ).strip()

        c1, c2 = st.sidebar.columns(2)
        start = c1.date_input("开始", dt.date(2021, 1, 1))
        end = c2.date_input("结束", dt.datetime.now(CHINA_TZ).date())
        refresh = st.sidebar.button("重新下载日线")

        if len(code) != 6 or not code.isascii() or not code.isdigit():
            st.sidebar.warning("请输入 6 位 ETF 代码，例如 510300。")
        elif start > end:
            st.sidebar.warning("开始日期不能晚于结束日期。")
        else:
            s, e = start.strftime("%Y%m%d"), end.strftime("%Y%m%d")

            try:
                q_df, q_label = D.get_prices(
                    code, s, e, refresh=refresh, adjust="qfq"
                )
                q = D.clean(q_df)
                if q.empty:
                    raise ValueError("没有有效的前复权收盘价。")
                qfq, label = q, q_label
            except Exception as ex:
                st.sidebar.error(f"前复权日线不可用：{ex}")

            if qfq is not None:
                try:
                    r_df, _ = D.get_prices(
                        code, s, e, refresh=refresh, adjust=""
                    )
                    r = D.clean(r_df, for_execution=True)
                    if r.empty:
                        raise ValueError("没有可用的不复权日线日期。")
                    raw = r
                except Exception as ex:
                    st.sidebar.warning(f"不复权日线不可用，不能启动回放：{ex}")

    elif src.startswith("上传"):
        up = st.sidebar.file_uploader(
            "CSV（需 date、close 列，可选 open 列）",
            type="csv",
        )
        if up is not None:
            try:
                q = D.clean(pd.read_csv(up))
                if q.empty:
                    raise ValueError("没有有效日线。")
                qfq = q
                label = f"上传文件：{up.name}（仅用于展示和回测）"
            except Exception as ex:
                st.sidebar.error(f"CSV 读取失败：{ex}")

    if qfq is None:
        qfq = D.make_demo()
        label = "模拟数据（演示，不用于撮合）"

    st.sidebar.caption(f"当前数据：{label}，共 {len(qfq)} 个交易日")
    return qfq, raw, label, code


# ---------- 数据 ----------
def page_data(qfq, raw, label):
    st.header("数据中心")

    st.subheader("展示与回测数据")
    st.caption(label)
    st.dataframe(D.quality_report(qfq), hide_index=True)

    fig = go.Figure(go.Scatter(x=qfq["date"], y=qfq["close"], name="收盘价"))
    fig.update_layout(title="收盘价走势", height=380, **LAYOUT)
    st.plotly_chart(fig)

    with st.expander("查看最近 100 根日线"):
        st.dataframe(qfq.tail(100), hide_index=True)

    st.download_button(
        "下载展示与回测数据",
        qfq.to_csv(index=False).encode("utf-8-sig"),
        "prices_clean.csv",
        "text/csv",
    )

    if raw is not None:
        with st.expander("不复权撮合数据（缺失开盘价不补齐）"):
            st.dataframe(D.quality_report(raw), hide_index=True)
            st.dataframe(raw.tail(100), hide_index=True)


# ---------- 研究 ----------
def page_research(qfq):
    st.header("策略研究")
    name = st.selectbox("选择策略", list(REGISTRY))
    cls = REGISTRY[name]
    st.info(f"**{cls.name}**：{cls.desc}")

    with st.expander("方法说明"):
        st.markdown(cls.__doc__ or "暂无方法说明。")

    sig = cls().target(qfq)
    fig = go.Figure(go.Scatter(x=qfq["date"], y=qfq["close"], name="收盘价"))
    fig.add_scatter(
        x=qfq["date"],
        y=sig * qfq["close"].max() * 0.98,
        mode="lines",
        name="目标仓位（1=持有）",
        line=dict(dash="dot"),
    )
    fig.update_layout(title="价格与信号", height=380, **LAYOUT)
    st.plotly_chart(fig)

    in_ratio = st.slider("样本内比例", 50, 80, 70, key="rs_in") / 100
    if st.button("运行参数网格"):
        table = grid_search(qfq, cls, GRIDS[name], in_ratio)
        st.dataframe(table.round(4), hide_index=True)
        st.caption("按样本内夏普排序；样本外结果只用于检验。")
        st.download_button(
            "下载研究结果",
            table.to_csv(index=False).encode("utf-8-sig"),
            "research.csv",
            "text/csv",
        )


# ---------- 回测 ----------
def page_backtest(qfq):
    st.header("回测")
    mode = st.radio(
        "回测周期",
        ["日线策略", "60 分钟 MACD"],
        horizontal=True,
        key="bt_cycle",
    )
    if mode == "60 分钟 MACD":
        render_macd60()
        return

    if len(qfq) < 3:
        st.warning("日线太少，请扩大日期范围。")
        return

    st.caption(
        "本页的日线回测用前复权价格和回测费用参数。"
        "交易工作台用不复权价格、最低佣金和独立撮合规则，结果可能不同。"
    )

    c1, c2, c3, c4 = st.columns(4)
    name = c1.selectbox("策略", list(REGISTRY), key="bt_name")
    cost = c2.number_input("手续费（基点）", 0.0, 30.0, 3.0)
    slip = c3.number_input("滑点（基点）", 0.0, 50.0, 5.0)
    in_ratio = c4.slider("样本内比例", 50, 80, 70, key="bt_in") / 100
    ptxt = st.text_input("策略参数", "{}", help="例如 {'fast': 10, 'slow': 60}")

    try:
        params = ast.literal_eval(ptxt)
        if not isinstance(params, dict):
            raise ValueError("参数必须是字典。")
        out = run_backtest(qfq, REGISTRY[name](**params).target(qfq), cost, slip)
    except (SyntaxError, TypeError, ValueError) as ex:
        st.error(f"无法运行回测：{ex}")
        return

    if len(out) < 3:
        st.warning("回测结果太少，请扩大日期范围。")
        return

    cut = max(1, min(int(len(out) * in_ratio), len(out) - 1))
    cut_date = out["date"].iloc[cut]

    def row(x):
        return {
            "总收益": f"{x['total']:.2%}",
            "年化收益": f"{x['ann']:.2%}",
            "年化波动": f"{x['vol']:.2%}",
            "夏普比率": f"{x['sharpe']:.2f}",
            "最大回撤": f"{x['mdd']:.2%}",
            "卡玛比率": f"{x['calmar']:.2f}",
        }

    st.table(pd.DataFrame({
        "策略": row(perf(out["strat"], RF)),
        "买入持有": row(perf(out["bench"], RF)),
    }))

    with st.expander("样本内外对比"):
        st.table(pd.DataFrame({
            "样本内": row(perf(out["strat"].iloc[:cut], RF)),
            "样本外": row(perf(out["strat"].iloc[cut:], RF)),
        }))
        st.caption(f"分界日期：{cut_date:%Y-%m-%d}。历史表现不代表未来收益。")

    fig = go.Figure()
    fig.add_scatter(x=out["date"], y=out["eq"], name="策略净值")
    fig.add_scatter(
        x=out["date"],
        y=out["eq_bench"],
        name="买入持有",
        line=dict(dash="dot"),
    )
    fig.add_vline(x=cut_date, line_dash="dash")
    fig.update_layout(title="净值曲线（起点为 1）", height=380, **LAYOUT)
    st.plotly_chart(fig)

    dd = out["eq"] / out["eq"].cummax() - 1
    fig2 = go.Figure(go.Scatter(
        x=out["date"],
        y=dd,
        fill="tozeroy",
        name="回撤",
    ))
    fig2.update_layout(title="策略回撤", height=260, **LAYOUT)
    st.plotly_chart(fig2)


# ---------- 模拟交易 ----------
def page_paper(qfq, raw, code):
    st.header("交易工作台｜日线历史回放")
    st.caption("虚拟资金、模拟订单。不连接券商，不使用实时行情。")

    # 这个请求头必须由完成认证的 Caddy 覆盖写入。
    # Streamlit 只监听 127.0.0.1，不能直接暴露到公网。
    username = st.context.headers.get("X-Class-User", "").strip()
    if not username:
        st.error("未识别到班级账号，请通过班级网站的 HTTPS 链接登录。")
        return

    st.caption(f"当前班级账号：{username}")

    if code != "510300" or raw is None:
        st.info("请在左侧选择「真实 ETF（AKShare）」，输入 510300，并加载日线。")
        return

    # 只用今天以前的日线，避免把盘中行情当作已收盘数据。
    today = pd.Timestamp(dt.datetime.now(CHINA_TZ).date())
    q = qfq.loc[qfq["date"] < today].reset_index(drop=True)
    r = raw.loc[raw["date"] < today].reset_index(drop=True)

    if r.empty:
        st.warning("没有已结束的不复权日线，请检查左侧的日期范围。")
        return

    if len(q) < P.WARMUP_BARS:
        st.warning(
            f"只有 {len(q)} 根已结束的前复权日线，回放需要至少 "
            f"{P.WARMUP_BARS} 根日线预热。请把开始日期调早。"
        )
        return

    # 保留两份日线中出现的日期；缺失的不复权开盘价不补齐。
    dates = pd.DatetimeIndex(q["date"]).union(pd.DatetimeIndex(r["date"]))
    dates = dates.sort_values()
    prices = (
        r.set_index("date")[["open", "close"]]
        .reindex(dates)
        .rename_axis("date")
        .reset_index()
    )

    last_day = len(prices) - 1
    warmup_day = int(dates.searchsorted(q["date"].iloc[P.WARMUP_BARS - 1]))
    first_day = max(warmup_day, last_day - 60)

    if first_day >= last_day:
        st.warning("预热完成后没有下一回放日，请扩大日期范围。")
        return

    # 账本同时绑定登录账号、标的和行情快照。
    # 不从页面输入或 URL 参数读取账本 ID。
    digest = hashlib.sha256(f"{username}:{code}".encode("utf-8"))
    for frame in (prices, q[["date", "close"]]):
        digest.update(
            pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
        )
    digest.update(f"{first_day}:{last_day}".encode("ascii"))
    account = "class-daily-v1:" + digest.hexdigest()

    acc = P.get_account(account, first_day)
    i = acc["day_idx"]
    if not first_day <= i <= last_day:
        st.error("账本回放日期不在当前数据范围内，无法继续。")
        return

    current = prices.iloc[i]
    cur = current["date"]
    close = current["close"]

    st.subheader(f"{code} · 回放至 {cur:%Y-%m-%d} 收盘")
    a, b, c = st.columns(3)

    if acc["shares"] == 0:
        total_text = f"¥{acc['cash']:,.2f}"
    elif pd.notna(close):
        total = acc["cash"] + acc["shares"] * float(close)
        total_text = f"¥{total:,.2f}"
    else:
        total_text = "暂无估值"

    a.metric("模拟总资产", total_text)
    b.metric("现金余额", f"¥{acc['cash']:,.2f}")
    c.metric("持仓份额", f"{acc['shares']:,}")

    history = q.loc[q["date"] <= cur]
    if not history.empty and history["date"].iloc[-1] == cur:
        sig = int(
            REGISTRY["双均线"](fast=20, slow=60).target(history).iloc[-1]
        )
        st.info(f"历史参考信号：{'持有' if sig == 1 else '空仓'} · 日线双均线 20/60")
    else:
        st.info("本回放日缺少前复权收盘数据，没有新的策略信号。")

    ref_text = f"¥{close:.3f}" if pd.notna(close) else "缺失"
    st.caption(
        f"当日不复权收盘参考价：{ref_text}，不是成交价。"
        f"下一回放日以不复权开盘价撮合，计入 {P.SLIP:.2%} 滑点；"
        f"佣金 {P.FEE_RATE:.2%}，每笔最低 ¥{P.MIN_FEE:.2f}。"
        "开盘价无效时不成交、不顺延。"
    )

    if i >= last_day:
        st.info("已到本次回放终点，不能再提交订单。")
    else:
        with st.form(f"daily_order_{account}_{i}"):
            side = st.radio("方向", ["买入", "卖出"], horizontal=True)
            qty = st.number_input(
                "数量（份）",
                min_value=P.LOT,
                value=P.LOT,
                step=P.LOT,
            )
            submit = st.form_submit_button("确认提交模拟订单")

        if submit:
            try:
                oid = P.place_order(
                    account,
                    side,
                    int(qty),
                    cur.strftime("%Y-%m-%d"),
                    expected_day=i,
                    last_day=last_day,
                )
                st.success(f"模拟订单 #{oid} 已提交：待成交。")
            except ValueError as ex:
                st.warning(str(ex))

        if st.button("推进到下一回放日", key=f"daily_step_{account}_{i}"):
            P.step(account, prices, expected_day=i)
            st.rerun()

    st.subheader("订单")
    orders = P.orders_df(account)
    if orders.empty:
        st.caption("暂无订单。")
    else:
        st.dataframe(orders, hide_index=True)

    st.subheader("成交")
    fills = P.fills_df(account)
    if fills.empty:
        st.caption("暂无成交。")
    else:
        st.dataframe(fills, hide_index=True)

    with st.expander("回放范围和规则"):
        st.write(
            f"本次范围：{prices['date'].iloc[first_day]:%Y-%m-%d}"
            f" 至 {prices['date'].iloc[last_day]:%Y-%m-%d}。"
        )
        st.write(
            "回放按两份日线中出现的日期推进。若数据源整天漏报，"
            "当前版本没有独立交易日历，无法识别该遗漏。"
            "涨跌停用上一回放日收盘价估算，不模拟盘口排队。"
        )
        st.write(
            "账本绑定当前账号和行情快照。切换日期范围或重新下载后，"
            "如果行情内容变了，会打开另一份账本，旧记录不会被删除。"
        )


# ---------- 主流程 ----------
inject_css()
page = top_bar()
qfq, raw, label, code = global_data_panel()

if page == "首页":
    page_home_v2(qfq, label)
elif page == "数据":
    page_data(qfq, raw, label)
elif page == "研究":
    page_research(qfq)
elif page == "回测":
    page_backtest(qfq)
elif page == "模拟交易":
    if os.environ.get("ENABLE_LOCAL_REPLAY") == "1":
        page_paper(qfq, raw, code)
    else:
        st.info("班级模拟交易尚未启用。")
elif page == "实盘信号":
    st.info("实时交易尚未开放。请使用「模拟交易」中的历史回放工作台。")
elif page == "金融工程":
    render_lab(qfq, label)
else:
    st.error(f"未知页面「{page}」。请检查 ui.py 中的导航名称。")
