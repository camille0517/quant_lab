import ast
import datetime as dt
import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import paper as P
from strategies import REGISTRY, GRIDS
from backtest import run_backtest, perf, grid_search
from fe_lab import render_lab
from ui import inject_css, top_bar, global_data_top, page_home_v2


st.set_page_config(page_title="量化研究平台", page_icon="📈", layout="wide")
RF = 0.02
LAYOUT = dict(margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified")


# ---------- 全局数据：所有模块共用同一口径 ----------
def global_data():
    st.sidebar.header("🗂 数据")
    src = st.sidebar.radio("数据来源", ["模拟数据（演示）", "真实 ETF（AKShare）", "上传 CSV"])
    if src.startswith("真实"):
        code = st.sidebar.text_input("ETF 代码", "510300", help="510300 沪深300ETF；159915 创业板ETF")
        c1, c2 = st.sidebar.columns(2)
        start = c1.date_input("开始", dt.date(2021, 1, 1))
        end = c2.date_input("结束", dt.date.today())
        refresh = st.sidebar.checkbox("强制重新下载")
        try:
            raw, label = D.get_prices(code, start.strftime("%Y%m%d"), end.strftime("%Y%m%d"), refresh)
        except Exception as e:
            st.sidebar.error(f"下载失败，已改用模拟数据：{e}")
            raw, label = D.make_demo(), "模拟数据（下载失败回退）"
    elif src.startswith("上传"):
        up = st.sidebar.file_uploader("CSV（需 date、close 列，可选 open 列）", type="csv")
        raw, label = (pd.read_csv(up), f"上传文件：{up.name}") if up else (D.make_demo(), "模拟数据（未上传）")
    else:
        raw, label = D.make_demo(), "模拟数据（演示，非真实行情）"
    prices = D.clean(raw)
    st.sidebar.caption(f"当前数据：{label}，共 {len(prices)} 个交易日")
    return prices, label


# ---------- 首页 ----------
def page_home(prices, label):
    st.title("📈 量化研究平台")
    st.write("平台按照 **数据 → 研究 → 回测 → 模拟交易 → 实盘信号** 的流程组织，"
             "并附带金融工程实验室（定价与风险）。")
    items = [("1 数据", "市场数据、清洗、质量检查、本地缓存"),
             ("2 研究", "策略库、参数网格、样本内外划分"),
             ("3 回测", "次日开盘成交、手续费、滑点、基准对照"),
             ("4 模拟交易", "逐日推进、次日成交、记录保存、排行榜"),
             ("5 实盘信号", "输出今日目标仓位，不接券商，人工执行")]
    for col, (t, d) in zip(st.columns(5), items):
        col.markdown(f"**{t}**\n\n{d}")
    with st.expander("平台的基本假设（所有模块统一）"):
        st.markdown("""
- 信号：第 t 日收盘后产生，只使用第 t 日及之前的数据。
- 成交：第 t+1 日开盘价，加 5 个基点滑点，另收 0.03% 手续费（最低 5 元）。
- 仓位：只做多或空仓，不加杠杆，不做空。
- 基准：买入持有。夏普比率使用年化 2% 的无风险利率。
- 未考虑：停牌、涨跌停无法成交、融资融券成本。
""")
    st.info("当前数据来源：" + label)


# ---------- 1 数据 ----------
def page_data(prices, label):
    st.header("1 数据中心")
    st.caption("所有数据先清洗（排序、去重、类型转换、补齐开盘价），再做质量检查。")
    st.dataframe(D.quality_report(prices), hide_index=True)
    fig = go.Figure(go.Scatter(x=prices["date"], y=prices["close"], name="收盘价"))
    fig.update_layout(title=f"收盘价走势（{label}）", height=380, **LAYOUT)
    st.plotly_chart(fig)
    with st.expander("查看最近 100 个交易日"):
        st.dataframe(prices.tail(100), hide_index=True)
    st.download_button("下载清洗后的数据", prices.to_csv(index=False).encode("utf-8-sig"),
                       "prices_clean.csv", "text/csv")


# ---------- 2 研究 ----------
def page_research(prices):
    st.header("2 策略研究")
    name = st.selectbox("选择策略", list(REGISTRY))
    cls = REGISTRY[name]
    st.info(f"**{cls.name}**：{cls.desc}")
    with st.expander("方法说明"):
        st.markdown(cls.__doc__)

    st.subheader("信号图（默认参数）")
    sig = cls().target(prices)
    fig = go.Figure(go.Scatter(x=prices["date"], y=prices["close"], name="收盘价"))
    fig.add_scatter(x=prices["date"], y=sig * prices["close"].max() * 0.98,
                    mode="lines", name="目标仓位（1=持有）", line=dict(dash="dot"))
    fig.update_layout(title="价格与信号", height=380, **LAYOUT)
    st.plotly_chart(fig)

    st.subheader("参数研究（只在样本内选参数）")
    in_ratio = st.slider("样本内比例（前一部分用于选参数）", 50, 80, 70) / 100
    if st.button("运行参数网格"):
        table = grid_search(prices, cls, GRIDS[name], in_ratio)
        st.dataframe(table.round(4), hide_index=True)
        st.caption("排序依据是样本内夏普。样本外结果只用于检验策略，不能回头用来挑参数，否则就是过拟合。")
        st.download_button("下载研究结果", table.to_csv(index=False).encode("utf-8-sig"),
                           "research.csv", "text/csv")


# ---------- 3 回测 ----------
def page_backtest(prices):
    st.header("3 回测")
    c1, c2, c3, c4 = st.columns(4)
    name = c1.selectbox("策略", list(REGISTRY), key="bt_name")
    cost = c2.number_input("手续费（基点）", 0.0, 30.0, 3.0)
    slip = c3.number_input("滑点（基点）", 0.0, 50.0, 5.0)
    in_ratio = c4.slider("样本内比例", 50, 80, 70) / 100
    ptxt = st.text_input("策略参数（字典写法）", "{}", help="例如 {'fast': 10, 'slow': 60}，可从研究页选定")
    try:
        params = ast.literal_eval(ptxt)
    except Exception:
        st.error("参数格式不对，请写成字典，例如 {'fast': 10, 'slow': 60}")
        return

    cls = REGISTRY[name]
    out = run_backtest(prices, cls(**params).target(prices), cost, slip)
    cut = int(len(out) * in_ratio)
    cut_date = out["date"].iloc[cut]

    def row(x):
        return {"总收益": f"{x['total']:.2%}", "年化收益": f"{x['ann']:.2%}",
                "年化波动": f"{x['vol']:.2%}", "夏普比率": f"{x['sharpe']:.2f}",
                "最大回撤": f"{x['mdd']:.2%}", "卡玛比率": f"{x['calmar']:.2f}"}

    s, b = perf(out["strat"], RF), perf(out["bench"], RF)
    table = pd.DataFrame({"策略": row(s), "买入持有": row(b)})
    extra = pd.DataFrame({"策略": {"换仓次数": int((out["trade"] > 0).sum()),
                                   "平均持仓比例": f"{out['pos'].mean():.0%}"},
                          "买入持有": {"换仓次数": 1, "平均持仓比例": "100%"}})
    st.table(pd.concat([table, extra]))

    st.subheader("样本内外对比")
    ins, oos = perf(out["strat"].iloc[:cut], RF), perf(out["strat"].iloc[cut:], RF)
    st.table(pd.DataFrame({"样本内": row(ins), "样本外": row(oos)}))
    st.caption(f"分界日期：{cut_date:%Y-%m-%d}。如果样本内很好、样本外明显变差，说明策略可能只是拟合了历史。")

    fig = go.Figure()
    fig.add_scatter(x=out["date"], y=out["eq"], name="策略净值")
    fig.add_scatter(x=out["date"], y=out["eq_bench"], name="买入持有", line=dict(dash="dot"))
    fig.add_vline(x=cut_date, line_dash="dash", annotation_text="样本内 | 样本外")
    fig.update_layout(title="净值曲线（起点为 1）", height=380, **LAYOUT)
    st.plotly_chart(fig)

    dd = out["eq"] / out["eq"].cummax() - 1
    fig2 = go.Figure(go.Scatter(x=out["date"], y=dd, fill="tozeroy", name="回撤"))
    fig2.update_layout(title="策略回撤", height=260, **LAYOUT)
    st.plotly_chart(fig2)


# ---------- 4 模拟交易 ----------
def page_paper(prices, label):
    st.header("4 模拟交易")
    st.caption("规则：当日下单，**下一交易日开盘价**成交，每笔扣手续费并计入滑点。"
               "初始 10 万元虚拟资金，记录保存在本机，刷新网页不丢失。")
    player = st.text_input("玩家名（用来区分账户，建议用学号或姓名拼音）")
    if not player:
        st.info("请先输入玩家名。")
        return
    acc = P.get_account(player)
    i = acc["day_idx"]
    close = prices["close"].iloc[i]
    total = acc["cash"] + acc["shares"] * close

    b1, b2, b3 = st.columns(3)
    if b1.button("▶ 前进 1 天"):
        P.step(player, 1, prices)
        st.rerun()
    if b2.button("▶▶ 前进 5 天"):
        P.step(player, 5, prices)
        st.rerun()
    if b3.button("🔁 清空账户"):
        P.reset(player)
        st.rerun()

    st.markdown(f"### 当前日期：{prices['date'].iloc[i]:%Y-%m-%d}（收盘 {close:.3f}）")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("总资产", f"{total:,.0f}")
    m2.metric("可用现金", f"{acc['cash']:,.0f}")
    m3.metric("持有股数", f"{acc['shares']:,}")
    m4.metric("收益率", f"{total / P.INIT_CASH - 1:+.2%}")

    # 参考信号只使用当天及之前的数据
    sig = REGISTRY["双均线"](fast=20, slow=60).target(prices.iloc[: i + 1]).iloc[-1]
    st.info(("参考信号（双均线 20/60）：短期趋势偏强，偏向持有。" if sig == 1
             else "参考信号（双均线 20/60）：短期趋势偏弱，偏向空仓。") + " 仅供学习，最终决定由你做出。")

    st.subheader("下单（下一交易日开盘成交）")
    qty = st.number_input(f"股数（{P.LOT} 股的整数倍）", min_value=P.LOT, value=P.LOT, step=P.LOT)
    d_str = prices["date"].iloc[i].strftime("%Y-%m-%d")
    o1, o2 = st.columns(2)
    if o1.button("🟥 买入"):
        if int(qty) % P.LOT:
            st.error("股数必须是 100 的整数倍。")
        else:
            P.place_order(player, "买入", int(qty), d_str)
            st.success("已提交买入订单，将在下一交易日开盘成交。")
    if o2.button("🟩 卖出"):
        if int(qty) % P.LOT:
            st.error("股数必须是 100 的整数倍。")
        else:
            P.place_order(player, "卖出", int(qty), d_str)
            st.success("已提交卖出订单，将在下一交易日开盘成交。")

    st.subheader("我的资产曲线")
    eq = P.equity_series(player, prices, i)
    fig = go.Figure(go.Scatter(x=eq["date"], y=eq["total"], name="我的总资产"))
    fig.add_hline(y=P.INIT_CASH, line_dash="dot", annotation_text="初始资金")
    fig.update_layout(title="总资产变化", height=340, **LAYOUT)
    st.plotly_chart(fig)

    st.subheader("订单与成交记录")
    st.write("**订单**（最近 50 条）")
    st.dataframe(P.orders_df(player), hide_index=True)
    st.write("**成交**")
    st.dataframe(P.fills_df(player), hide_index=True)

    st.subheader("排行榜")
    lb = P.leaderboard(prices)
    if len(lb):
        st.dataframe(lb.round(4), hide_index=True)
        st.caption("各玩家停留在不同日期时排名不完全公平，建议全班统一推进到同一天后再比较。")


# ---------- 5 实盘信号 ----------
def page_live(prices):
    st.header("5 实盘信号")
    st.warning("本平台不连接券商、不自动下单。这里只输出信号，由你在券商模拟盘中手动执行。")
    name = st.selectbox("策略", list(REGISTRY), key="lv_name")
    cls = REGISTRY[name]
    sig = cls().target(prices).iloc[-1]
    last = prices.iloc[-1]
    st.metric(f"最新收盘（{last['date']:%Y-%m-%d}）", f"{last['close']:.3f}")
    if sig == 1:
        st.success("今日信号：持有（目标仓位 100%）")
    else:
        st.info("今日信号：空仓（目标仓位 0%）")
    st.caption("信号只使用截至最新收盘的数据，建议下一交易日开盘执行。")

    if st.button("记录今日信号到日志"):
        os.makedirs("data", exist_ok=True)
        path = os.path.join("data", "signal_log.csv")
        row = pd.DataFrame([{"日期": f"{last['date']:%Y-%m-%d}", "策略": name,
                             "信号": "持有" if sig == 1 else "空仓"}])
        if os.path.exists(path):
            old = pd.read_csv(path)
            if ((old["日期"] == row.loc[0, "日期"]) & (old["策略"] == name)).any():
                st.info("今日该策略的信号已记录过。")
                return
            row = pd.concat([old, row])
        row.to_csv(path, index=False, encoding="utf-8-sig")
        st.success("已记录。")


# ---------- 主流程 ----------
inject_css()
page = top_bar()                       # 顶部固定导航（右上角）
prices, label = global_data_top()      # 数据设置面板

if page == "首页":
    page_home_v2(prices, label)
elif page == "数据":
    page_data(prices, label)
elif page == "研究":
    page_research(prices)
elif page == "回测":
    page_backtest(prices)
elif page == "模拟交易":
    page_paper(prices, label)
elif page == "实盘信号":
    page_live(prices)
else:
    render_lab(prices, label)
