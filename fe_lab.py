"""金融工程实验室：定价一致性、远期、套保、久期、Delta 对冲
依赖 fe_engine.py 中的数值函数。本模块为研究用途，不驱动模拟账户成交。"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import fe_engine as E

LAYOUT = dict(margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified")


def _is_demo(source):
    """判断当前是否为模拟演示数据（标签以「模拟」开头）"""
    return str(source).startswith("模拟")


def render_lab(prices, source):
    """prices：前复权日线（date, close）；source：数据来源标签（字符串）"""
    st.subheader("🧪 金融工程实验室")
    st.caption(f"当前行情来源：{source}。公式对应课程知识汇总的模块 M1–M10。")
    module = st.selectbox("选择实验", [
        "1. 定价一致性检验（解析 / 二叉树 / 蒙特卡洛）",
        "2. 远期价格与远期价值（M2）",
        "3. 最优套保比率（M3）",
        "4. 债券久期与凸性（M4）",
        "5. Delta 对冲回测（M9）",
    ], key="lab_module")
    if module.startswith("1"):
        _consistency()
    elif module.startswith("2"):
        _forward()
    elif module.startswith("3"):
        _hedge(prices, source)
    elif module.startswith("4"):
        _bond()
    else:
        _delta_hedge(prices, source)


# ---------- 实验 1：定价一致性 ----------
def _consistency():
    st.caption("同一笔欧式期权，三条路径必须算出相同价格。不一致说明参数或代码有问题。")
    c1, c2, c3 = st.columns(3)
    S = c1.number_input("标的价格 S", value=100.0, key="c_S")
    K = c2.number_input("执行价 K", value=100.0, key="c_K")
    T = c3.number_input("期限 T（年）", value=1.0, min_value=0.05, key="c_T")
    c4, c5, c6, c7 = st.columns(4)
    r = c4.number_input("利率 r（连续复利）", value=0.05, key="c_r")
    sig = c5.number_input("波动率 σ", value=0.20, min_value=0.01, key="c_sig")
    q = c6.number_input("股息率 q", value=0.0, key="c_q")
    cp = c7.radio("类型", ["call", "put"], horizontal=True, key="c_cp")
    steps = st.slider("二叉树步数", 50, 1000, 300, key="c_n")
    n_mc = st.select_slider("蒙特卡洛路径数", [10000, 50000, 200000], value=50000, key="c_mc")

    bs = E.bs_price(S, K, T, r, sig, q, cp)
    tree = E.binomial_price(S, K, T, r, sig, steps, q, cp)
    mc, se = E.mc_price(S, K, T, r, sig, n_mc, q, cp)
    iv = E.implied_vol(bs, S, K, T, r, q, cp)
    gap = E.parity_gap(S, K, T, r, sig, q)

    st.metric("BS 解析解价格", f"{bs:.4f}")
    df = pd.DataFrame({
        "方法": ["解析解 BS", "二叉树 CRR", "蒙特卡洛"],
        "价格": [bs, tree, mc],
        "与 BS 之差": [0.0, tree - bs, mc - bs],
        "判定": ["基准",
                 "通过" if abs(tree - bs) < 0.01 else "未通过（可加大步数）",
                 "通过" if abs(mc - bs) < 3 * se else "未通过（超过 3 倍标准误）"],
    })
    st.table(df.round(4))
    st.caption(f"蒙特卡洛标准误约 {se:.4f}。判定：二叉树差值 < 0.01；蒙特卡洛差值 < 3 倍标准误。")
    st.write(f"平价检验 c − p − (Se^(−qT) − Ke^(−rT)) = {gap:.2e}（应接近 0，仅对欧式期权成立）")
    st.write(f"隐含波动率反解 = {iv:.6f}（应等于输入的 σ = {sig}）")


# ---------- 实验 2：远期 ----------
def _forward():
    st.caption("课程算例：S=960，K=970，r=4.17%，T=0.5 年，远期价值 f ≈ 10.02。")
    c1, c2, c3 = st.columns(3)
    S = c1.number_input("现货价 S", value=960.0, key="f_S")
    K = c2.number_input("交割价 K", value=970.0, key="f_K")
    T = c3.number_input("剩余期限 T（年）", value=0.5, key="f_T")
    c4, c5, c6 = st.columns(3)
    r = c4.number_input("连续复利 r", value=0.0417, format="%.4f", key="f_r")
    q = c5.number_input("收益率 q（股指、外汇用）", value=0.0, key="f_q")
    I = c6.number_input("现金收益现值 I（债券、已知红利用）", value=0.0, key="f_I")
    F = E.forward_price(S, T, r, q, I)
    f = E.forward_value(S, K, T, r, q, I)
    m1, m2 = st.columns(2)
    m1.metric("远期价格 F", f"{F:.3f}")
    m2.metric("多头远期价值 f", f"{f:.3f}")


# ---------- 实验 3：套保比率 ----------
def _hedge(prices, source):
    st.caption("最优套保比率 h* = Cov(ΔS, ΔF) / Var(ΔF)。现货使用前复权日线，"
               "期货请上传 CSV（列名 date、close）。")
    if _is_demo(source):
        st.warning("当前现货是模拟数据，请先在左侧选择真实数据，结果才有意义。")
    up = st.file_uploader("上传期货日线 CSV", type="csv", key="h_up")
    if up is None:
        st.info("上传期货数据后即可计算。本页不会用模拟数据代替期货。")
        return

    fut = pd.read_csv(up)
    if not {"date", "close"}.issubset(fut.columns):
        st.error("期货 CSV 必须包含 date 和 close 两列。")
        return
    fut = fut[["date", "close"]].copy()
    fut["date"] = pd.to_datetime(fut["date"])
    fut["close"] = pd.to_numeric(fut["close"], errors="coerce")

    spot = prices[["date", "close"]].copy()
    spot["date"] = pd.to_datetime(spot["date"])

    m = (spot.merge(fut, on="date", suffixes=("_s", "_f"))
             .dropna().sort_values("date"))
    if len(m) < 30:
        st.warning(f"两个序列的共同交易日只有 {len(m)} 天，至少需要 30 天。")
        return

    dS = np.log(m["close_s"]).diff().dropna()
    dF = np.log(m["close_f"]).diff().dropna()
    h, r2, red = E.min_var_hedge(dS, dF)
    m1, m2, m3 = st.columns(3)
    m1.metric("最优套保比率 h*", f"{h:.3f}")
    m2.metric("R²（套保有效性）", f"{r2:.3f}")
    m3.metric("方差下降比例", f"{red:.1%}")
    fig = go.Figure(go.Scatter(x=dF, y=dS, mode="markers", name="日收益率"))
    fig.update_layout(title="现货收益 vs 期货收益（回归斜率即 h*）",
                      xaxis_title="期货日收益", yaxis_title="现货日收益", height=380,
                      margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig)


# ---------- 实验 4：久期与凸性 ----------
def _bond():
    c1, c2, c3, c4 = st.columns(4)
    face = c1.number_input("面值", value=100.0, key="b_F")
    cpn = c2.number_input("票面利率", value=0.03, format="%.4f", key="b_c")
    y = c3.number_input("到期收益率 y", value=0.04, format="%.4f", key="b_y")
    yrs = c4.number_input("期限（年）", value=5, min_value=1, step=1, key="b_n")
    bp = st.slider("收益率变动（基点）", -200, 200, 100, step=10, key="b_bp")

    price, dur, conv = E.bond_risk(face, cpn, y, yrs, 2)
    dy = bp / 10000
    price_new = E.bond_risk(face, cpn, y + dy, yrs, 2)[0]
    approx = price * (1 - dur * dy + 0.5 * conv * dy * dy)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("债券价格 P", f"{price:.4f}")
    m2.metric("修正久期 D*", f"{dur:.4f}")
    m3.metric("货币久期 D*·P", f"{dur * price:.4f}")
    m4.metric("凸性 C", f"{conv:.4f}")
    st.write(f"收益率变动 {bp} 基点后：精确重定价 = {price_new:.4f}，二阶近似 = {approx:.4f}，"
             f"误差 = {price_new - approx:.4f}")


# ---------- 实验 5：Delta 对冲回测 ----------
def _delta_hedge(prices, source):
    st.caption("卖出一张平值看涨期权，每个交易日按 BS Delta 调整股票仓位。"
               "卖出时的波动率默认取卖出日之前 60 个交易日的历史波动率，不使用未来数据。"
               "本页使用前复权收盘价，属于研究用途。")
    close = prices["close"].to_numpy(float)
    n_max = min(250, len(close) - 1)
    if n_max < 30:
        st.warning("数据太少，无法回测。")
        return

    c1, c2, c3, c4 = st.columns(4)
    days = c1.slider("回测天数", 20, n_max, min(60, n_max), key="d_days")
    cost = c2.number_input("单边交易成本率", value=0.0003, format="%.4f", key="d_cost")
    r = c3.number_input("无风险利率 r", value=0.02, format="%.4f", key="d_r")

    s0 = len(close) - 1 - days
    window = close[s0:]
    K = window[0]
    pre = close[max(0, s0 - 60): s0 + 1]
    sig_default = E.hist_vol(pre) if len(pre) > 10 else 0.2
    sig = c4.number_input("卖出时假设的波动率 σ", value=float(round(sig_default, 4)),
                          min_value=0.01, format="%.4f", key="d_sig")

    res = E.delta_hedge(window, K, days / 252, r, sig, cost)
    m1, m2, m3 = st.columns(3)
    m1.metric("期权权利金 c0", f"{res['c0']:.4f}")
    m2.metric("动态对冲后盈亏", f"{res['pnl_hedged']:.4f}")
    m3.metric("裸卖出（不对冲）盈亏", f"{res['pnl_naked']:.4f}")

    f1 = go.Figure(go.Scatter(y=window, name="标的收盘价"))
    f1.update_layout(title=f"回测区间价格（执行价 K = {K:.3f}）", height=300,
                     margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(f1)
    f2 = go.Figure(go.Scatter(y=res["deltas"], name="Δ"))
    f2.update_layout(title="每日对冲比率 Δ", height=260,
                     margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(f2)
    st.caption("提示：σ 设得越接近真实波动，对冲后盈亏越接近 0；交易成本越高，对冲误差越大。")
