import os
import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from quant_lab import realized_vol, bs_call, bs_put, forward_price, implied_vol_call

st.set_page_config(page_title="我的量化小平台", layout="wide")
st.title("📈 我的量化小平台")

CSV = "prices.csv"


# ---------- 数据函数 ----------
def make_demo(n=500):
    """生成模拟价格（仅用于演示功能，不是真实行情）"""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    rets = rng.normal(0.0002, 0.012, n)
    close = 3.5 * np.exp(np.cumsum(rets))
    return pd.DataFrame({"date": dates, "close": np.round(close, 4)})


def download(ticker, start, end):
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df is None or len(df) == 0:
        return None
    return pd.DataFrame({
        "date": pd.to_datetime(df.index),
        "close": df["Close"].values.ravel(),
    })


# ---------- 初始化数据（只在第一次打开时执行） ----------
def load_saved():
    """读取已保存的数据；如果文件是空的或格式不对，返回 None"""
    if os.path.exists(CSV):
        try:
            d = pd.read_csv(CSV)
            if len(d) > 0 and {"date", "close"}.issubset(d.columns):
                return d
        except Exception:
            pass
    return None


if "prices" not in st.session_state:
    saved = load_saved()
    if saved is not None:
        st.session_state["prices"] = saved
        st.session_state["source"] = "已保存的真实数据（prices.csv）"
    else:
        st.session_state["prices"] = make_demo()
        st.session_state["source"] = "模拟数据（演示用，不是真实行情）"



# ---------- 左侧：数据设置 ----------
st.sidebar.header("数据设置")

st.sidebar.subheader("方式一：联网下载真实数据")
ticker = st.sidebar.text_input("股票/ETF代码", "510300.SS")
start = st.sidebar.date_input("开始日期", dt.date(2023, 1, 1))
end = st.sidebar.date_input("结束日期", dt.date(2025, 1, 1))

if st.sidebar.button("联网下载并保存"):
    d = None
    with st.spinner("正在下载，请稍等..."):
        try:
            d = download(ticker, str(start), str(end))
        except Exception as e:
            st.sidebar.error(f"下载出错：{e}")
    if d is not None and len(d) > 0:
        d.to_csv(CSV, index=False)
        st.session_state["prices"] = d
        st.session_state["source"] = f"{ticker} 真实数据（已保存到 prices.csv）"
        st.sidebar.success("下载成功，已保存！")
    else:
        st.sidebar.warning("没有拿到数据，可能是被网站限流。请等 30 分钟以上再试，当前仍使用原数据。")

if st.sidebar.button("恢复为模拟数据"):
    st.session_state["prices"] = make_demo()
    st.session_state["source"] = "模拟数据（演示用，不是真实行情）"

with st.sidebar.expander("方式二：上传自己的 CSV（可选）"):
    st.caption("CSV 需包含两列：date（日期）和 close（收盘价）")
    file = st.file_uploader("选择文件", type="csv")
    if file is not None:
        st.session_state["prices"] = pd.read_csv(file)
        st.session_state["source"] = f"上传的文件：{file.name}"


# ---------- 整理数据 ----------
prices = st.session_state["prices"].copy()
prices["date"] = pd.to_datetime(prices["date"])
prices = (prices.dropna().sort_values("date")
          .drop_duplicates("date").reset_index(drop=True))

st.info(f"当前数据来源：{st.session_state['source']}，共 {len(prices)} 个交易日")


# ---------- 页面三个标签 ----------
tab1, tab2, tab3 = st.tabs(["📊 股价走势", "📉 波动率", "🧮 期权定价"])

with tab1:
    st.subheader("收盘价走势")
    st.line_chart(prices.set_index("date")["close"])
    st.write("最近 10 个交易日：")
    st.dataframe(prices.tail(10), use_container_width=True)

with tab2:
    st.subheader("年化已实现波动率")
    window = st.slider("统计窗口（交易日）", 5, 60, 20)
    rv = realized_vol(prices, window)
    chart = pd.DataFrame({"波动率": rv.values}, index=prices["date"])
    st.line_chart(chart)
    valid = rv.dropna()
    if len(valid) > 0:
        st.metric("最近的年化波动率", f"{valid.iloc[-1]:.2%}")
    else:
        st.warning("数据太少，无法计算波动率，请换一个统计窗口或数据。")


with tab3:
    st.subheader("期权定价计算")
    col1, col2 = st.columns(2)
    with col1:
        S = st.number_input("标的价格 S", value=100.0)
        K = st.number_input("执行价 K", value=100.0)
        T = st.number_input("到期时间 T（年）", value=1.0)
    with col2:
        r = st.number_input("无风险利率 r（如 0.05）", value=0.05)
        sigma = st.number_input("波动率 σ（如 0.20）", value=0.20)

    c = bs_call(S, K, T, r, sigma)
    p = bs_put(S, K, T, r, sigma)
    st.write(f"看涨期权价格：**{c:.4f}**")
    st.write(f"看跌期权价格：**{p:.4f}**")
    diff = (c - p) - forward_price(S, K, T, r)
    st.write(f"平价检验 c − p 与 S − Ke^(−rT) 的差：**{diff:.2e}**（应接近 0）")

    st.markdown("---")
    st.subheader("由市场价格反算隐含波动率")
    market_price = st.number_input("看涨期权的市场价格", value=float(round(c, 4)))
    iv = implied_vol_call(market_price, S, K, T, r)
    if pd.isna(iv):
        st.warning("这个价格违反无套利边界，请检查输入。")
    else:
        st.write(f"隐含波动率：**{iv:.2%}**")
