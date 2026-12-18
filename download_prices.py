import time
import yfinance as yf
import pandas as pd

TICKER = "510300.SS"   # 沪深300ETF

out = None
for attempt in range(1, 6):          # 最多尝试 5 次
    print(f"第 {attempt} 次尝试下载...")
    try:
        df = yf.download(TICKER, start="2023-01-01", end="2025-01-01",
                         auto_adjust=True, progress=False)
    except Exception as e:
        print("出错：", e)
        df = None

    if df is not None and len(df) > 0:
        out = pd.DataFrame({
            "date": df.index.strftime("%Y-%m-%d"),
            "close": df["Close"].values.ravel(),
        })
        break

    print("这次没有拿到数据，等待 60 秒后再试...")
    time.sleep(60)

if out is None:
    print("多次尝试仍然失败。请过 30 分钟以后再运行本文件。")
else:
    out.to_csv("prices.csv", index=False)
    print(out.head())
    print("下载成功，共", len(out), "行")
