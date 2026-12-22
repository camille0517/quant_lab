"""批量下载 ETF 数据到 data/：前复权日线、不复权日线、分钟线
运行：python download_prices.py"""
import data as D

CODES = ["510300"]
START, END = "20210101", "20251231"


def main():
    for code in CODES:
        _, m1 = D.get_prices(code, START, END, refresh=True, adjust="qfq")
        _, m2 = D.get_prices(code, START, END, refresh=True, adjust="")
        _, m3 = D.get_minute(code, refresh=True)
        print(m1)
        print(m2)
        print(m3)


if __name__ == "__main__":
    main()
