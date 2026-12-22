from quant_lab import load_prices, realized_vol, run_tests


def show_menu():
    print("\n====== 我的量化小平台 ======")
    print("1. 查看最近的股价")
    print("2. 计算波动率")
    print("3. 运行公式检验")
    print("0. 退出")


def main():
    while True:
        show_menu()
        choice = input("请输入数字后按回车：").strip()

        if choice == "1":
            prices = load_prices("prices.csv")
            print(prices.tail(5))

        elif choice == "2":
            prices = load_prices("prices.csv")
            rv = realized_vol(prices, 20).dropna().iloc[-1]
            print(f"最近20个交易日的年化波动率：{rv:.2%}")

        elif choice == "3":
            run_tests()

        elif choice == "0":
            print("再见！")
            break

        else:
            print("没有这个选项，请重新输入。")


if __name__ == "__main__":
    main()
