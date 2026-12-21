"""界面层：白色简洁风格。顶部固定导航（右上角）、首页总介绍、模块逐段介绍、数据设置面板"""
import datetime as dt
import pandas as pd
import streamlit as st

import data as D
from strategies import REGISTRY

NAV = ["首页", "数据", "研究", "回测", "模拟交易", "实盘信号", "金融工程"]

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 0.5rem; max-width: 1180px;}

/* 顶部导航：固定，向下滑动时始终可见 */
.st-key-topbar {position: sticky; top: 0; z-index: 999; background: rgba(255,255,255,0.96);
  backdrop-filter: blur(10px); border-bottom: 1px solid #eef2f7; padding: 8px 0; margin-bottom: 16px;}
.brand {font-size: 1.1rem; font-weight: 800; color: #0f172a; padding-top: 8px;}
div.stButton > button {border-radius: 999px; padding: 0.45rem 1.2rem; font-weight: 600;}

/* 首页横幅 */
.hero {text-align: center; padding: 76px 20px 60px 20px; border-radius: 28px;
  background: radial-gradient(ellipse at top, #eaf2ff 0%, #ffffff 68%);}
.pill {display: inline-block; padding: 6px 14px; border: 1px solid #dbe4f0; border-radius: 999px;
  font-size: 0.85rem; color: #475569; background: #ffffff; margin: 4px;}
.hero h1 {font-size: 3.1rem; font-weight: 850; color: #0f172a; letter-spacing: -0.5px; margin: 20px 0 14px 0;}
.hero h1 span {color: #2563eb;}
.hero p {font-size: 1.13rem; color: #64748b; line-height: 1.75; max-width: 680px; margin: 0 auto;}

/* 数据统计卡 */
.stat {background: #ffffff; border: 1px solid #eef2f7; border-radius: 18px; padding: 22px 12px;
  text-align: center; box-shadow: 0 1px 3px rgba(15,23,42,0.04);}
.stat b {display: block; font-size: 1.8rem; color: #0f172a;}
.stat span {color: #64748b; font-size: 0.9rem;}

/* 区块标题 */
.sec-title {text-align: center; margin: 70px 0 6px 0;}
.sec-title h2 {font-size: 2rem; font-weight: 800; color: #0f172a; margin: 0;}
.sec-title p {color: #64748b; margin: 8px 0 0 0;}

/* 模块介绍 */
.gap {height: 64px;}
.mtag {color: #2563eb; font-weight: 700; font-size: 0.9rem; letter-spacing: 1px;}
.mtext h3 {font-size: 1.65rem; font-weight: 800; color: #0f172a; margin: 8px 0 12px 0;}
.mtext p {color: #475569; font-size: 1.02rem; line-height: 1.75; margin: 0 0 10px 0;}
.mtext li {color: #475569; margin: 6px 0; line-height: 1.6; list-style: none;}
.mtext li::before {content: "✓  "; color: #2563eb; font-weight: 800;}
.visual {background: linear-gradient(135deg, #f0f6ff 0%, #ffffff 100%); border: 1px solid #e3ecf8;
  border-radius: 24px; height: 260px; display: flex; flex-direction: column;
  align-items: center; justify-content: center; text-align: center;}
.visual .vi {font-size: 3.4rem;}
.visual .vt {font-size: 1.2rem; font-weight: 700; color: #0f172a; margin-top: 12px;}
.visual .vs {color: #64748b; font-size: 0.92rem; margin-top: 4px;}

/* 研究流程 */
.steps {display: flex; gap: 14px; flex-wrap: wrap;}
.step {flex: 1; min-width: 160px; background: #f8fafc; border: 1px solid #eef2f7;
  border-radius: 16px; padding: 18px; color: #475569; font-size: 0.93rem; line-height: 1.6;}
.step .n {width: 30px; height: 30px; border-radius: 50%; background: #2563eb; color: #ffffff;
  display: inline-flex; align-items: center; justify-content: center; font-weight: 700; margin-bottom: 10px;}
.step b {color: #0f172a; font-size: 1rem;}

/* 统一假设 */
.assume {background: #f8fafc; border: 1px solid #eef2f7; border-radius: 16px; padding: 20px 22px;
  color: #475569; font-size: 0.93rem; line-height: 1.7; height: 100%;}
.assume b {color: #0f172a; font-size: 1.02rem;}
.foot {text-align: center; color: #94a3b8; font-size: 0.85rem; margin: 50px 0 20px 0;}
</style>
"""

MODULES = [
    {"icon": "📦", "title": "数据中心", "target": "数据", "tag": "01  DATA",
     "purpose": "统一管理市场数据：获取、清洗、质量检查和本地缓存。所有模块使用同一份数据，口径一致。",
     "bullets": ["支持 AKShare 真实 ETF 日线、CSV 导入和模拟数据",
                 "自动检查非正价格、异常涨跌幅、日期缺口",
                 "清洗后的数据可下载，便于复核"],
     "vs": "清洗 · 检查 · 缓存"},
    {"icon": "🔬", "title": "策略研究", "target": "研究", "tag": "02  RESEARCH",
     "purpose": "在统一框架中设计和比较交易策略。策略只使用当天及之前的数据产生信号。",
     "bullets": ["内置双均线、动量、布林带均值回归等策略",
                 "参数网格搜索，只在样本内选择参数",
                 "样本外单独检验，识别过拟合"],
     "vs": "策略 · 参数 · 样本内外"},
    {"icon": "📊", "title": "回测", "target": "回测", "tag": "03  BACKTEST",
     "purpose": "在历史数据上检验策略表现。次日开盘成交，计入手续费和滑点，并与买入持有对照。",
     "bullets": ["年化收益、夏普比率、最大回撤、卡玛比率",
                 "样本内外分段对比，分界线在图上标出",
                 "可调整成本，观察其对收益的影响"],
     "vs": "收益 · 风险 · 成本"},
    {"icon": "🎮", "title": "模拟交易", "target": "模拟交易", "tag": "04  PAPER TRADING",
     "purpose": "在真实历史行情中逐日推进，练习下单、成交和持仓管理。订单在下一交易日开盘成交。",
     "bullets": ["10 万元虚拟资金，逐日前进",
                 "订单、成交、资产曲线全部保存，刷新不丢失",
                 "排行榜用于课堂比较"],
     "vs": "逐日推进 · 订单 · 排行榜"},
    {"icon": "📡", "title": "实盘信号", "target": "实盘信号", "tag": "05  SIGNALS",
     "purpose": "根据最新收盘数据输出今日目标仓位，并记录信号日志。平台不连接券商，由用户手动执行。",
     "bullets": ["每日输出持有或空仓信号",
                 "信号日志可追溯每天的决策",
                 "不保存账号密码，不自动下单"],
     "vs": "每日信号 · 决策日志"},
    {"icon": "🧪", "title": "金融工程", "target": "金融工程", "tag": "06  FINANCIAL ENGINEERING",
     "purpose": "定价与风险管理实验：期权定价一致性、远期、套保比率、久期凸性和 Delta 对冲。",
     "bullets": ["解析解、二叉树、蒙特卡洛三种方法互相检验",
                 "远期价格、最优套保比率、债券久期与凸性",
                 "基于历史行情回放 Delta 对冲"],
     "vs": "定价 · 套保 · 对冲"},
]


# ---------- 导航 ----------
def _set_page():
    """顶部按钮回调：只在选中有效选项时更新；点击已选中的按钮不会跳回首页"""
    v = st.session_state.get("nav_w")
    if v:
        st.session_state["page"] = v


def _go(name):
    """首页'进入'按钮回调：同时更新页面状态和顶部导航的显示"""
    st.session_state["page"] = name
    st.session_state["nav_w"] = name


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def top_bar():
    """顶部固定导航：左侧品牌，右侧功能按钮"""
    st.session_state.setdefault("page", "首页")
    st.session_state.setdefault("nav_w", st.session_state["page"])
    with st.container(key="topbar"):
        left, right = st.columns([1, 3])
        with left:
            st.markdown('<div class="brand">📈 量化研究平台</div>', unsafe_allow_html=True)
        with right:
            if hasattr(st, "segmented_control"):
                st.segmented_control("导航", NAV, key="nav_w", on_change=_set_page,
                                     label_visibility="collapsed")
            else:
                st.radio("导航", NAV, key="nav_w", horizontal=True, on_change=_set_page,
                         label_visibility="collapsed")
    return st.session_state["page"]


# ---------- 数据设置 ----------
def global_data_top():
    with st.expander("⚙️ 数据设置（点开可切换行情来源）", expanded=False):
        src = st.radio("数据来源", ["模拟数据（演示）", "真实 ETF（AKShare）", "上传 CSV"],
                       horizontal=True, key="src")
        if src.startswith("真实"):
            c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1])
            code = c1.text_input("ETF 代码", "510300", key="etf_code",
                                 help="510300 沪深300ETF；159915 创业板ETF")
            start = c2.date_input("开始", dt.date(2021, 1, 1), key="etf_start")
            end = c3.date_input("结束", dt.date.today(), key="etf_end")
            refresh = c4.checkbox("强制重新下载", key="etf_refresh")
            try:
                raw, label = D.get_prices(code, start.strftime("%Y%m%d"),
                                          end.strftime("%Y%m%d"), refresh)
            except Exception as e:
                st.error(f"下载失败，已改用模拟数据：{e}")
                raw, label = D.make_demo(), "模拟数据（下载失败回退）"
        elif src.startswith("上传"):
            up = st.file_uploader("CSV（需 date、close 列，可选 open 列）", type="csv", key="up")
            if up is not None:
                raw, label = pd.read_csv(up), f"上传文件：{up.name}"
            else:
                raw, label = D.make_demo(), "模拟数据（未上传文件）"
        else:
            raw, label = D.make_demo(), "模拟数据（演示，非真实行情）"
    return D.clean(raw), label


# ---------- 首页 ----------
def _stat(value, label):
    return f'<div class="stat"><b>{value}</b><span>{label}</span></div>'


def _module(i, m):
    """左文右图交替排列；每个模块都有一个进入按钮"""
    gap = '<div class="gap"></div>' if i > 1 else ""
    st.markdown(gap, unsafe_allow_html=True)
    cols = st.columns([1.15, 1], gap="large")
    text_col, vis_col = (cols[0], cols[1]) if i % 2 else (cols[1], cols[0])
    bullets = "".join(f"<li>{b}</li>" for b in m["bullets"])
    with text_col:
        st.markdown(
            f'<div class="mtext"><div class="mtag">{m["tag"]}</div>'
            f'<h3>{m["icon"]} {m["title"]}</h3><p>{m["purpose"]}</p>'
            f'<ul style="padding:0">{bullets}</ul></div>',
            unsafe_allow_html=True)
        st.button(f"进入{m['title']} →", key=f"go_{m['target']}",
                  on_click=_go, args=(m["target"],))
    with vis_col:
        st.markdown(
            f'<div class="visual"><div class="vi">{m["icon"]}</div>'
            f'<div class="vt">{m["title"]}</div><div class="vs">{m["vs"]}</div></div>',
            unsafe_allow_html=True)


def page_home_v2(prices, label):
    # 第一屏：总介绍
    st.markdown(
        '<div class="hero">'
        '<span class="pill">教学用途 · 不构成投资建议</span>'
        '<h1>让量化研究<span>清晰可验证</span></h1>'
        '<p>从行情数据、策略研究、回测到模拟交易与交易信号，'
        '在一个平台中完整走完一次量化研究流程。</p>'
        f'<div style="margin-top:22px"><span class="pill">当前数据：{label}</span>'
        f'<span class="pill">共 {len(prices)} 个交易日</span></div>'
        '</div>',
        unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(_stat(len(MODULES), "核心功能模块"), unsafe_allow_html=True)
    s2.markdown(_stat(len(REGISTRY), "内置策略"), unsafe_allow_html=True)
    s3.markdown(_stat(len(prices), "可用交易日"), unsafe_allow_html=True)
    s4.markdown(_stat("10 万", "模拟交易初始资金"), unsafe_allow_html=True)

    # 向下滑动：依次介绍各模块
    st.markdown('<div class="sec-title"><h2>平台功能</h2>'
                '<p>向下滑动，了解每个模块的用途</p></div>', unsafe_allow_html=True)
    for i, m in enumerate(MODULES, start=1):
        _module(i, m)

    # 研究流程
    st.markdown('<div class="sec-title"><h2>标准研究流程</h2>'
                '<p>每一步的结果都是下一步的输入</p></div>', unsafe_allow_html=True)
    steps = [("数据", "获取并清洗行情，检查质量"),
             ("研究", "设计策略，在样本内选参数"),
             ("回测", "次日开盘成交，计入成本"),
             ("模拟", "逐日推进，检验执行纪律"),
             ("信号", "输出今日信号，人工执行")]
    st.markdown('<div class="steps">' + "".join(
        f'<div class="step"><div class="n">{i}</div><b>{a}</b><br>{b}</div>'
        for i, (a, b) in enumerate(steps, start=1)) + '</div>', unsafe_allow_html=True)

    # 统一假设
    st.markdown('<div class="sec-title"><h2>平台统一假设</h2>'
                '<p>所有模块遵守同一套规则</p></div>', unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3)
    a1.markdown('<div class="assume"><b>信号与成交</b><br>第 t 日收盘后产生信号，只使用当日及之前的数据；第 t+1 日开盘价成交。</div>',
                unsafe_allow_html=True)
    a2.markdown('<div class="assume"><b>成本与仓位</b><br>手续费 0.03%（最低 5 元），滑点 5 个基点；只做多或空仓，不加杠杆。</div>',
                unsafe_allow_html=True)
    a3.markdown('<div class="assume"><b>评价标准</b><br>与买入持有对照；夏普比率使用年化 2% 无风险利率；样本内外分开检验。</div>',
                unsafe_allow_html=True)

    st.markdown('<div class="foot">量化研究平台 · 教学用途 · 数据仅供学习参考，不构成任何投资建议</div>',
                unsafe_allow_html=True)
