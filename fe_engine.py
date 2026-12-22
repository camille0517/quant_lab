"""金融工程定价内核（对应知识汇总 M1、M2、M3、M4、M6、M7、M9、M10）
约定：利率为连续复利，时间单位为年，q 为连续股息率。"""
import math
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def simple_to_cont(r_simple, tau):
    """单利转连续复利：e^{r_c * tau} = 1 + r_s * tau"""
    return math.log(1 + r_simple * tau) / tau


def _d1d2(S, K, T, r, sigma, q=0.0):
    sd = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / sd
    return d1, d1 - sd


# ---------- Black-Scholes 解析解 ----------
def bs_price(S, K, T, r, sigma, q=0.0, cp="call"):
    if T <= 0:
        intrinsic = S - K if cp == "call" else K - S
        return max(intrinsic, 0.0)
    if sigma <= 0:
        raise ValueError("波动率必须大于 0")
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    dfq, dfr = math.exp(-q * T), math.exp(-r * T)
    if cp == "call":
        return S * dfq * norm.cdf(d1) - K * dfr * norm.cdf(d2)
    return K * dfr * norm.cdf(-d2) - S * dfq * norm.cdf(-d1)


def bs_greeks(S, K, T, r, sigma, q=0.0, cp="call"):
    d1, d2 = _d1d2(S, K, T, r, sigma, q)
    sqT = math.sqrt(T)
    dfq, dfr = math.exp(-q * T), math.exp(-r * T)
    pdf = norm.pdf(d1)
    if cp == "call":
        delta = dfq * norm.cdf(d1)
        theta = (-S * dfq * pdf * sigma / (2 * sqT) - r * K * dfr * norm.cdf(d2)
                 + q * S * dfq * norm.cdf(d1))
        rho = K * T * dfr * norm.cdf(d2)
    else:
        delta = -dfq * norm.cdf(-d1)
        theta = (-S * dfq * pdf * sigma / (2 * sqT) + r * K * dfr * norm.cdf(-d2)
                 - q * S * dfq * norm.cdf(-d1))
        rho = -K * T * dfr * norm.cdf(-d2)
    gamma = dfq * pdf / (S * sigma * sqT)
    vega = S * dfq * pdf * sqT
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def black76_price(F, K, T, r, sigma, cp="call"):
    """以期货价 F 为标的的 Black-76 公式"""
    sd = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma ** 2 * T) / sd
    d2 = d1 - sd
    df = math.exp(-r * T)
    if cp == "call":
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def parity_gap(S, K, T, r, sigma, q=0.0):
    """欧式平价检验：c - p - (S e^{-qT} - K e^{-rT})，应接近 0"""
    c = bs_price(S, K, T, r, sigma, q, "call")
    p = bs_price(S, K, T, r, sigma, q, "put")
    return c - p - (S * math.exp(-q * T) - K * math.exp(-r * T))


def implied_vol(price, S, K, T, r, q=0.0, cp="call", lo=1e-4, hi=5.0):
    """隐含波动率：Brent 法在 [lo, hi] 内求根；超出无套利范围返回 nan"""
    f = lambda s: bs_price(S, K, T, r, s, q, cp) - price
    if f(lo) * f(hi) > 0:
        return float("nan")
    return brentq(f, lo, hi, xtol=1e-10)


# ---------- 二叉树（CRR）----------
def binomial_price(S, K, T, r, sigma, n=300, q=0.0, cp="call", american=False):
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not (0 < p < 1):
        raise ValueError(f"树参数不合法 p={p:.4f}，请增加步数或降低 σ、r")
    disc = math.exp(-r * dt)
    sign = 1.0 if cp == "call" else -1.0
    j = np.arange(n + 1)
    ST = S * u ** j * d ** (n - j)
    v = np.maximum(sign * (ST - K), 0.0)
    for i in range(n - 1, -1, -1):
        j = np.arange(i + 1)
        Si = S * u ** j * d ** (i - j)
        v = disc * (p * v[1:] + (1 - p) * v[:-1])
        if american:
            v = np.maximum(v, np.maximum(sign * (Si - K), 0.0))
    return float(v[0])


# ---------- 蒙特卡洛（模拟 ln S，风险中性漂移，对偶变量）----------
def mc_price(S, K, T, r, sigma, n=50000, q=0.0, cp="call", seed=42):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n // 2)
    z = np.concatenate([z, -z])
    ST = S * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * math.sqrt(T) * z)
    sign = 1.0 if cp == "call" else -1.0
    pay = math.exp(-r * T) * np.maximum(sign * (ST - K), 0.0)
    return float(pay.mean()), float(pay.std(ddof=1) / math.sqrt(len(pay)))


# ---------- 远期与远期价值 ----------
def forward_price(S, T, r, q=0.0, I=0.0):
    """F = (S e^{-qT} - I) e^{rT}；I 为现金收益现值，q 为收益率"""
    return (S * math.exp(-q * T) - I) * math.exp(r * T)


def forward_value(S, K, T, r, q=0.0, I=0.0):
    """多头远期价值 f = S e^{-qT} - I - K e^{-rT}"""
    return S * math.exp(-q * T) - I - K * math.exp(-r * T)


# ---------- 最优套保比率 ----------
def min_var_hedge(dS, dF):
    dS, dF = np.asarray(dS, float), np.asarray(dF, float)
    h = np.cov(dS, dF, ddof=1)[0, 1] / np.var(dF, ddof=1)
    r2 = np.corrcoef(dS, dF)[0, 1] ** 2
    reduction = 1 - np.var(dS - h * dF, ddof=1) / np.var(dS, ddof=1)
    return float(h), float(r2), float(reduction)


# ---------- 债券久期与凸性 ----------
def bond_risk(face, cpn, y, years, m=2):
    """返回 (价格, 修正久期 D*, 凸性 C)；cpn 为票面利率，y 为年化收益率"""
    n = int(round(years * m))
    k = np.arange(1, n + 1)
    t = k / m
    cf = np.full(n, face * cpn / m, dtype=float)
    cf[-1] += face
    pv = cf / (1 + y / m) ** k
    P = pv.sum()
    D_mod = (t * pv).sum() / P / (1 + y / m)
    C = (cf * t * (t + 1 / m) / (1 + y / m) ** (k + 2)).sum() / P
    return float(P), float(D_mod), float(C)


# ---------- 历史波动率 ----------
def hist_vol(close):
    r = np.diff(np.log(np.asarray(close, float)))
    return float(np.std(r, ddof=1) * np.sqrt(252))


# ---------- Delta 对冲回测（卖出一张看涨，每日按 BS Delta 调仓）----------
def delta_hedge(S_path, K, T, r, sigma_sell, cost=0.0003, dt=1 / 252):
    """S_path 为真实收盘价序列，T 应等于 (样本天数)/252"""
    S = np.asarray(S_path, float)
    n = len(S) - 1
    c0 = bs_price(S[0], K, T, r, sigma_sell, 0.0, "call")
    delta = bs_greeks(S[0], K, T, r, sigma_sell, 0.0, "call")["delta"]
    cash = c0 - delta * S[0] - cost * abs(delta) * S[0]
    deltas = [delta]
    for i in range(1, n + 1):
        cash *= math.exp(r * dt)
        if i < n:
            tau = T - i * dt
            new = bs_greeks(S[i], K, tau, r, sigma_sell, 0.0, "call")["delta"]
            trade = new - delta
            cash -= trade * S[i] + cost * abs(trade) * S[i]
            delta = new
            deltas.append(delta)
    payoff = max(S[-1] - K, 0.0)
    return {
        "c0": c0,
        "pnl_hedged": cash + delta * S[-1] - payoff,
        "pnl_naked": c0 * math.exp(r * T) - payoff,
        "deltas": deltas,
    }
