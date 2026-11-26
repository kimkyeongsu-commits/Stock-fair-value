#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
적정가 밴드 분석기 (재미로 만든 지수 · 개별주 적정가)

종목 이름만 넣으면:
  1) 주가와 적정 범위  (하단 = 최근 실적 기준, 상단 = 12개월 예상 실적 기준, 중앙 = 그 중간값)
  2) 적정가 중앙 대비 괴리(%)  + 과거 분포(가운데 절반 / 위·아래 5% 선)
을 그려 줍니다.

적정 배수(PER 또는 PBR)는 그 당시 기준금리 · 회사채(장기)금리 · GDP 성장률 · 유가 변화율로
회귀해서 구합니다. 반도체주는 관례대로 PBR, 나머지는 PER 을 씁니다.

사용법
  웹 화면 :  streamlit run fair_value.py
  명령줄  :  python fair_value.py 삼성전자            → 삼성전자_적정가.html 생성
            python fair_value.py 엔비디아 --method PBR
            python fair_value.py --demo                (인터넷 없이 가상 데이터로 미리보기)

데이터 출처 (모두 무료, API 키 불필요)
  주가         : Yahoo Finance (yfinance)
  한국 PER/PBR : KRX (pykrx)
  미국 EPS/BPS : SEC EDGAR companyfacts
  거시 지표    : FRED (미 연준 경제 데이터)

※ 투자 판단용이 아닌 재미/공부용입니다.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import sys
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SEC_UA = {"User-Agent": os.environ.get("SEC_USER_AGENT", "FairValueTool personal-research fairvalue.tool@gmail.com")}
MIN_TRAIN_MONTHS = 36

# ─────────────────────────────────────────────────────────────
# 1. 종목 이름 → 티커
# ─────────────────────────────────────────────────────────────
ALIASES = {
    "엔비디아": "NVDA", "애플": "AAPL", "마이크로소프트": "MSFT", "마소": "MSFT", "테슬라": "TSLA",
    "아마존": "AMZN", "구글": "GOOGL", "알파벳": "GOOGL", "메타": "META", "페이스북": "META",
    "브로드컴": "AVGO", "마이크론": "MU", "AMD": "AMD", "인텔": "INTC", "퀄컴": "QCOM",
    "넷플릭스": "NFLX", "코카콜라": "KO", "버크셔": "BRK-B", "팔란티어": "PLTR", "오라클": "ORCL",
    "어도비": "ADBE", "세일즈포스": "CRM", "코스트코": "COST", "월마트": "WMT", "제이피모건": "JPM",
    "일라이릴리": "LLY", "램리서치": "LRCX", "어플라이드머티리얼즈": "AMAT", "ASML": "ASML",
    "TSMC": "TSM", "텍사스인스트루먼트": "TXN", "ARM": "ARM", "암홀딩스": "ARM",
}
KR_SEMIS = {"삼성전자", "SK하이닉스", "삼성전자우", "한미반도체", "DB하이텍", "리노공업", "이오테크닉스",
            "원익IPS", "HPSP", "주성엔지니어링", "ISC", "테크윙", "솔브레인", "동진쎄미켐", "하나마이크론"}


@dataclass
class Target:
    query: str
    symbol: str          # yfinance 심볼 (005930.KS, NVDA …)
    name: str
    region: str          # "KR" | "US"
    krx_code: str | None = None


def _krx_listing() -> pd.DataFrame | None:
    try:
        import FinanceDataReader as fdr
        df = fdr.StockListing("KRX")
        return df.rename(columns={"Symbol": "Code"})[["Code", "Name", "Market"]]
    except Exception:
        pass
    try:
        from pykrx import stock
        rows = []
        for mkt in ("KOSPI", "KOSDAQ"):
            for c in stock.get_market_ticker_list(market=mkt):
                rows.append((c, stock.get_market_ticker_name(c), mkt))
        return pd.DataFrame(rows, columns=["Code", "Name", "Market"])
    except Exception:
        return None


def resolve(query: str) -> Target:
    q = query.strip()
    key = q.replace(" ", "")
    # 6자리 숫자 = 한국 종목코드
    if key.isdigit() and len(key) == 6:
        lst = _krx_listing()
        row = lst[lst.Code == key].iloc[0] if lst is not None and (lst.Code == key).any() else None
        mkt = row.Market if row is not None else "KOSPI"
        nm = row.Name if row is not None else key
        return Target(q, key + (".KQ" if "KOSDAQ" in str(mkt) else ".KS"), nm, "KR", key)
    if key in ALIASES:
        return Target(q, ALIASES[key], q, "US")
    if key.upper() in ALIASES.values():
        return Target(q, key.upper(), key.upper(), "US")
    # 한글이 들어 있으면 한국 상장사부터 찾기
    if any("가" <= ch <= "힣" for ch in key):
        lst = _krx_listing()
        if lst is not None:
            names = lst.Name.str.replace(" ", "")
            hit = lst[names == key]
            if hit.empty:
                hit = lst[names.str.contains(key, regex=False)]
                if not hit.empty:  # 가장 짧은 이름(=가장 가까운 것) 선택
                    hit = hit.loc[hit.Name.str.len().sort_values().index]
            if not hit.empty:
                r = hit.iloc[0]
                suffix = ".KQ" if "KOSDAQ" in str(r.Market) else ".KS"
                return Target(q, r.Code + suffix, r.Name, "KR", r.Code)
    # 그 외: 야후 검색
    import yfinance as yf
    try:
        quotes = yf.Search(q, max_results=8).quotes
    except Exception:
        quotes = []
    for qt in quotes:
        if qt.get("quoteType") == "EQUITY":
            sym = qt["symbol"]
            if sym.endswith((".KS", ".KQ")):
                return Target(q, sym, qt.get("shortname", sym), "KR", sym.split(".")[0])
            if "." not in sym:
                return Target(q, sym, qt.get("longname") or qt.get("shortname") or sym, "US")
    # 마지막: 입력을 그대로 티커로
    return Target(q, key.upper(), key.upper(), "US")


# ─────────────────────────────────────────────────────────────
# 2. 데이터 수집
# ─────────────────────────────────────────────────────────────
def to_monthly(s: pd.Series, how: str = "last") -> pd.Series:
    s = s.dropna().copy()
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.to_period("M")
    g = s.groupby(level=0)
    return (g.last() if how == "last" else g.mean()).sort_index()


def http_get(url: str, headers=None, timeout=30):
    import requests
    r = requests.get(url, headers=headers or {"User-Agent": "Mozilla/5.0"}, timeout=timeout)
    r.raise_for_status()
    return r


def fred(series_id: str) -> pd.Series:
    r = http_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}")
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", "v"]
    s = pd.Series(pd.to_numeric(df["v"], errors="coerce").values, index=pd.to_datetime(df["date"]))
    return to_monthly(s, "mean")


# (FRED 시리즈, 발표 지연 개월, 변환)
MACRO_SPEC = {
    "US": {"기준금리": ("FEDFUNDS", 1, "level"), "회사채금리": ("BAA", 1, "level"),
           "GDP성장률": ("GDPC1", 4, "yoy"), "유가변화율": ("MCOILWTICO", 1, "yoy")},
    "KR": {"기준금리": ("IR3TIB01KRM156N", 1, "level"), "장기금리": ("IRLTLT01KRM156N", 1, "level"),
           "GDP성장률": ("NGDPRSAXDCKRQ", 4, "yoy"), "유가변화율": ("MCOILWTICO", 1, "yoy")},
}


def load_macro(region: str, index: pd.PeriodIndex) -> pd.DataFrame:
    out = {}
    for label, (sid, lag, how) in MACRO_SPEC[region].items():
        try:
            s = fred(sid)
        except Exception as e:
            print(f"  [경고] 거시지표 {label}({sid}) 로드 실패: {e}", file=sys.stderr)
            continue
        full = pd.period_range(s.index.min(), max(index.max(), s.index.max()), freq="M")
        s = s.reindex(full).ffill()
        if how == "yoy":
            s = (s / s.shift(12) - 1) * 100
        out[label] = s.shift(lag)
    df = pd.DataFrame(out)
    rate_cols = [c for c in df.columns if "금리" in c and c != "기준금리"]
    if "기준금리" in df and rate_cols:
        df["금리차"] = df[rate_cols[0]] - df["기준금리"]
    return df.reindex(index).ffill()


def yf_prices(symbol: str) -> pd.Series:
    import yfinance as yf
    h = yf.Ticker(symbol).history(period="max", interval="1d", auto_adjust=False)
    if h.empty:
        raise RuntimeError(f"주가를 못 가져왔어요: {symbol}")
    return to_monthly(h["Close"], "last")


def yf_info(symbol: str) -> dict:
    import yfinance as yf
    try:
        return yf.Ticker(symbol).info or {}
    except Exception:
        return {}


# ---- 한국: KRX PER/PBR 로 수정주가 기준 EPS/BPS 역산 (액면분할 자동 반영)
def kr_fundamentals(code: str, price: pd.Series) -> tuple[pd.Series, pd.Series]:
    if not (os.environ.get("KRX_ID") and os.environ.get("KRX_PW")):
        raise RuntimeError("한국 종목은 KRX 정보데이터시스템(data.krx.co.kr) 무료 회원 ID/비밀번호가 필요해요. "
                           "웹 화면 왼쪽 사이드바에 넣거나, 환경변수 KRX_ID / KRX_PW 로 설정해 주세요.")
    from pykrx import stock
    today = pd.Timestamp.today().strftime("%Y%m%d")
    try:
        f = stock.get_market_fundamental("20000101", today, code, freq="m")
    except Exception as e:
        raise RuntimeError(f"KRX 재무지표 조회 실패: {e} (KRX 로그인 정보 확인 / pip install -U pykrx)")
    if f is None or f.empty:
        raise RuntimeError("KRX 재무지표가 비어 있어요. KRX ID/비밀번호가 맞는지, pykrx 가 최신인지 확인해 주세요.")
    per = to_monthly(f["PER"].replace(0, np.nan))
    pbr = to_monthly(f["PBR"].replace(0, np.nan))
    p = price.reindex(per.index)
    eps = (p / per).reindex(price.index).ffill(limit=2)
    bps = (p.reindex(pbr.index) / pbr).reindex(price.index).ffill(limit=2)
    return eps, bps


# ---- 미국: SEC EDGAR
def _split_factor(splits: pd.Series):
    sp = splits[splits > 0] if splits is not None and len(splits) else pd.Series(dtype=float)
    if len(sp):
        idx = pd.DatetimeIndex(sp.index)
        sp.index = idx.tz_localize(None) if idx.tz is not None else idx

    def factor(filed: pd.Timestamp) -> float:
        return float(np.prod(sp[sp.index > filed].values)) if len(sp) else 1.0
    return factor


def sec_facts(ticker: str) -> dict:
    tick = ticker.upper().replace("-", ".")
    j = http_get("https://www.sec.gov/files/company_tickers.json", SEC_UA).json()
    cik = next((int(v["cik_str"]) for v in j.values() if v["ticker"].upper() in (tick, ticker.upper())), None)
    if cik is None:
        raise RuntimeError(f"SEC 에서 {ticker} 를 못 찾았어요 (미국 10-Q 제출 기업만 지원)")
    return http_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json", SEC_UA).json()


def sec_ttm_eps(facts: dict, splits: pd.Series) -> pd.Series:
    """분기 EPS → 최근 4분기 합(TTM). 인덱스 = 처음 공시된 달 (그때 알 수 있던 시점)."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    units = None
    for c in ("EarningsPerShareDiluted", "EarningsPerShareBasic"):
        if c in gaap and "USD/shares" in gaap[c]["units"]:
            units = gaap[c]["units"]["USD/shares"]
            break
    if not units:
        raise RuntimeError("SEC 자료에 EPS 가 없어요")
    factor = _split_factor(splits)
    rows = []
    for f in units:
        if "start" not in f:
            continue
        s, e = pd.Timestamp(f["start"]), pd.Timestamp(f["end"])
        d = (e - s).days
        kind = "Q" if 80 <= d <= 100 else "A" if 350 <= d <= 380 else None
        if kind:
            rows.append((kind, s, e, pd.Timestamp(f["filed"]), float(f["val"])))
    df = pd.DataFrame(rows, columns=["kind", "s", "e", "filed", "val"]).sort_values("filed")
    g = df.groupby(["kind", "s", "e"]).agg(val=("val", "last"), last=("filed", "last"), first=("filed", "first")).reset_index()
    g["val"] = [v / factor(l) for v, l in zip(g.val, g["last"])]

    q = g[g.kind == "Q"][["s", "e", "val", "first"]].copy()
    a = g[g.kind == "A"]
    extra = []
    for _, r in a.iterrows():  # 4분기 = 연간 − (1~3분기)
        inside = q[(q.s >= r.s - pd.Timedelta(days=5)) & (q.e <= r.e + pd.Timedelta(days=5))]
        if len(inside) == 3 and not (abs((inside.e - r.e).dt.days) <= 5).any():
            extra.append((inside.e.max() + pd.Timedelta(days=1), r.e, r.val - inside.val.sum(), r["first"]))
    if extra:
        q = pd.concat([q, pd.DataFrame(extra, columns=q.columns)])
    q["em"] = q.e.dt.to_period("M")
    q = q.sort_values("first").groupby("em").last().sort_index()
    out = {}
    ends, vals, avail = list(q.e), list(q.val), list(q["first"])
    for i in range(3, len(q)):
        span = (ends[i] - ends[i - 3]).days
        if 240 <= span <= 300:
            out[pd.Timestamp(max(avail[i - 3:i + 1])).to_period("M")] = sum(vals[i - 3:i + 1])
    s = pd.Series(out).sort_index()
    return s[~s.index.duplicated(keep="last")]


def sec_bps(facts: dict, splits: pd.Series) -> pd.Series:
    gaap = facts.get("facts", {}).get("us-gaap", {})
    dei = facts.get("facts", {}).get("dei", {})
    eq_c = next((c for c in ("StockholdersEquity",
                             "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest") if c in gaap), None)
    if eq_c is None:
        raise RuntimeError("SEC 자료에 자본총계가 없어요")
    eq = pd.DataFrame(gaap[eq_c]["units"]["USD"])
    sh_src = dei.get("EntityCommonStockSharesOutstanding") or gaap.get("CommonStockSharesOutstanding")
    sh = pd.DataFrame(sh_src["units"]["shares"])
    factor = _split_factor(splits)
    for d in (eq, sh):
        d["filed"] = pd.to_datetime(d["filed"])
        d["end"] = pd.to_datetime(d["end"])
    sh["adj"] = [v * factor(f) for v, f in zip(sh.val, sh.filed)]
    eq = eq.sort_values("filed").groupby("end").agg(val=("val", "last"), first=("filed", "first")).reset_index()
    eq = eq.sort_values("first")
    sh = sh.sort_values("filed")
    m = pd.merge_asof(eq, sh[["filed", "adj"]], left_on="first", right_on="filed", direction="backward")
    m = m.dropna(subset=["adj"])
    s = pd.Series((m.val / m.adj).values, index=m["first"].dt.to_period("M"))
    return s.groupby(level=0).last().sort_index()


@dataclass
class Dataset:
    target: Target
    method: str                    # "PER" | "PBR"
    price: pd.Series
    trail: pd.Series               # 그때 알 수 있던 최근 실적 기준 EPS 또는 BPS
    fwd_now: float | None          # 지금 시점 12개월 예상 EPS/BPS
    macro: pd.DataFrame
    currency: str = ""
    notes: list = field(default_factory=list)


def fetch(query: str, method: str = "자동") -> Dataset:
    t = resolve(query)
    print(f"▶ {t.name} ({t.symbol}) 데이터 수집 중…", file=sys.stderr)
    info = yf_info(t.symbol)
    if t.name in (t.query, t.symbol) and info.get("longName"):
        t.name = info.get("longName") if t.region == "US" else t.name
    price = yf_prices(t.symbol)
    industry = f"{info.get('industry', '')} {info.get('sector', '')}"
    if method == "자동":
        semi = "semiconductor" in industry.lower() or t.name.replace(" ", "") in KR_SEMIS
        method = "PBR" if semi else "PER"
    notes = []
    if t.region == "KR":
        eps, bps = kr_fundamentals(t.krx_code, price)
    else:
        import yfinance as yf
        splits = yf.Ticker(t.symbol).splits
        facts = sec_facts(t.symbol)
        eps = sec_ttm_eps(facts, splits)
        eps = eps.reindex(eps.index.union(price.index)).ffill().reindex(price.index)
        try:
            bps = sec_bps(facts, splits)
            bps = bps.reindex(bps.index.union(price.index)).ffill().reindex(price.index)
        except Exception as e:
            bps = pd.Series(np.nan, index=price.index)
            notes.append(f"BPS 계산 실패: {e}")
    trail = eps if method == "PER" else bps
    # PER 인데 적자가 너무 잦으면 PBR 로 전환
    if method == "PER" and (trail.dropna() > 0).mean() < 0.6 and bps.notna().sum() > MIN_TRAIN_MONTHS:
        notes.append("적자 기간이 많아 PER 대신 PBR 로 계산했어요.")
        method, trail = "PBR", bps

    fwd_eps = info.get("forwardEps")
    last_trail = trail.dropna().iloc[-1] if trail.notna().any() else None
    if method == "PER":
        fwd_now = fwd_eps
    else:
        payout = info.get("payoutRatio") or 0.3
        fwd_now = (last_trail + fwd_eps * (1 - min(max(payout, 0), 1))) if (fwd_eps and last_trail) else None
    if fwd_now is None:
        notes.append("애널리스트 예상 실적이 없어 최근 1년 실적 성장률로 12개월 예상치를 대신했어요.")
    macro = load_macro(t.region, price.index)
    return Dataset(t, method, price, trail.reindex(price.index), fwd_now, macro, info.get("currency", ""), notes)


# ─────────────────────────────────────────────────────────────
# 3. 모델
# ─────────────────────────────────────────────────────────────
def build_forward(trail: pd.Series, fwd_now: float | None) -> tuple[pd.Series, pd.Series]:
    """과거: 12개월 뒤 실제로 확인된 실적. 최근 12개월: 예상치로 추정(점선)."""
    realized = trail.shift(-12)
    tv = trail.dropna()
    g = None
    if fwd_now and len(tv) and tv.iloc[-1] > 0:
        g = fwd_now / tv.iloc[-1]
    elif len(tv) > 12 and tv.iloc[-13] > 0 and tv.iloc[-1] > 0:
        g = tv.iloc[-1] / tv.iloc[-13]
    g = float(np.clip(g, 0.5, 2.0)) if g else 1.0
    est = realized.isna() & trail.notna()
    if realized.notna().any():
        est &= trail.index > realized.last_valid_index()
    fwd = realized.copy()
    fwd[est] = trail[est] * g
    return fwd, est


class Ridge:
    def __init__(self, X: pd.DataFrame, y: pd.Series, lam: float = 0.05):
        self.mu, self.sd = X.mean(), X.std().replace(0, 1).fillna(1)
        A = np.c_[np.ones(len(X)), ((X - self.mu) / self.sd).values]
        L = lam * len(X) * np.eye(A.shape[1])
        L[0, 0] = 0
        self.beta = np.linalg.solve(A.T @ A + L, A.T @ y.values)
        self.cols = list(X.columns)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.c_[np.ones(len(X)), ((X[self.cols] - self.mu) / self.sd).values] @ self.beta


@dataclass
class Result:
    ds: Dataset
    df: pd.DataFrame
    stats: dict
    coef: pd.Series | None


def analyze(ds: Dataset) -> Result:
    df = pd.DataFrame({"주가": ds.price, "최근실적": ds.trail})
    df["예상실적"], df["예상치추정"] = build_forward(ds.trail, ds.fwd_now)
    feats = [c for c in ds.macro.columns if ds.macro[c].notna().sum() > MIN_TRAIN_MONTHS]
    df = df.join(ds.macro[feats])
    ok = (df["최근실적"] > 0) & df["주가"].notna()
    df["배수"] = np.where(ok, df["주가"] / df["최근실적"], np.nan)
    y = np.log(df["배수"])
    train = ok & df[feats].notna().all(axis=1) if feats else ok
    if train.sum() < MIN_TRAIN_MONTHS:
        raise RuntimeError(f"과거 자료가 너무 짧아요 ({int(train.sum())}개월). 최소 {MIN_TRAIN_MONTHS}개월 필요.")
    lo_clip, hi_clip = y[train].quantile(0.02), y[train].quantile(0.98)
    can_pred = df[feats].notna().all(axis=1) if feats else pd.Series(True, index=df.index)

    coef = None
    if feats:
        m = Ridge(df.loc[train, feats], y[train])
        df.loc[can_pred, "적정배수"] = np.exp(np.clip(m.predict(df.loc[can_pred]), lo_clip, hi_clip))
        coef = pd.Series(m.beta[1:], index=feats)
        # 그때 알 수 있던 값: 그 시점 이전 자료로만 학습
        pit = pd.Series(np.nan, index=df.index)
        idx = list(df.index)
        for i, p in enumerate(idx):
            tr = train & (df.index < p)
            if tr.sum() < MIN_TRAIN_MONTHS or not can_pred.loc[p]:
                continue
            if i % 3 and not np.isnan(pit.iloc[i - 1]):     # 3개월마다 재학습 (속도)
                pit.iloc[i] = np.exp(np.clip(mm.predict(df.loc[[p]])[0], *clip_pit))
                continue
            mm = Ridge(df.loc[tr, feats], y[tr])
            clip_pit = (y[tr].quantile(0.02), y[tr].quantile(0.98))
            pit.iloc[i] = np.exp(np.clip(mm.predict(df.loc[[p]])[0], *clip_pit))
        df["적정배수_당시"] = pit
    else:
        df["적정배수"] = np.exp(y.where(train).expanding().median()).ffill()
        df["적정배수_당시"] = df["적정배수"]

    for suf, col in (("", "적정배수"), ("_당시", "적정배수_당시")):
        a = df[col] * df["최근실적"].where(df["최근실적"] > 0)
        b = df[col] * df["예상실적"].where(df["예상실적"] > 0)
        b = b.fillna(a)
        df["하단" + suf] = np.fmin(a, b)
        df["상단" + suf] = np.fmax(a, b)
        df["중앙" + suf] = (df["하단" + suf] + df["상단" + suf]) / 2
        df["괴리" + suf] = (df["주가"] / df["중앙" + suf] - 1) * 100

    d = df["괴리"].dropna()
    if d.empty:
        raise RuntimeError("적정가를 계산할 수 있는 구간이 없어요.")
    last = df.dropna(subset=["중앙"]).iloc[-1]
    cur = float(last["괴리"])
    stats = {
        "기준월": str(last.name), "주가": float(last["주가"]), "하단": float(last["하단"]),
        "중앙": float(last["중앙"]), "상단": float(last["상단"]), "괴리": cur,
        "괴리_당시": float(last["괴리_당시"]) if pd.notna(last["괴리_당시"]) else None,
        "q05": float(d.quantile(0.05)), "q25": float(d.quantile(0.25)),
        "q75": float(d.quantile(0.75)), "q95": float(d.quantile(0.95)),
        "백분위": float((d < cur).mean() * 100), "시작": str(d.index[0]),
        "적정배수": float(last["적정배수"]), "현재배수": float(last["배수"]) if pd.notna(last["배수"]) else None,
    }
    stats["판정"] = verdict(stats)
    return Result(ds, df, stats, coef)


def verdict(s: dict) -> str:
    c = s["괴리"]
    if c >= s["q95"]:
        return "과열 (과거 상위 5% 수준)"
    if c >= s["q75"]:
        return "고평가 구간"
    if c > s["q25"]:
        return "적정 범위 안"
    if c > s["q05"]:
        return "저평가 구간"
    return "극단적 저평가 (과거 하위 5% 수준)"


def summary_text(r: Result) -> str:
    s, ds = r.stats, r.ds
    f = fmt_num
    lines = [
        f"{ds.target.name} ({ds.target.symbol}) · {ds.method} 기준 · {s['기준월']}",
        f"현재 주가 {f(s['주가'])} / 적정 범위 {f(s['하단'])} ~ {f(s['상단'])} (중앙 {f(s['중앙'])})",
        f"적정가 중앙 대비 {s['괴리']:+.1f}%  →  {s['판정']}",
        f"과거({s['시작']}~) 괴리 분포: 가운데 절반 {s['q25']:+.1f}% ~ {s['q75']:+.1f}%, "
        f"위 5% 선 {s['q95']:+.1f}%, 아래 5% 선 {s['q05']:+.1f}%  (지금은 하위 {s['백분위']:.0f}% 지점)",
    ]
    if s["현재배수"]:
        lines.append(f"현재 {ds.method} {s['현재배수']:.1f}배 vs 거시지표로 본 적정 {ds.method} {s['적정배수']:.1f}배")
    lines += ds.notes
    return "\n".join(lines)


def fmt_num(v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.2f}"


# ─────────────────────────────────────────────────────────────
# 4. 차트
# ─────────────────────────────────────────────────────────────
PURPLE, BAND, BLACK, ORANGE, GRAY = "#5b4fd6", "rgba(120,110,230,0.28)", "#111111", "#e0a030", "rgba(150,150,150,0.25)"


def fig_band(r: Result, mode: str = "지금 계수로 보기"):
    import plotly.graph_objects as go
    df = r.df.copy()
    suf = "" if mode.startswith("지금") else "_당시"
    x = df.index.to_timestamp()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=df["상단" + suf], line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=df["하단" + suf], fill="tonexty", fillcolor=BAND, line=dict(width=0),
                             name="적정 범위(최근 실적 ~ 12개월 예상)", hoverinfo="skip"))
    mid = df["중앙" + suf]
    est = df["예상치추정"]
    est = est.astype(bool)
    fig.add_trace(go.Scatter(x=x, y=mid.where(~est), line=dict(color=PURPLE, width=2), name="적정가 중앙"))
    if est.any():
        k = max(int(np.argmax(est.values)) - 1, 0)
        joint = pd.Series(False, index=df.index)
        joint.iloc[k] = True
        m2 = mid.where(est | joint)
        fig.add_trace(go.Scatter(x=x, y=m2, line=dict(color=PURPLE, width=2, dash="dot"),
                                 name="중앙(예상 실적 추정 구간)"))
    fig.add_trace(go.Scatter(x=x, y=df["주가"], line=dict(color=BLACK, width=1.6), name="주가(월말)"))
    s = r.stats
    last_x = x[-1]
    for lab, v, c in (("범위 상단", df["상단" + suf].dropna().iloc[-1], PURPLE),
                      ("중앙", df["중앙" + suf].dropna().iloc[-1], PURPLE),
                      ("범위 하단", df["하단" + suf].dropna().iloc[-1], PURPLE),
                      ("주가", s["주가"], BLACK)):
        fig.add_annotation(x=last_x, y=math.log10(v) if v > 0 else 0, text=f"{lab} {fmt_num(v)}", showarrow=False,
                           xanchor="left", xshift=6, font=dict(size=11, color=c))
    fig.update_layout(title=f"주가와 적정 범위 · {r.ds.target.name} · {r.ds.method} · {mode}",
                      yaxis=dict(type="log", tickformat=",.0f"), template="plotly_white", height=480, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.12), margin=dict(r=140, t=60, l=50, b=40))
    return fig


def fig_dev(r: Result):
    import plotly.graph_objects as go
    df, s = r.df, r.stats
    x = df.index.to_timestamp()
    fig = go.Figure()
    fig.add_hrect(y0=s["q25"], y1=s["q75"], fillcolor=GRAY, line_width=0,
                  annotation_text=f"정상 범위(가운데 절반) {s['q25']:+.1f}% ~ {s['q75']:+.1f}%",
                  annotation_position="top left", annotation_font_size=10)
    for q, lab in ((s["q95"], "위 5% 선"), (s["q05"], "아래 5% 선")):
        fig.add_hline(y=q, line=dict(color="gray", dash="dash", width=1),
                      annotation_text=f"{lab} {q:+.1f}%", annotation_position="right", annotation_font_size=10)
    fig.add_hline(y=0, line=dict(color="#999", width=0.6))
    fig.add_trace(go.Scatter(x=x, y=df["괴리_당시"], line=dict(color=ORANGE, width=1.4, dash="dot"),
                             name="그때 알 수 있던 자료로만 추정한 괴리"))
    fig.add_trace(go.Scatter(x=x, y=df["괴리"], line=dict(color=PURPLE, width=2), name="지금 계수로 본 괴리"))
    fig.add_annotation(x=x[-1], y=s["괴리"], text=f"<b>{s['기준월']} {s['괴리']:+.1f}%</b>", showarrow=True,
                       arrowhead=0, ax=-40, ay=-25, font=dict(size=12))
    fig.update_layout(title=f"적정가 중앙 대비 괴리(%) · {r.ds.target.name}",
                      template="plotly_white", height=380, hovermode="x unified", yaxis_ticksuffix="%",
                      legend=dict(orientation="h", y=-0.15), margin=dict(r=190, t=60, l=50, b=40))
    return fig


def write_html(r: Result, path: str, demo: bool = False):
    import html
    f1 = fig_band(r).to_html(full_html=False, include_plotlyjs="cdn")
    f2 = fig_dev(r).to_html(full_html=False, include_plotlyjs=False)
    coef = ""
    if r.coef is not None:
        coef = "<br>".join(f"{k}: {v:+.3f}" for k, v in r.coef.items())
        coef = f"<details><summary>적정 배수 회귀 계수 (표준화, log 배수 기준)</summary><p>{coef}</p></details>"
    banner = "<div class='demo'>⚠ 데모 — 가상 데이터로 만든 화면입니다. 실제 종목과 무관해요.</div>" if demo else ""
    body = html.escape(summary_text(r)).replace("\n", "<br>")
    doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(r.ds.target.name)} 적정가 밴드</title>
<style>body{{font-family:-apple-system,'Apple SD Gothic Neo','Malgun Gothic',sans-serif;max-width:1100px;margin:24px auto;padding:0 14px;color:#222}}
.box{{background:#f5f4ff;border-radius:10px;padding:14px 16px;line-height:1.7;font-size:15px}}
.demo{{background:#fff3cd;padding:10px;border-radius:8px;margin-bottom:12px}}
.small{{color:#777;font-size:12px;line-height:1.6}}</style></head><body>
{banner}<h2>{html.escape(r.ds.target.name)} 적정가 밴드</h2>
<div class="box">{body}</div>{f1}{f2}{coef}
<p class="small">하단 = 그 달까지 공시된 최근 실적 × 적정 배수, 상단 = 12개월 뒤 실적 × 적정 배수 (과거는 실제 확인된 실적,
최근 12개월은 애널리스트 예상치로 추정 · 점선), 중앙 = 두 값의 중간.<br>
적정 배수 = 기준금리 · 회사채(장기)금리 · 금리차 · GDP 성장률 · 유가 변화율로 회귀한 {r.ds.method}.
'그때 알 수 있던 값'은 각 시점 이전 자료로만 학습한 결과입니다.<br>
출처: Yahoo Finance, KRX(pykrx), SEC EDGAR, FRED · 재미/공부용이며 투자 권유가 아닙니다.</p></body></html>"""
    with open(path, "w", encoding="utf-8") as fp:
        fp.write(doc)


# ─────────────────────────────────────────────────────────────
# 5. 데모 데이터 (인터넷 없이 미리보기)
# ─────────────────────────────────────────────────────────────
def demo_dataset(seed: int = 7) -> Dataset:
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2004-01", pd.Timestamp.today().to_period("M"), freq="M")
    n = len(idx)
    rate = np.clip(3 + np.cumsum(rng.normal(0, 0.12, n)), 0.25, 6)
    bond = rate + 1.5 + np.cumsum(rng.normal(0, 0.05, n)) * 0.3
    gdp = 2.5 + 2 * np.sin(np.arange(n) / 20) + rng.normal(0, 0.4, n)
    oil = 10 * np.sin(np.arange(n) / 9) + rng.normal(0, 8, n)
    macro = pd.DataFrame({"기준금리": rate, "장기금리": bond, "GDP성장률": gdp, "유가변화율": oil}, index=idx)
    macro["금리차"] = macro["장기금리"] - macro["기준금리"]
    cyc = 1 + 0.45 * np.sin(np.arange(n) / 14)
    eps = 1500 * np.exp(np.arange(n) * 0.006) * cyc
    trail = pd.Series(np.round(eps / 12) * 12, index=idx).rolling(3).mean().bfill()
    fair_pe = np.exp(2.6 - 0.12 * (rate - 3) + 0.03 * gdp)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.93 * noise[i - 1] + rng.normal(0, 0.06)
    price = pd.Series(fair_pe * (eps * 1.08) * np.exp(noise), index=idx)
    t = Target("데모", "DEMO", "데모전자(가상)", "KR")
    return Dataset(t, "PER", price, trail, float(trail.iloc[-1] * 1.25), macro, "KRW",
                   ["※ 가상 데이터입니다."])


# ─────────────────────────────────────────────────────────────
# 6. 실행부: 웹 화면(Streamlit) / 명령줄
# ─────────────────────────────────────────────────────────────
def run_streamlit():
    import streamlit as st
    st.set_page_config(page_title="적정가 밴드 분석기", page_icon="📈", layout="wide")
    st.title("📈 적정가 밴드 분석기")
    st.caption("최근 실적(하단) ~ 12개월 예상 실적(상단) × 거시지표로 구한 적정 PER/PBR · 재미/공부용")
    c1, c2, c3 = st.columns([3, 1, 2])
    q = c1.text_input("종목 이름 또는 티커", "삼성전자", help="예: 삼성전자, SK하이닉스, 엔비디아, AAPL, 005930")
    method = c2.selectbox("기준", ["자동", "PER", "PBR"])
    mode = c3.radio("밴드 보기", ["지금 계수로 보기", "그때 알 수 있던 값"], horizontal=True)
    demo = st.checkbox("데모(가상 데이터)로 보기")
    with st.sidebar:
        st.subheader("한국 종목용 KRX 로그인")
        if os.environ.get("KRX_ID") and os.environ.get("KRX_PW"):
            st.success("KRX 로그인 정보가 설정돼 있어요.")
        else:
            st.caption("data.krx.co.kr 무료 회원가입 후 입력 (Streamlit Cloud 는 Secrets 에 넣는 걸 추천)")
            kid = st.text_input("KRX ID")
            kpw = st.text_input("KRX 비밀번호", type="password")
            if kid and kpw:
                os.environ["KRX_ID"], os.environ["KRX_PW"] = kid, kpw

    @st.cache_data(ttl=3600, show_spinner=False)
    def _run(q, method, demo):
        ds = demo_dataset() if demo else fetch(q, method)
        return analyze(ds)

    if not q and not demo:
        return
    with st.spinner("데이터 모으고 계산하는 중… (처음엔 30초~1분)"):
        try:
            r = _run(q, method, demo)
        except Exception as e:
            st.error(f"분석 실패: {e}")
            return
    s = r.stats
    m = st.columns(4)
    m[0].metric("현재 주가", fmt_num(s["주가"]))
    m[1].metric("적정가 중앙", fmt_num(s["중앙"]), f"{s['괴리']:+.1f}% 괴리", delta_color="inverse")
    m[2].metric("적정 범위", f"{fmt_num(s['하단'])} ~ {fmt_num(s['상단'])}")
    m[3].metric("판정", s["판정"].split(" (")[0], f"하위 {s['백분위']:.0f}% 지점", delta_color="off")
    st.info(summary_text(r))
    st.plotly_chart(fig_band(r, mode), width="stretch")
    st.plotly_chart(fig_dev(r), width="stretch")
    with st.expander("계산 표 / 회귀 계수"):
        if r.coef is not None:
            st.write(r.coef.rename("계수(표준화)").to_frame())
        cols = ["주가", "최근실적", "예상실적", "배수", "적정배수", "하단", "중앙", "상단", "괴리", "괴리_당시"]
        t = r.df[cols].copy()
        t.index = t.index.astype(str)
        st.dataframe(t.iloc[::-1].round(2), width="stretch")


def main():
    ap = argparse.ArgumentParser(description="종목 이름만 넣으면 적정가 밴드 분석")
    ap.add_argument("name", nargs="?", help="종목 이름 또는 티커 (예: 삼성전자, 엔비디아, AAPL)")
    ap.add_argument("--method", default="자동", choices=["자동", "PER", "PBR"])
    ap.add_argument("-o", "--out", help="저장할 HTML 경로")
    ap.add_argument("--demo", action="store_true", help="가상 데이터로 미리보기")
    a = ap.parse_args()
    if not a.name and not a.demo:
        ap.error("종목 이름을 넣어주세요. 예) python fair_value.py 삼성전자")
    ds = demo_dataset() if a.demo else fetch(a.name, a.method)
    r = analyze(ds)
    print(summary_text(r))
    out = a.out or f"{(ds.target.name if not a.demo else 'demo').replace(' ', '_').replace('/', '_')}_적정가.html"
    write_html(r, out, demo=a.demo)
    print(f"\n✔ 차트 저장: {os.path.abspath(out)}")


def _in_streamlit() -> bool:
    if "streamlit" not in sys.modules:
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if _in_streamlit():
    run_streamlit()
elif __name__ == "__main__":
    main()
