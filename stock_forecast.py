"""
앞으로 1달(20거래일)의 주가를 낙관·중립·비관 시나리오로 그리고,
실행할 때마다 예측을 저장해 나중에 실제 주가와 비교해 준다.

설치:  pip install -U finance-datareader scikit-learn pandas numpy scipy lightgbm holidays
실행:  python stock_forecast.py                  (종목을 물어본다)
       python stock_forecast.py 현대차            (회사 이름)
       python stock_forecast.py 005930            (종목코드)
       python stock_forecast.py AAPL              (미국 종목은 영문 기호)
       python stock_forecast.py 005930 --days 10   (2주만 보기)
       python stock_forecast.py 005930 --related 000660,NVDA --event 2027-01-08:잠정실적
       python stock_forecast.py --demo            (가짜 데이터로 화면 미리 보기)

낙관선: 90% 분위 (10번 중 1번꼴로 이보다 높게 끝남)
중립선: 50% 분위 (이보다 높게 끝날 가능성과 낮게 끝날 가능성이 반반)
비관선: 10% 분위 (10번 중 1번꼴로 이보다 낮게 끝남)
기록: 이 파일 옆의 forecast_records 폴더에 저장된다. 지우면 비교 기록도 사라진다
방식: 과거에 같은 기간 동안 실제로 움직인 모습을 지금 변동성에 맞춰 수천 번 다시 뽑는 시뮬레이션
학습용 도구이며 투자 권유가 아닙니다.
"""
import argparse
import json
import os
import re
import sys
import warnings
import webbrowser
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
YEAR, FIRST = 252, 750      # 처음 750일은 학습에만 사용
H = 20                      # 예측 기간(거래일). --days로 바꾼다

NAMES = {"005930": "삼성전자", "000660": "SK하이닉스", "005380": "현대차", "035420": "NAVER",
         "035720": "카카오", "AAPL": "애플", "NVDA": "엔비디아", "TSLA": "테슬라", "MSFT": "마이크로소프트"}
RELATED = {"005930": ["000660", "NVDA", "MU", "^SOX"], "000660": ["005930", "NVDA", "MU", "^SOX"],
           "005380": ["000270", "TM"], "035420": ["035720"], "035720": ["035420"],
           "AAPL": ["MSFT", "GOOGL", "TSM"], "NVDA": ["AMD", "TSM", "^SOX"],
           "TSLA": ["GM", "NVDA"], "MSFT": ["AAPL", "GOOGL"]}
# 2027년 공식 발표 일정 (미국 결정일은 현지 날짜). 해가 바뀌면 새 일정을 넣어야 한다
FOMC = ["2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15", "2027-11-17"]
BOK = ["2027-01-14", "2027-02-25", "2027-04-09", "2027-05-27", "2027-07-15", "2027-08-26",
       "2027-10-15", "2027-11-25"]
COMPANY_EVENTS = {"005930": [("2027-01-08", "4분기 잠정실적 (추정일)")]}


# ---------------------------------------------------------------- 데이터 받기

def is_korean(ticker):
    return bool(re.fullmatch(r"\d[0-9A-Z]{5}", ticker))


def drop_unfinished_day(df, korean):
    """장이 아직 안 끝난 오늘 데이터는 하루치가 아니므로 뺀다."""
    now = datetime.now(timezone.utc)
    if korean:
        local, close_hour = now + timedelta(hours=9), 16
    else:
        local, close_hour = now - timedelta(hours=5), 17
    if len(df) and df.index[-1].date() == local.date() and local.hour < close_hour:
        return df.iloc[:-1]
    return df


def fetch_flow_mobile(code, count):
    """외국인·기관 순매매를 받는 예비 경로."""
    import requests
    rows, cursor = [], None
    while len(rows) < count:
        params = {"pageSize": 60}
        if cursor:
            params["bizdate"] = cursor
        r = requests.get(f"https://m.stock.naver.com/api/stock/{code}/trend",
                         params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        r.raise_for_status()
        items = r.json()
        oldest = items[-1]["bizdate"] if items else cursor
        if not items or oldest == cursor:
            break
        rows += items
        cursor = oldest
    if not rows:
        raise ValueError("받은 자료가 없음")

    def num(key):
        return [float(str(x.get(key) or "nan").replace(",", "")) for x in rows]
    df = pd.DataFrame({"foreign": num("foreignerPureBuyQuant"), "inst": num("organPureBuyQuant")},
                      index=pd.to_datetime([x["bizdate"] for x in rows]))
    return df[~df.index.duplicated()].sort_index()


def fetch_flow(code, count):
    try:
        from FinanceDataReader.naver.snap import investors
        d = investors(code, count=count)
        df = pd.DataFrame({"foreign": d["외국인순매매량"].astype(float),
                           "inst": d["기관순매매량"].astype(float)})
        df.index = pd.to_datetime(df.index).normalize()
        return df[~df.index.duplicated()].sort_index()
    except Exception:
        return fetch_flow_mobile(code, count)


def set_timeout(seconds=25):
    """응답 없는 사이트에서 무한정 기다리지 않게 한다."""
    import requests
    original = requests.Session.request

    def request(self, method, url, **kw):
        if kw.get("timeout") is None:
            kw["timeout"] = seconds
        return original(self, method, url, **kw)
    requests.Session.request = request


def load_real(ticker, start, related):
    import FinanceDataReader as fdr
    set_timeout()
    korean, missing = is_korean(ticker), {}
    print("주가 받는 중...")
    price = fdr.DataReader(ticker, start)[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    price = drop_unfinished_day(price.sort_index().dropna(subset=["Close"]), korean)

    # 두 번째 값은 "며칠 전 자료까지만 쓸지"(달력 기준). 한국 장 마감 때는
    # 그날 밤 미국 결과를 알 수 없으므로 하루 늦춰서 쓴다.
    us = 1 if korean else 0
    wanted = [("sp500", ["US500"], us, "S&P500"), ("nasdaq", ["IXIC"], us, "나스닥"),
              ("vix", ["VIX"], us, "VIX"), ("us10y", ["US10YT"], us, "미국 금리"),
              ("usdkrw", ["USD/KRW"], 2, "환율"), ("oil", ["CL=F"], 1, "국제유가"),
              ("copper", ["HG=F"], 1, "구리"), ("gold", ["GC=F"], 1, "금"),
              ("cpi", ["FRED:CPIAUCSL"], 50, "미국 물가")]
    if korean:
        wanted += [("kospi", ["^KS11", "KS11"], 0, "코스피"), ("kosdaq", ["^KQ11", "KQ11"], 0, "코스닥")]
    wanted += [("rel:" + r, [r], us if not is_korean(r) else 0, "관련 기업 " + NAMES.get(r, r))
               for r in related]
    ext = {}
    for key, symbols, lag, label in wanted:
        print(f"{label} 받는 중...")
        for symbol in symbols:
            try:
                begin = "2008-01-01" if key == "cpi" else start
                d = fdr.DataReader(symbol, begin)
                s = (d["Close"] if "Close" in d else d.iloc[:, 0]).astype(float).dropna().sort_index()
                if len(s) < 100:
                    raise ValueError("짧은 자료")
                ext[key] = (s[s > 0], lag)
                break
            except Exception as e:
                reason = type(e).__name__
        else:
            missing[label] = f"받지 못함 ({reason})"
    flow = None
    if korean:
        print("외국인·기관 수급 받는 중...")
        try:
            flow = fetch_flow(ticker, len(price) + 5)
        except Exception as e:
            missing["투자자 수급"] = f"받지 못함 ({type(e).__name__})"
    else:
        missing["투자자 수급"] = "국내 종목에만 있는 자료"
    return price, ext, flow, missing


def krx_list():
    """국내 전체 종목의 [코드, 이름] 목록. 시가총액이 큰 순서이며, 받은 목록은 7일 동안 다시 쓴다."""
    cache = Path(__file__).resolve().parent / "forecast_records" / "krx_list.json"
    saved = []
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if datetime.now().timestamp() - cache.stat().st_mtime < 7 * 86400:
            return saved
    except (OSError, ValueError):
        pass
    print("국내 종목 목록 받는 중...")
    try:
        set_timeout()
        try:
            import FinanceDataReader as fdr
            t = fdr.StockListing("KRX")[["Code", "Name"]]
        except Exception:
            from FinanceDataReader.naver.snap import marcap
            t = marcap(verbose=0)[["종목코드", "종목명"]]
        rows = [[str(c), str(n)] for c, n in t.to_numpy()]
        if len(rows) < 500:
            raise ValueError("목록이 너무 짧음")
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        return rows
    except Exception:
        return saved or [[c, n] for c, n in NAMES.items() if is_korean(c)]


def company_name(ticker):
    if ticker in NAMES or not is_korean(ticker):
        return NAMES.get(ticker, ticker)
    return next((n for c, n in krx_list() if c == ticker), ticker)


def find_ticker(text):
    """코드나 회사 이름을 종목코드로 바꾼다. 비슷한 이름이 여럿이면 고르게 한다."""
    key = re.sub(r"\s+", "", text).upper()
    if is_korean(key) or re.fullmatch(r"[A-Z^][A-Z0-9.\-=]*", key) and key not in {n.upper() for n in NAMES.values()}:
        exact = [] if is_korean(key) else [c for c, n in krx_list() if n.upper().replace(" ", "") == key]
        return exact[0] if exact else key          # NAVER, KT처럼 영문 이름인 국내 회사도 찾는다
    same = [c for c, n in NAMES.items() if n.upper() == key]
    if same:
        return same[0]
    rows = krx_list()
    plain = [(c, n, n.upper().replace(" ", "")) for c, n in rows]
    found = [(c, n) for c, n, p in plain if p == key] or [(c, n) for c, n, p in plain if key in p]
    if not found:
        sys.exit(f"'{text}' 종목을 찾지 못했습니다. 종목코드로 입력해 보세요 (예: 005930, 미국은 AAPL).")
    if len(found) == 1:
        return found[0][0]
    found = found[:15]
    print(f"\n'{text}'이(가) 들어간 종목이 여러 개입니다.")
    for i, (c, n) in enumerate(found, 1):
        print(f"  {i}. {n} ({c})")
    if not sys.stdin or not sys.stdin.isatty():
        sys.exit("종목코드를 정확히 넣어 다시 실행해 주세요.")
    while True:
        pick = input("번호를 고르세요 (그만두려면 Enter): ").strip()
        if not pick:
            sys.exit()
        if pick.isdigit() and 1 <= int(pick) <= len(found):
            return found[int(pick) - 1][0]


def fetch_news(name, korean):
    import requests
    lang = {"hl": "ko", "gl": "KR", "ceid": "KR:ko"}
    query = f"{name} 주가 when:7d" if korean or name in NAMES.values() else f"{name} stock when:7d"
    r = requests.get("https://news.google.com/rss/search", params={"q": query, **lang},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
    r.raise_for_status()
    out = []
    for item in ET.fromstring(r.content).iter("item"):
        link = item.findtext("link") or ""
        if link.startswith("https://"):
            day = pd.to_datetime(item.findtext("pubDate"), errors="coerce", utc=True)
            out.append({"title": item.findtext("title") or "", "link": link,
                        "date": "" if pd.isna(day) else f"{day.tz_convert('Asia/Seoul'):%m-%d}"})
    return out[:6]


def load_demo(seed):
    """미래 방향은 예측할 수 없고 변동성만 예측할 수 있게 만든 가짜 주가."""
    rng = np.random.default_rng(seed)
    n = 2800
    idx = pd.bdate_range(end="2026-12-24", periods=n)
    s = np.zeros(n)
    for i in range(1, n):
        s[i] = 0.98 * s[i - 1] + rng.normal(0, 0.08)
    vol = 0.016 * np.exp(s)
    close = 60000 * np.exp(np.cumsum(rng.standard_t(6, n) / 1.22 * vol))
    opening = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.2, n) * vol)
    spread = np.abs(rng.normal(0, 0.5, (2, n))) * vol
    volume = np.exp(16 + 0.5 * s + rng.normal(0, 0.25, n))
    price = pd.DataFrame({"Open": opening, "High": np.maximum(opening, close) * np.exp(spread[0]),
                          "Low": np.minimum(opening, close) * np.exp(-spread[1]),
                          "Close": close, "Volume": volume}, index=idx)

    def walk(base, sd):
        return pd.Series(base * np.exp(np.cumsum(rng.normal(0, sd, n))), index=idx)
    ext = {k: (walk(b, sd), 1) for k, b, sd in [
        ("sp500", 4000, .01), ("nasdaq", 12000, .013), ("kospi", 2500, .01), ("kosdaq", 800, .013), ("us10y", 3, .01),
        ("usdkrw", 1200, .004), ("oil", 70, .02), ("copper", 4, .012), ("gold", 1900, .009),
        ("cpi", 300, .0005), ("rel:가짜 관련기업", 100, .02)]}
    ext["vix"] = (pd.Series(18 * np.exp(0.7 * s + rng.normal(0, 0.1, n)), index=idx), 1)
    flow = pd.DataFrame({"foreign": rng.normal(0, .08, n) * volume,
                         "inst": rng.normal(0, .08, n) * volume}, index=idx)
    return price, ext, flow, {}


# ---------------------------------------------------------------- 지표 만들기

def annual_vol(ret, days):
    return np.log(np.sqrt((ret ** 2).rolling(days).mean() * YEAR).clip(lower=0.02))


def align(series, index, lag, limit=12):
    """index의 각 날짜에 이미 알려져 있던 가장 최근 값."""
    s = series.copy()
    s.index = pd.DatetimeIndex(s.index).normalize() + pd.Timedelta(days=lag)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.reindex(index, method="ffill", tolerance=pd.Timedelta(days=limit))


def garch_forecast(ret, h, refit=250):
    """GARCH(1,1)로 앞으로 h일의 변동성(연 환산, 로그)을 예측. 매번 과거 자료만으로 맞춘다."""
    r = ret.fillna(0).to_numpy()
    r = np.clip(r, -0.35, 0.35)
    out = np.full(len(r), np.nan)

    def variance(a, b, x, base):          # 각 날짜 다음 날의 분산
        return lfilter([1], [1, -b], base * (1 - a - b) + a * x ** 2, zi=[b * base])[0]
    for s in range(500, len(r), refit):
        past = r[:s]
        base = past.var()

        def loss(p):
            a, b = p
            if a <= 0 or b <= 0 or a + b >= 0.999:
                return 1e9
            v = variance(a, b, past, base)[:-1]
            return np.mean(np.log(v) + past[1:] ** 2 / v)
        a, b = minimize(loss, [0.08, 0.88], method="Nelder-Mead", options={"maxiter": 200}).x
        v = variance(a, b, r[:s + refit], base)[s:]
        k = a + b
        out[s:s + refit] = base + (v - base) * (1 - k ** h) / (h * (1 - k))
    return pd.Series(np.log(np.sqrt(np.maximum(out, 1e-6) * YEAR)), index=ret.index)


def expiry_day(year, month, korean):
    """옵션 만기일: 한국은 둘째 목요일, 미국은 셋째 금요일."""
    nth, weekday = (2, 3) if korean else (3, 4)
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (nth - 1))


def event_features(idx, korean):
    """달력만으로 미리 알 수 있는 일정이 얼마나 가까운지 (예측 기간보다 멀면 0, 임박하면 1)."""
    years = range(idx[0].year, idx[-1].year + 2)
    months = [(y, m) for y in years for m in range(1, 13)]
    season = 7 if korean else 25           # 실적 발표가 몰리기 시작하는 대략의 날짜
    plan = {"옵션 만기": [expiry_day(y, m, korean) for y, m in months],
            "실적 시즌": [date(y, m, season) for y, m in months if m in (1, 4, 7, 10)],
            "연말 배당락": [date(y, 12, 28) for y in years]}
    out = {}
    for name, days in plan.items():
        d = pd.DatetimeIndex(days).to_numpy().astype("datetime64[D]")
        today = idx.to_numpy().astype("datetime64[D]")
        left = (d[np.searchsorted(d, today, side="right")] - today).astype(int)
        out[name] = np.clip(1 - left / (1.5 * H), 0, 1)
    return pd.DataFrame(out, index=idx)


def build_features(price, ext, flow, korean):
    p = price.copy()
    for col in ("Open", "High", "Low"):       # 거래정지일은 0으로 들어온다
        p[col] = p[col].where(p[col] > 0, p["Close"])
    c, idx = p["Close"], p.index
    ret, lc = np.log(c).diff(), np.log(c)
    v = p["Volume"].replace(0, np.nan).ffill()
    chg = lambda key, d: align(np.log(ext[key][0]).diff(d), idx, ext[key][1])
    g = {}

    t = {f"수익률 {d}일": lc.diff(d) for d in (1, 5, 10, 20, 60)}
    t.update({f"이동평균 {d}일": c / c.rolling(d).mean() - 1 for d in (5, 10, 20, 60, 120)})
    up, down = ret.clip(lower=0).rolling(14).mean(), (-ret.clip(upper=0)).rolling(14).mean()
    t["RSI"] = 100 * up / (up + down)
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    t["MACD"] = (macd - macd.ewm(span=9).mean()) / c
    t["볼린저 밴드"] = (c - c.rolling(20).mean()) / (2 * c.rolling(20).std())
    tr = pd.concat([p["High"] - p["Low"], (p["High"] - c.shift()).abs(), (p["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    t["ATR"] = tr.rolling(14).mean() / c
    t["52주 고점"] = lc - np.log(c.rolling(250).max())
    hi, lo = p["High"].rolling(20).max(), p["Low"].rolling(20).min()
    t["20일 고저 위치"] = (c - lo) / (hi - lo)
    gap = np.log(p["Open"] / c.shift())
    t["갭"], t["갭 5일"] = gap, gap.rolling(5).sum()
    g["주가·기술적 지표"] = pd.DataFrame(t)

    typical = (p["High"] + p["Low"] + c) / 3
    obv = (np.sign(ret) * v).fillna(0)
    g["거래량"] = pd.DataFrame({
        "거래량 변화": np.log(v.rolling(5).mean() / v.rolling(60).mean()),
        "거래대금 비율": np.log((v * c) / (v * c).rolling(20).mean()),
        "OBV": obv.rolling(20).sum() / v.rolling(20).sum(),
        "VWAP": c / ((typical * v).rolling(20).sum() / v.rolling(20).sum()) - 1})
    if flow is not None:
        f = flow.reindex(idx).ffill(limit=2)
        g["투자자 수급"] = pd.DataFrame({f"{n} {d}일": f[k].rolling(d).sum() / v.rolling(d).sum()
                                    for k, n in (("foreign", "외국인"), ("inst", "기관")) for d in (5, 20)})

    def block(name, keys, days):
        have = [k for k in keys if k in ext]
        if have:
            g[name] = pd.DataFrame({f"{k} {d}": chg(k, d) for k in have for d in days})
    block("시장 상황", ["kospi", "kosdaq", "sp500", "nasdaq"], (1, 5, 20))
    block("경제 지표", ["usdkrw", "us10y"], (5, 20))
    if "cpi" in ext:
        cpi = align(ext["cpi"][0].pct_change(12 if len(ext["cpi"][0]) < 1000 else 250), idx, ext["cpi"][1], 90)
        g["경제 지표"] = pd.concat([g.get("경제 지표", pd.DataFrame(index=idx)), cpi.rename("물가상승률")], axis=1)
    block("원자재", ["oil", "copper", "gold"], (5, 20))
    rel = [k for k in ext if k.startswith("rel:")]
    if rel:
        r5, r20 = (pd.concat([chg(k, d) for k in rel], axis=1).mean(axis=1) for d in (5, 20))
        g["관련 기업"] = pd.DataFrame({"5일": r5, "20일": r20, "상대강도": lc.diff(20) - r20})
    if "vix" in ext:
        g["변동성(VIX)"] = pd.DataFrame({"VIX": align(np.log(ext["vix"][0]), idx, ext["vix"][1]), "5일 변화": chg("vix", 5)})
    trend = lc - np.log(c.rolling(120).mean())
    g["이벤트 일정"] = event_features(idx, korean)
    g["장세·계절성"] = pd.DataFrame({
        "장기 추세": trend, "요일": idx.dayofweek, "월 sin": np.sin(2 * np.pi * idx.month / 12),
        "월 cos": np.cos(2 * np.pi * idx.month / 12)}, index=idx)

    # 변동성 모델용 지표
    day_range = np.log(p["High"] / p["Low"]) / 1.665 * np.sqrt(YEAR)
    vol = {"GARCH": garch_forecast(ret, H), "5일": annual_vol(ret, 5), "10일": annual_vol(ret, 10), "20일": annual_vol(ret, 20),
           "60일": annual_vol(ret, 60), "고저폭": np.log(day_range.rolling(5).mean().clip(lower=0.02))}
    if "vix" in ext:
        vol["VIX"] = g["변동성(VIX)"]["VIX"]
    vol["ATR"] = np.log((tr.rolling(14).mean() / c).clip(lower=0.002))
    vol["갭 크기"] = np.log(gap.abs().rolling(10).mean() + 0.001)
    clean = lambda d: d.replace([np.inf, -np.inf], np.nan).astype(float)
    return {k: clean(x) for k, x in g.items()}, clean(pd.DataFrame(vol)), ret, trend


# ---------------------------------------------------------------- 모델과 검증

class Linear:
    def __init__(self, alpha):
        self.alpha = alpha

    def z(self, X):
        return np.clip((X - self.mu) / self.sd, -4, 4)

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.reg = Ridge(alpha=self.alpha).fit(self.z(X), y)
        return self

    def predict(self, X):
        return self.reg.predict(self.z(X))


MODELS = {
    "선형 모델": lambda: Linear(1000),
    "LightGBM": lambda: LGBMRegressor(n_estimators=80, learning_rate=0.03, num_leaves=8, min_child_samples=80,
                                      subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
                                      random_state=0, verbose=-1),
    "랜덤 트리": lambda: ExtraTreesRegressor(n_estimators=150, min_samples_leaf=40, max_features=0.4,
                                          random_state=0, n_jobs=-1)}


def walk_forward(make, X, y, step):
    """과거로 학습하고 그 뒤를 예측하기를 반복. 정답이 겹치는 H일은 학습에서 뺀다."""
    out = np.full(len(X), np.nan)
    for s in range(FIRST, len(X), step):
        out[s:s + step] = make().fit(X[:s - H], y[:s - H]).predict(X[s:s + step])
    return out


def mean_margin(d):
    """겹치는 기간을 묶어 계산한 평균과 95% 오차범위."""
    size = 2 * H
    b = np.array([d[i:i + size].mean() for i in range(0, len(d) - size + 1, size)])
    return float(d.mean()), float(1.96 * b.std(ddof=1) / np.sqrt(len(b)))


BASELINE = ["주가·기술적 지표", "거래량", "투자자 수급", "시장 상황", "변동성(VIX)"]


def step_test(X, cols, base, extra, make, y, step):
    """기준선에 요인을 하나씩 더해 보고, 오차가 확실히 줄어든 것만 채택한다."""
    truth = y[FIRST:]

    def error(use):
        M = X[:, np.isin(cols, use)]
        p = np.mean([walk_forward(m, M, y, step) for m in make], axis=0)[FIRST:]
        return (p - truth) ** 2
    e0, rows, keep = error(base), [], list(base)
    for name in extra:
        g, m = mean_margin(e0 - error(base + [name]))
        ok = bool(g > m)
        rows.append({"name": name, "gain": round(100 * g / e0.mean(), 1), "margin": round(100 * m / e0.mean(), 1), "ok": ok})
        if ok:
            keep.append(name)
    return keep, rows


def trade_test(signal, actual, cost):
    """H거래일마다 한 번 판단해 사거나 쉬는 모의 매매. 시작일 H가지의 평균 연수익률(%)."""
    out = []
    for s in range(H):
        hold = signal[s::H].astype(float)
        trades = np.abs(np.diff(np.r_[0, hold, 0])).sum()      # 사거나 판 횟수
        total = (hold * actual[s::H]).sum() + trades / 2 * np.log(1 - cost)
        out.append(100 * (np.exp(total * YEAR / (H * len(hold))) - 1))
    return round(float(np.mean(out)), 1)


def example_paths(pool, where, drift, sigma, mid, count=8):
    """주어진 선과 같은 곳에서 끝나고 평소만큼 출렁이는 예시 경로를 과거 실제 움직임에서 고른다."""
    k = np.arange(1, H + 1)
    paths = drift * k / H + sigma * pool
    wiggle = np.log(np.diff(np.c_[np.zeros(len(paths)), paths], axis=1).std(axis=1) + 1e-9)
    score = np.abs(paths[:, -1] - mid[-1]) / (sigma * np.sqrt(H)) + np.abs(wiggle - np.median(wiggle))
    score += np.abs(paths - mid).mean(axis=1) / (sigma * np.sqrt(H))      # 그 선 가까이에서 움직이는 것부터
    chosen = []
    for i in np.argsort(score):
        if all(abs(where[i] - where[j]) >= H for j in chosen):      # 서로 다른 시기에서 고른다
            chosen.append(i)
        if len(chosen) == count:
            break
    return [paths[i] + (mid[-1] - paths[i, -1]) * k / H for i in chosen]


def analyze(price, ext, flow, missing, korean, cost):
    groups, vol_x, ret, trend = build_features(price, ext, flow, korean)
    for name in list(groups):
        good = groups[name].dropna()
        if len(good) < 1500 or good.index[-1] != price.index[-1]:
            missing[name] = "자료가 짧거나 최신 값이 없어 제외"
            del groups[name]
    if BASELINE[0] not in groups:
        sys.exit("주가 데이터가 부족합니다. 상장한 지 오래된 종목으로 시도해 주세요.")
    X_all = pd.concat(groups, axis=1).dropna()
    if "VIX" in vol_x and "변동성(VIX)" not in groups:
        vol_x = vol_x.drop(columns="VIX")
    V_all = pd.concat({"기준선": vol_x, "이벤트 일정": groups["이벤트 일정"]}, axis=1).dropna()
    idx = X_all.index.intersection(V_all.index)
    cols, vcols = (np.array(d.columns.get_level_values(0)) for d in (X_all, V_all))
    X_all, V_all = X_all.loc[idx].to_numpy(), V_all.loc[idx].to_numpy()

    lc = np.log(price["Close"])
    path = np.column_stack([(lc.shift(-k) - lc).reindex(idx) for k in range(1, H + 1)])
    future_vol = np.log(np.sqrt((ret ** 2).rolling(H).mean().shift(-H) * YEAR).clip(lower=0.02)).reindex(idx).to_numpy()
    n = int((~np.isnan(path[:, -1])).sum())       # 결과가 이미 나온 날 수
    if n < FIRST + 500 or len(idx) != n + H:
        sys.exit(f"데이터가 부족하거나 최신 자료가 빠졌습니다 (사용 가능한 날 {n}일).")
    path = path[:n]
    y, yv = path[:, -1], future_vol[:n]
    T = slice(FIRST, n)

    # 1) 최소 세트(기준선)에 요인을 하나씩 더해 보고, 도움이 확인된 것만 남긴다
    print("요인을 하나씩 더해 보는 중... (1~2분)")
    base_set = [g for g in BASELINE if g in groups]
    use, steps = step_test(X_all[:n], cols, base_set, [g for g in groups if g not in base_set],
                           [MODELS["선형 모델"], MODELS["LightGBM"]], y, 60)
    vuse, vsteps = step_test(V_all[:n], vcols, ["기준선"], ["이벤트 일정"], [lambda: Linear(50)], yv, 20)
    X_all, V_all = X_all[:, np.isin(cols, use)], V_all[:, np.isin(vcols, vuse)]
    X, V = X_all[:n], V_all[:n]

    # 2) 방향: 세 모델을 최근 성적에 따라 섞는다 (그 시점에 알 수 있던 성적만 사용)
    print("방향 모델 시험 중...")
    P = pd.DataFrame({k: walk_forward(m, X, y, 60) for k, m in MODELS.items()})[T]
    err = P.sub(y[T], axis=0) ** 2
    recent = err.rolling(250, min_periods=60).mean()

    def to_weight(e):
        w = np.exp(-20 * e.div(e.min(axis=1), axis=0))
        return w.div(w.sum(axis=1), axis=0)
    w = to_weight(recent.shift(H)).fillna(1 / len(MODELS))
    mix = (P * w).sum(axis=1).to_numpy()
    actual = y[T]
    base = float((actual ** 2).mean())            # "지금 가격 그대로"라고 할 때의 오차
    gain, margin = mean_margin(actual ** 2 - (mix - actual) ** 2)
    use_drift = bool(gain > margin)
    past_up = pd.Series((y > 0).astype(float)).shift(H).expanding().mean().to_numpy()[T]
    hit = float(((mix > 0) == (actual > 0)).mean())
    hit_base = float(((past_up > 0.5) == (actual > 0)).mean())

    # 3) 변동성: GARCH와 최근 변동성을 섞어 앞으로 얼마나 흔들릴지 예측
    print("변동성 모델과 시뮬레이션 계산 중...")
    sigma = np.exp(walk_forward(lambda: Linear(50), V, yv, 20)[T]) / np.sqrt(YEAR)
    now_sigma = float(np.exp(Linear(50).fit(V, yv).predict(V_all[-1:])[0]) / np.sqrt(YEAR))
    drift = mix if use_drift else np.zeros(len(mix))
    now_drift = 0.0
    if use_drift:
        last = np.array([m().fit(X, y).predict(X_all[-1:])[0] for m in MODELS.values()])
        now_drift = float(last @ to_weight(recent.tail(1)).to_numpy()[0])

    # 4) 장세 분리: 예상 변동성이 그때까지의 중간값보다 높으면 "출렁이는 장"
    middle = pd.Series(sigma).expanding(60).median()
    stormy = (sigma > middle.to_numpy())
    now_stormy = bool(now_sigma > middle.iloc[-1])

    # 5) 시뮬레이션: 같은 장세의 실제 H일 움직임을 지금 변동성에 맞춰 다시 뽑는다
    k = np.arange(1, H + 1)
    z = (path[T] - drift[:, None] * k / H) / sigma[:, None]
    pool, where = z[stormy == now_stormy], np.flatnonzero(stormy == now_stormy)
    rng = np.random.default_rng(0)
    sims = now_drift * k / H + now_sigma * pool[rng.integers(0, len(pool), 5000)]
    q = np.quantile(sims, [0.1, 0.5, 0.9], axis=0)
    shape = np.column_stack([np.sqrt(k), k])       # 날짜별 들쭉날쭉함 제거
    q = np.array([shape @ np.linalg.lstsq(shape, row, rcond=None)[0] for row in q])
    close = float(price["Close"].iloc[-1])
    lines = close * np.exp(q)
    examples = [example_paths(pool, where, now_drift, now_sigma, row) for row in q]

    # 6) 같은 방식으로 과거에 그렸다면: 각 날짜에 알 수 있던 값만 사용
    zs = pd.Series(z[:, -1])
    lo, md, hi = (np.full(len(zs), np.nan) for _ in range(3))
    for side in (False, True):
        same = zs.where(stormy == side)
        lo, md, hi = (np.where(stormy == side, same.expanding(100).quantile(a).ffill().shift(H), old)
                      for a, old in ((0.1, lo), (0.5, md), (0.9, hi)))
    start = np.exp(lc.reindex(idx).to_numpy()[:n][T])
    center, low, high = (start * np.exp(drift + b * sigma) for b in (md, lo, hi))
    result = start * np.exp(actual)
    ok = ~np.isnan(md)
    target_dates = idx[H:][:n][T]
    keep = np.flatnonzero(ok)[-250:]
    miss = result / center - 1             # 중립선에서 벗어난 정도
    size = np.abs(miss[ok])
    worst = int(np.argmax(np.where(ok, np.abs(miss), 0)))

    pct = lambda a: round(100 * float(a))
    tr = float(trend.iloc[-1])
    r60 = float(lc.iloc[-1] - lc.iloc[-61])
    state = "상승장" if tr > 0.03 and r60 > 0 else "하락장" if tr < -0.03 and r60 < 0 else "횡보장"
    hist = price["Close"].tail(251)
    return {
        "date": f"{price.index[-1]:%Y-%m-%d}", "close": close, "state": state, "stormy": now_stormy,
        "histDates": [f"{d:%Y-%m-%d}" for d in hist.index], "hist": [float(v) for v in hist],
        "low": [float(v) for v in lines[0]], "mid": [float(v) for v in lines[1]], "high": [float(v) for v in lines[2]],
        "paths": [[[float(v) for v in close * np.exp(p)] for p in line] for line in examples],
        "inside": pct(((result >= low) & (result <= high))[ok].mean()),
        "daily": round(100 * now_sigma, 1), "useDrift": use_drift, "drift": round(100 * (np.exp(now_drift) - 1), 1),
        "gain": round(100 * gain / base, 1), "margin": round(100 * margin / base, 1),
        "hit": round(100 * hit, 1), "hitBase": round(100 * hit_base, 1),
        "models": [{"name": m, "gain": round(100 * (1 - float(err[m].mean()) / base), 1)} for m in MODELS],
        "baseSet": base_set, "steps": steps, "vstep": vsteps[0], "cost": round(100 * cost, 2),
        "trade": trade_test(mix > 0, actual, cost), "tradeHold": trade_test(np.ones(len(mix), bool), actual, cost),
        "typical": round(100 * float(np.median(size)), 1), "wide": round(100 * float(np.quantile(size, 0.9)), 1),
        "nTest": len(actual), "nBand": int(ok.sum()),
        "worst": round(100 * float(miss[worst]), 1), "worstDate": f"{target_dates[worst]:%Y-%m-%d}",
        "btDates": [f"{d:%Y-%m-%d}" for d in target_dates[keep]],
        "btMid": [float(v) for v in center[keep]], "btLow": [float(v) for v in low[keep]], "btHigh": [float(v) for v in high[keep]],
        "btReal": [float(v) for v in result[keep]],
        "missing": [f"{a}: {b}" for a, b in missing.items()]}


# ---------------------------------------------------------------- 날짜와 일정

def trading_days(last, count, korean):
    try:
        import holidays
        years = [last.year, last.year + 1]
        closed = set(holidays.KR(years=years) if korean else holidays.NYSE(years=years))
    except Exception:
        closed = set()
    out, d = [], last
    while len(out) < count:
        d += timedelta(days=1)
        year_end = korean and (d.month, d.day) == (12, 31)
        if d.weekday() < 5 and d not in closed and not year_end and (d.month, d.day) not in ((1, 1), (12, 25)):
            out.append(d)
    return out


def find_events(ticker, korean, days, custom):
    shift = 1 if korean else 0
    ev = [(date.fromisoformat(d) + timedelta(days=shift), "미국 금리 결정(FOMC)") for d in FOMC]
    if korean:
        ev += [(date.fromisoformat(d), "한국은행 금리 결정") for d in BOK]
    for i in range(3):
        m = pd.Timestamp(days[0]).replace(day=1) + pd.DateOffset(months=i)
        ev.append((expiry_day(m.year, m.month, korean), "옵션 만기일"))
    ev += [(date.fromisoformat(d), t) for d, t in COMPANY_EVENTS.get(ticker, [])]
    ev += custom
    ev = sorted({e for e in ev if days[0] <= e[0] <= days[-1] + timedelta(days=21)})
    return [{"date": d.isoformat(), "name": t, "inside": d <= days[-1]} for d, t in ev]


# ---------------------------------------------------------------- 예측 기록과 실제 비교

def load_records(path):
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        backup = path.with_suffix(".broken.json")
        os.replace(path, backup)
        print(f"기록 파일이 깨져 있어 {backup.name}(으)로 옮기고 새로 시작합니다.")
        return []


def add_record(records, r, days):
    """같은 기준일과 기간의 예측은 처음 것만 남긴다. 결과를 본 뒤 고쳐지는 일을 막기 위해서다."""
    if any(x["date"] == r["date"] and x["h"] == r["h"] for x in records):
        return False
    records.append({"date": r["date"], "h": r["h"], "close": r["close"], "low": r["low"], "mid": r["mid"],
                    "high": r["high"], "days": [d.isoformat() for d in days],
                    "paths": [[[round(v, 2) for v in p] for p in line[:3]] for line in r["paths"]],
                    "savedAt": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    records.sort(key=lambda x: (x["date"], x["h"]))
    return True


def save_records(path, records):
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def compare(records, close):
    """저장해 둔 예측마다 그 뒤 실제 종가를 붙인다."""
    out = []
    for x in records:
        base = pd.Timestamp(x["date"])
        if base not in close.index:
            continue
        # 액면분할이 있으면 과거 주가가 통째로 바뀌므로 예측도 같은 비율로 맞춘다
        ratio = float(close.loc[base]) / x["close"]
        after = close[close.index > base].head(x["h"])
        n = len(after)
        real = [float(v) for v in after]
        item = {"date": x["date"], "h": x["h"], "n": n, "close": x["close"] * ratio, "real": real,
                "days": [f"{d:%Y-%m-%d}" for d in after.index] + x["days"][n:]}
        for key in ("low", "mid", "high"):
            item[key] = [v * ratio for v in x[key]]
        if x.get("paths"):        # 비관, 중립, 낙관 순서의 예시 경로
            item["paths"] = [[[v * ratio for v in p] for p in line] for line in x["paths"]]
        if n:
            item["err"] = 100 * (real[-1] / item["mid"][n - 1] - 1)
            item["flat"] = 100 * (real[-1] / item["close"] - 1)
            item["inside"] = item["low"][n - 1] <= real[-1] <= item["high"][n - 1]
        out.append(item)
    return out


# ---------------------------------------------------------------- 화면 만들기

PAGE = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>주가 시나리오</title><style>
:root{color-scheme:light;--page:#f9f9f9;--card:#fff;--ink:#191919;--sub:#666;--grid:#e7e7e7;--axis:#c2c2c2;--up:#dc3c3d;--down:#257de0;--mid:#00a07f;--band:#8080801c;--warn:#f47230}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--card:#191919;--ink:#efefef;--sub:#9c9c9c;--grid:#303030;--axis:#474747;--up:#eb6263;--down:#338ced;--mid:#00a888;--band:#a0a0a022;--warn:#e76624}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.6 "Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",sans-serif;word-break:keep-all}
main{max-width:980px;margin:auto;padding:32px 20px 56px}h1{font-size:24px;margin:0}h2{font-size:18px;margin:0 0 4px}p{margin:0}a{color:inherit}
.sub{color:var(--sub);font-size:14px}.card{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:22px;margin-top:18px}
.warn{border:2px solid var(--warn)}.two{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-bottom:14px}.big{font-size:34px;font-weight:700;line-height:1.25}
.key{display:inline-block;width:18px;height:4px;border-radius:2px;vertical-align:middle;margin-right:7px}
.chart{position:relative}svg{display:block;width:100%;height:auto}svg text{fill:var(--sub);font-size:13px;font-family:inherit}svg .v{fill:var(--ink);font-weight:600}
.tip{position:absolute;top:0;pointer-events:none;background:var(--card);border:1px solid var(--axis);border-radius:6px;padding:6px 10px;font-size:13px;white-space:nowrap;display:none}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:14px;color:var(--sub);margin:8px 0}
table{border-collapse:collapse;width:100%;font-size:14px;margin-top:10px}th{color:var(--sub);font-weight:400;text-align:right}th,td{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:right;font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}ul{margin:8px 0 0;padding-left:20px}li{margin:4px 0}details{margin-top:14px}.three{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:14px}.pick{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:16px}.spans{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px}.spans button[aria-pressed=true],.pick button[aria-pressed=true]{background:var(--ink);color:var(--card);border-color:var(--ink)}.scroll{overflow-x:auto}.scroll td,.scroll th{white-space:nowrap}select,button{font:inherit;font-size:14px;color:var(--ink);background:none;border:1px solid var(--axis);border-radius:6px;padding:5px 12px;cursor:pointer}.more>summary{padding:6px 2px;font-size:15px}summary{cursor:pointer;color:var(--sub);font-size:14px}
@media(max-width:640px){.big{font-size:18px}.three{gap:8px}.two{gap:12px}.card{padding:16px}svg text{font-size:19px}}
</style></head><body><main id="app"></main><script src="forecast_list.js" charset="utf-8"></script><script>
const SPANS={"1달":21,"3달":63,"6달":126,"1년":250};
const D=__DATA__,small=innerWidth<=640,n0=v=>D.korean?Math.round(v).toLocaleString("ko-KR"):v.toFixed(2),P=v=>D.korean?n0(v)+"원":"$"+n0(v);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const ch=v=>{const r=(v/D.close-1)*100;return (r>0?"+":"")+r.toFixed(1)+"%"},sg=v=>(v>0?"+":"")+v.toFixed(1)+"%",md=d=>+d.slice(5,7)+"/"+ +d.slice(8);
const E=D.mid.length-1,ins=D.events.filter(e=>e.inside),later=D.events.filter(e=>!e.inside);
setTimeout(()=>{const b=document.getElementById("stock");if(b)b.onchange=()=>{location.href=encodeURIComponent(b.value)}});
document.title=D.name+" "+D.term+" 주가 시나리오";
const menu=D.demo?[]:(window.STOCKS||[]),here=decodeURIComponent(location.pathname.split("/").pop());
app.innerHTML=`${menu.length>1?`<p style="margin-bottom:14px"><label>종목 <select id="stock">${menu.map(z=>`<option value="${esc(z.file)}"${z.file===here?" selected":""}>${esc(z.name)} (${md(z.date)} 기준)</option>`).join("")}</select></label></p>`:""}<h1>${esc(D.name)} ${D.term} 주가 시나리오</h1><p class="sub">${D.date} 종가 ${P(D.close)} 기준, ${md(D.days[0])}부터 ${md(D.days[E])}까지 ${D.h}거래일. 최근 추세: ${D.state}, ${D.stormy?"출렁이는 장":"평온한 장"}</p>
${D.demo?'<div class="card warn"><b>가짜 데이터로 만든 예시 화면입니다.</b> 실제 종목의 결과가 아닙니다.</div>':""}
<div class="card"><div class="pick" role="group" aria-label="볼 시나리오 고르기">${["전체","낙관","중립","비관"].map(n=>`<button type="button" data-n="${n}">${n}</button>`).join("")}</div>
<div class="three">${[["낙관","up",D.high],["중립","mid",D.mid],["비관","down",D.low]].map(([n,c,v])=>`<div data-s="${n}"><p class="sub"><i class="key" style="background:var(--${c})"></i>${n} (${md(D.days[E])})</p><p class="big">${P(v[E])}</p><p>${ch(v[E])}</p></div>`).join("")}</div>
<div class="spans" role="group" aria-label="지난 주가 기간">${Object.keys(SPANS).map(n=>`<button type="button" data-p="${n}">${n}</button>`).join("")}</div>
<div class="chart" id="c1"></div>
<div class="legend"><span>굵은 선: 시나리오별 예시 경로</span><span id="area">회색 영역: 비관선과 낙관선 사이</span></div>
<p style="margin-top:6px"><button id="next" type="button">다른 예시 경로 보기</button> <span class="sub" id="which"></span></p>
<p style="margin-top:10px"><b>날짜별 오르내림은 예측이 아니라 예시입니다.</b> 비슷한 장세에서 실제로 나온 움직임을 지금 변동성에 맞추고, 끝을 각 시나리오 가격에 맞췄습니다. 어느 날 오르고 내릴지는 알 수 없습니다.</p>
<p style="margin-top:10px">과거에 같은 방식으로 그렸을 때 ${D.h}거래일 뒤 실제 주가의 <b>${D.inside}%</b>가 비관과 낙관 사이에서 끝났습니다 (목표 80%). 중립선에서는 보통 ${D.typical}% 벗어났습니다.</p>
<details><summary>날짜별 가격 보기</summary><table><thead><tr><th>날짜</th><th>비관</th><th>중립</th><th>낙관</th></tr></thead><tbody>${D.days.map((d,i)=>`<tr><td>${md(d)}</td><td>${P(D.low[i])}</td><td>${P(D.mid[i])}</td><td>${P(D.high[i])}</td></tr>`).join("")}</tbody></table></details></div>
<div class="card"><h2>내 예측과 실제 주가 비교</h2><div id="rec"></div></div>
<details class="more"><summary>검증 자료, 일정, 뉴스 보기</summary>
<div class="card"><h2>오를지 내릴지도 예측했나?</h2><p>${D.useDrift?`모델이 과거 시험에서 "지금 가격 그대로"보다 나아서, ${D.h}거래일 ${sg(D.drift)}의 방향을 중립선에 반영했습니다.`:'<b>방향은 반영하지 않았습니다.</b> 모든 자료를 넣어도 "지금 가격 그대로"보다 낫다는 증거가 없어서, 중립선은 과거 ${D.h}일 움직임의 중간값만 따릅니다. 그래서 거의 평평하게 보입니다.'}</p>
<table><thead><tr><th>모델</th><th>"지금 가격 그대로"와 비교한 오차</th></tr></thead><tbody>${D.models.map(m=>`<tr><td>${m.name}</td><td>${sg(-m.gain)}</td></tr>`).join("")}<tr><td><b>세 모델을 섞은 결과</b></td><td><b>${sg(-D.gain)}</b> (오차범위 ±${D.margin.toFixed(1)})</td></tr></tbody></table>
<p class="sub" style="margin-top:8px">마이너스면 오차가 줄어 더 정확했다는 뜻입니다. 방향 적중률은 ${D.hit}%, 과거에 더 흔했던 방향만 찍은 경우는 ${D.hitBase}%였습니다 (${D.nTest.toLocaleString()}일 시험).</p>
<p style="margin-top:12px">이 신호대로 사고팔았다면 비용을 빼고 <b>연 ${sg(D.trade)}</b>, 그냥 계속 들고 있었다면 <b>연 ${sg(D.tradeHold)}</b>였습니다.</p><p class="sub">${D.h}거래일마다 판단, 왕복 비용 ${D.cost}% 가정. 과거 결과이며 앞으로의 수익이 아닙니다.${D.useDrift?"":" 방향 예측이 검증을 통과하지 못했으므로, 수익이 좋게 나왔더라도 우연일 가능성이 큽니다."}</p></div>
<div class="card"><h2>어떤 요인이 정말 도움이 됐나?</h2><p class="sub">기준선(${D.baseSet.map(esc).join(", ")})에 하나씩 더해 보고, 오차가 확실히 줄어든 것만 예측에 넣었습니다.</p>
<table><thead><tr><th>더한 요인</th><th>오차 변화</th><th>결과</th></tr></thead><tbody>${D.steps.map(t=>`<tr><td>${esc(t.name)}</td><td>${sg(-t.gain)} (±${t.margin.toFixed(1)})</td><td><b>${t.ok?"채택":"제외"}</b></td></tr>`).join("")}<tr><td>${esc(D.vstep.name)} (변동성 예측용)</td><td>${sg(-D.vstep.gain)} (±${D.vstep.margin.toFixed(1)})</td><td><b>${D.vstep.ok?"채택":"제외"}</b></td></tr></tbody></table>
${D.missing.length?`<p style="margin-top:8px">빠진 자료: ${D.missing.map(esc).join(", ")}</p>`:""}</div>
<div class="card"><h2>과거에도 이렇게 그렸다면 맞았을까?</h2><p>가장 크게 벗어난 때는 ${D.worstDate}로, 실제 주가가 중립선보다 <b>${sg(D.worst)}</b> 차이 났습니다.</p>
<div class="legend"><span><i class="key" style="background:var(--ink)"></i>실제 주가</span><span><i class="key" style="background:var(--mid)"></i>${D.h}거래일 전에 그린 중립</span><span><i class="key" style="background:var(--up)"></i>낙관</span><span><i class="key" style="background:var(--down)"></i>비관</span></div><div class="chart" id="c2"></div>
<p class="sub" style="margin-top:8px">그래프는 최근 ${D.btDates.length}일, 오차는 ${D.nBand.toLocaleString()}일 전체 기준</p></div>
<div class="card"><h2>예정된 일정</h2>${ins.length?`<ul>${ins.map(e=>`<li><b>${md(e.date)}</b> ${esc(e.name)}</li>`).join("")}</ul>`:'<p>이 기간에 등록된 일정이 없습니다.</p>'}
${later.length?`<p class="sub" style="margin-top:8px">그 뒤: ${later.map(e=>md(e.date)+" "+esc(e.name)).join(", ")}</p>`:""}
<p class="sub" style="margin-top:8px">개별 발표 내용은 중립선에 반영되지 않습니다. 실적 발표 같은 큰 일정이 있으면 실제로는 더 크게 벗어날 수 있습니다.</p></div>
<div class="card"><h2>최근 뉴스</h2>${D.news.length?`<ul>${D.news.map(a=>`<li><a href="${esc(a.link)}" target="_blank" rel="noopener noreferrer">${esc(a.title)}</a> <span class="sub">${esc(a.date)}</span></li>`).join("")}</ul>`:'<p>뉴스를 받지 못했습니다.</p>'}
<p class="sub" style="margin-top:8px">참고용입니다. 과거 뉴스 자료가 없어 효과를 검증할 수 없으므로 예측에는 넣지 않았습니다.</p></div>
<p class="sub" style="margin-top:18px">프로그램 매매, 대차잔고, 공매도, VKOSPI, 재무제표, 커뮤니티 반응은 들어 있지 않습니다. 학습용 도구이며 투자 권유가 아닙니다.</p></details>`;
const W=small?520:900;
function draw(box,o){const F=small?19:13,H=small?480:o.h,L=small?102:74,R=o.right,T=o.top,B=small?40:32,n=o.dates.length,all=[...o.series.flatMap(s=>s.v.filter(v=>v!=null)),...(o.more||[])];
let a=Math.min(...all),b=Math.max(...all);const raw=(b-a)/(small?4:5),m=10**Math.floor(Math.log10(raw)),st=[1,2,2.5,5,10].map(x=>x*m).find(x=>x>=raw);a=Math.floor((a-raw*.2)/st)*st;b=Math.ceil((b+raw*.2)/st)*st;
const x=i=>L+i*(W-L-R)/(n-1),y=v=>H-B-(v-a)*(H-T-B)/(b-a);let s="";
for(let v=a;v<=b+st/9;v+=st)s+=`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${L-8}" y="${y(v)+F/3}" text-anchor="end">${n0(v)}</text>`;
const every=Math.ceil(n/(small?4:7));for(let i=o.tick%every;i<n;i+=every)s+=`<text x="${x(i)}" y="${H-8}" text-anchor="middle">${o.year?o.dates[i].slice(2,7).replace("-","."):md(o.dates[i])}</text>`;
s+=o.extra?o.extra(x,y,H-B,T,F):"";
for(const r of o.series){let d="",pen=0;r.v.forEach((v,i)=>{if(v==null){pen=0;return}d+=(pen?"L":"M")+x(i).toFixed(1)+" "+y(v).toFixed(1);pen=1});s+=`<path d="${d}" fill="none" stroke="var(--${r.c})" stroke-width="${r.w}" ${r.dash?'stroke-dasharray="5 5"':""} stroke-linejoin="round"/>`}
box.innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.label}">${s}<line class="h" y1="${T}" y2="${H-B}" stroke="var(--sub)" visibility="hidden"/></svg><div class="tip"></div>`;
const g=box.firstChild,t=box.lastChild,h=g.querySelector(".h");
g.onpointermove=e=>{const q=g.getBoundingClientRect(),i=Math.max(0,Math.min(n-1,Math.round(((e.clientX-q.left)*W/q.width-L)/(W-L-R)*(n-1))));h.setAttribute("x1",x(i));h.setAttribute("x2",x(i));h.setAttribute("visibility","visible");
const ev=D.events.filter(z=>z.date===o.dates[i]&&o.events);t.style.display="block";t.innerHTML=o.dates[i]+o.series.filter(r=>r.v[i]!=null&&!(r.join&&i===r.join)).map(r=>`<br>${r.n} <b>${P(r.v[i])}</b>`).join("")+ev.map(z=>"<br>"+esc(z.name)).join("");
const p=x(i)*q.width/W;t.style.left=(p>q.width/2?p-t.offsetWidth-10:p+10)+"px"};g.onpointerleave=()=>{t.style.display="none";h.setAttribute("visibility","hidden")}}
let span="3달";try{const v=localStorage.getItem("span");if(SPANS[v])span=v}catch(e){}
let N,pad,dates,past;const cut=()=>{past=D.hist.slice(-SPANS[span]-1);N=past.length;pad=Array(N-1).fill(null);dates=[...D.histDates.slice(-N),...D.days];document.querySelectorAll(".spans button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.p===span))};
let only="전체";try{only=localStorage.getItem("scenario")||only}catch(e){}if(!["전체","낙관","중립","비관"].includes(only))only="전체";
const on=n=>only==="전체"||only===n;let redraw=()=>{};let cur=0;const np=Math.min(...D.paths.map(p=>p.length));const main=()=>{cut();which.textContent=`${cur+1} / ${np}`;draw(c1,{events:1,year:SPANS[span]>100,more:[...D.paths.flat(2),...D.low,...D.high],h:430,right:small?14:112,top:small?96:68,dates,tick:N-1,label:"최근 주가와 앞으로의 중립 시나리오",
series:[["낙관","up",2],["중립","mid",1],["비관","down",0]].filter(a=>on(a[0])).map(([n,c,j])=>({n:n+" 예시",c,w:2,v:[...pad,D.close,...D.paths[j][cur]],join:N-1})).concat([{n:"종가",c:"ink",w:2,v:[...past,...D.mid.map(()=>null)]}]),
extra:(x,y,bot,top,F)=>{const e=dates.length-1;
const pts=a=>[D.close,...a].map((v,i)=>x(N-1+i)+","+y(v));let s=(only==="전체"?`<polygon points="${pts(D.high).concat(pts(D.low).reverse()).join(" ")}" fill="var(--band)"/>`:"")+`<line x1="${x(N-1)}" x2="${x(N-1)}" y1="${top}" y2="${bot}" stroke="var(--axis)"/><text x="${x(N-1)-6}" y="${top+F-4}" text-anchor="end">예측 시작</text>`;
const by={};ins.forEach(v=>(by[v.date]=by[v.date]||[]).push(v.name.replace(/\s*\(.*\)/,"")));
Object.entries(by).forEach(([d,names],q)=>{const i=dates.findIndex(t=>t>=d);if(i<0)return;s+=`<line x1="${x(i)}" x2="${x(i)}" y1="${top}" y2="${bot}" stroke="var(--sub)" stroke-dasharray="3 4"/><text x="${x(i)}" y="${top-8-(q%3)*(F+5)}" text-anchor="middle">${esc(small?md(d):names.join(", "))}</text>`});
return small?s:s+[["낙관",D.high[E]],["중립",D.mid[E]],["비관",D.low[E]]].filter(a=>on(a[0])).map(([t,v])=>`<text x="${x(e)+10}" y="${y(v)-2}">${t}</text><text class="v" x="${x(e)+10}" y="${y(v)+F+1}">${P(v)}</text>`).join("")}});};
document.querySelectorAll(".spans button").forEach(b=>b.onclick=()=>{span=b.dataset.p;try{localStorage.setItem("span",span)}catch(e){}main()});
const choose=n=>{only=n;try{localStorage.setItem("scenario",n)}catch(e){}
document.querySelectorAll(".pick button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.n===n));document.querySelectorAll("[data-s]").forEach(b=>b.hidden=!on(b.dataset.s));area.hidden=n!=="전체";main();redraw()};
document.querySelectorAll(".pick button").forEach(b=>b.onclick=()=>choose(b.dataset.n));choose(only);next.onclick=()=>{cur=(cur+1)%np;main()};
draw(c2,{h:300,right:14,top:12,dates:D.btDates,tick:10,year:1,label:"과거에 그린 중립선과 실제 주가 비교",series:[{n:"낙관",c:"up",w:1.5,v:D.btHigh},{n:"중립",c:"mid",w:1.5,v:D.btMid},{n:"비관",c:"down",w:1.5,v:D.btLow},{n:"실제",c:"ink",w:2,v:D.btReal}]});
(function(){const R=D.records,A=R.filter(z=>z.n),done=A.filter(z=>z.n===z.h),avg=a=>a.reduce((p,q)=>p+q,0)/a.length;
if(!A.length){rec.innerHTML=`<p><b>${R.length?md(R[R.length-1].date)+" 종가 기준 예측을 저장했습니다.":"아직 저장된 예측이 없습니다."}</b> 다음 거래일 장이 끝난 뒤 다시 실행하면 여기에 실제 주가가 나타납니다.</p>`;return}
const ab=k=>avg(A.map(z=>Math.abs(z[k]))).toFixed(1);
rec.innerHTML=`<p>저장된 예측 ${R.length}개 중 ${A.length}개를 비교했습니다. 가장 최근 실제 주가가 비관과 낙관 사이에 있는 예측은 <b>${A.filter(z=>z.inside).length}개</b>입니다.${done.length?` 기간이 끝난 예측 ${done.length}개 중에서는 <b>${done.filter(z=>z.inside).length}개</b>가 사이에서 끝났습니다.`:""}</p>
<p>평균 오차: 중립선 <b>${ab("err")}%</b>, "가격이 그대로일 것"이라고만 했을 때 ${ab("flat")}%</p>
<p class="sub">${done.length<20?"끝난 예측이 아직 적어서 이 숫자로 잘 맞는지 판단하기는 이릅니다. ":""}날짜가 비슷한 예측은 결과도 비슷해서 개수만큼의 증거가 되지는 않습니다.</p>
<p style="margin-top:12px"><label>예측 고르기 <select id="pick">${A.map((z,i)=>`<option value="${i}">${z.date} 기준 (${z.n}/${z.h}일 지남)</option>`).join("")}</select></label></p>
<div class="legend"><span><i class="key" style="background:var(--ink)"></i>실제 주가</span><span data-s="낙관"><i class="key" style="background:var(--up)"></i>낙관</span><span data-s="중립"><i class="key" style="background:var(--mid)"></i>중립</span><span data-s="비관"><i class="key" style="background:var(--down)"></i>비관</span></div><div class="chart" id="c3"></div>
<div class="scroll"><table><thead><tr><th>예측 기준일</th><th>지난 날</th><th>비관 ~ 낙관</th><th>중립</th><th>실제</th><th>중립과 차이</th><th>범위 안?</th></tr></thead><tbody>${A.slice().reverse().map(z=>{const k=z.n-1;return `<tr><td>${z.date}</td><td>${z.n}/${z.h}</td><td>${n0(z.low[k])} ~ ${n0(z.high[k])}</td><td>${n0(z.mid[k])}</td><td><b>${n0(z.real[k])}</b></td><td>${sg(z.err)}</td><td>${z.inside?"안":"벗어남"}</td></tr>`}).join("")}</tbody></table></div>`;
const show=()=>{const z=A[pick.value],f=v=>[z.close,...v];draw(c3,{more:[...z.high,...z.low,...(z.paths||[]).map(p=>p[0]).flat()],h:320,right:20,top:14,dates:[z.date,...z.days],tick:0,label:"저장한 예측과 실제 주가 비교",series:[["낙관","up",z.high,2],["중립","mid",z.mid,1],["비관","down",z.low,0]].filter(q=>on(q[0])).flatMap(([n,c,v,j])=>z.paths?[{n:n+" 기준",c,w:1,dash:1,v:f(v)},{n:n+" 예시",c,w:2,v:f(z.paths[j][0])}]:[{n,c,w:2,v:f(v)}]).concat([{n:"실제",c:"ink",w:3,v:[...f(z.real),...Array(z.h-z.n).fill(null)]}])})};redraw=show;
pick.value=Math.max(0,A.findIndex(z=>z.n===Math.max(...A.map(q=>q.n))));pick.onchange=show;show();document.querySelectorAll("[data-s]").forEach(b=>b.hidden=!on(b.dataset.s))})();
</script></body></html>"""


def update_menu(page, name, day):
    """화면 위의 종목 고르기 목록. 이미 만든 화면들도 이 파일을 읽으므로 함께 갱신된다."""
    menu = page.with_name("forecast_list.js")
    try:
        rows = json.loads(menu.read_text(encoding="utf-8").partition("=")[2].rstrip(";\n"))
    except (OSError, ValueError):
        rows = []
    rows = [x for x in rows if x["file"] != page.name and page.with_name(x["file"]).exists()]
    rows.append({"file": page.name, "name": name, "date": day})
    rows.sort(key=lambda x: x["name"])
    menu.write_text("window.STOCKS=" + json.dumps(rows, ensure_ascii=False) + ";\n", encoding="utf-8")


def parse_event(text):
    d, _, name = text.partition(":")
    try:
        return date.fromisoformat(d), name or "일정"
    except ValueError:
        raise argparse.ArgumentTypeError("일정은 2027-01-08:잠정실적 형식으로 써 주세요")


def main():
    global H
    a = argparse.ArgumentParser(description="주가 시나리오와 예측 기록")
    a.add_argument("ticker", nargs="*", help="회사 이름이나 종목코드 (예: 현대차, 005930, AAPL)")
    a.add_argument("--related", help="관련 기업 종목코드, 쉼표로 구분")
    a.add_argument("--event", action="append", type=parse_event, default=[], help="예: 2027-01-08:잠정실적")
    a.add_argument("--name", help="뉴스 검색과 제목에 쓸 회사 이름")
    a.add_argument("--days", type=int, default=20, help="앞으로 며칠을 그릴지 (거래일, 5~40. 기본 20은 약 1달)")
    a.add_argument("--cost", type=float, default=0.3, help="사고팔 때 드는 왕복 비용 %% (기본 0.3)")
    a.add_argument("--start", default="2013-01-01", help="데이터 시작일")
    a.add_argument("--demo", action="store_true", help="가짜 데이터 사용")
    a.add_argument("--seed", type=int, default=0, help="가짜 데이터 번호")
    a.add_argument("--no-open", action="store_true", help="결과 화면을 자동으로 열지 않기")
    args = a.parse_args()
    wanted = " ".join(args.ticker)
    if not (wanted or args.demo):
        if not sys.stdin or not sys.stdin.isatty():
            a.error("회사 이름이나 종목코드가 필요합니다")
        wanted = input("어떤 종목을 볼까요? 회사 이름이나 종목코드: ").strip()
        if not wanted:
            sys.exit()
    if not 5 <= args.days <= 40:
        a.error("--days는 5에서 40 사이여야 합니다")
    H = args.days

    ticker = "DEMO" if args.demo else find_ticker(wanted)
    korean = args.demo or is_korean(ticker)
    news = []
    if args.demo:
        name, data = "예시 종목", load_demo(args.seed)
    else:
        related = [r.strip().upper() for r in args.related.split(",") if r.strip()] if args.related else RELATED.get(ticker, [])
        data = load_real(ticker, args.start, related)
        name = args.name or company_name(ticker)
        try:
            news = fetch_news(name, korean)
        except Exception as e:
            data[3]["최근 뉴스"] = f"받지 못함 ({type(e).__name__})"
    r = analyze(*data, korean, args.cost / 100)
    days = trading_days(data[0].index[-1].date(), H, korean)
    r.update(h=H, term={10: "2주", 20: "1달"}.get(H, f"{H}거래일"), name=name, demo=args.demo, korean=korean, news=news, days=[d.isoformat() for d in days],
             events=find_events(ticker, korean, days, args.event))

    f = (lambda v: f"{v:,.0f}원") if korean else (lambda v: f"${v:,.2f}")
    print(f"\n{name}  기준일 {r['date']}  종가 {f(r['close'])}  최근 추세 {r['state']}")
    print(f"{days[-1]} 시나리오 ({H}거래일 뒤)")
    for label, key in (("낙관", "high"), ("중립", "mid"), ("비관", "low")):
        print(f"  {label}: {f(r[key][-1])} ({100 * (r[key][-1] / r['close'] - 1):+.1f}%)")
    print(f"과거 시험: 비관과 낙관 사이 {r['inside']}% (목표 80%), 중립선에서는 보통 {r['typical']}% 벗어남")
    print(f"방향 예측: 오차 {-r['gain']:+.1f}% (±{r['margin']:.1f}) -> {'반영함' if r['useDrift'] else '낫다는 증거가 없어 반영하지 않음'}")
    print(f"방향 적중률 {r['hit']}% (흔한 방향만 찍기 {r['hitBase']}%)")
    print(f"비용 {r['cost']}% 뺀 모의 매매: 연 {r['trade']:+.1f}% (계속 보유 {r['tradeHold']:+.1f}%)")
    print("요인을 하나씩 더했을 때 오차 변화")
    for t in r["steps"]:
        print(f"  {t['name']}: {-t['gain']:+.1f}% (±{t['margin']:.1f}) {'채택' if t['ok'] else '제외'}")
    for m in r["missing"]:
        print(f"빠진 자료 - {m}")
    if args.demo:       # 예시용: 과거 두 시점까지만 보여주고 예측한 것을 기록으로 삼는다
        records = []
        for back in (H + 5, 8):
            print(f"비교 예시 만드는 중 ({back}일 전 시점)...")
            cut = data[0].index[-back - 1]
            past = analyze(data[0][:cut], {k: (s[:cut], lag) for k, (s, lag) in data[1].items()},
                           data[2][:cut], {}, korean, args.cost / 100)
            add_record(records, dict(past, h=H), trading_days(cut.date(), H, korean))
        add_record(records, r, days)
    else:
        store = Path(__file__).resolve().parent / "forecast_records" / f"{re.sub(r'[^0-9A-Za-z]', '_', ticker)}.json"
        records = load_records(store)
        if add_record(records, r, days):
            save_records(store, records)
            print(f"\n이번 예측을 저장했습니다: {store}")
        else:
            print(f"\n{r['date']} 기준 예측은 이미 저장되어 있어 처음 것을 그대로 둡니다.")
    r["records"] = compare(records, data[0]["Close"])
    for z in r["records"][-5:]:
        if z["n"]:
            print(f"  {z['date']} 예측, {z['n']}/{z['h']}일 지남: 중립 {f(z['mid'][z['n'] - 1])}, 실제 {f(z['real'][-1])}"
                  f" ({z['err']:+.1f}%) {'범위 안' if z['inside'] else '범위 벗어남'}")
    path = Path(f"forecast_{re.sub(r'[^0-9A-Za-z]', '_', ticker)}.html").resolve()
    payload = json.dumps(r, ensure_ascii=False).replace("<", "\\u003c")
    path.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    print(f"\n화면 저장: {path}")
    if not args.demo:
        update_menu(path, name, r["date"])
    if not args.no_open:
        webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
