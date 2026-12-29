"""
내 주가 예측 앱: 종목을 검색해 실제 주가와 저장해 둔 예측을 비교한다.
stock_forecast.py와 같은 폴더에 두고 실행하면 컴퓨터와 휴대폰(같은 와이파이)에서 볼 수 있다.

설치:  python -m pip install segno        (휴대폰 연결용 QR 코드, 없어도 실행됨)
실행:  python stock_app.py
       python stock_app.py --pc-only      (휴대폰 연결 없이 이 컴퓨터에서만)

이 창을 닫으면 앱도 꺼진다. 학습용 도구이며 투자 권유가 아니다.
"""
import argparse
import hmac
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

os.environ.setdefault("TQDM_DISABLE", "1")          # 목록을 받을 때 진행 막대를 숨긴다
import pandas as pd

import stock_forecast as sf

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "forecast_records"
TICKER = re.compile(r"[0-9A-Z^][0-9A-Z.\-=]{0,14}")
KEY, URL = "", ""
prices, price_lock = {}, threading.Lock()
job, job_lock = {"state": "idle"}, threading.Lock()
us_names = []


def record_path(ticker):
    return RECORDS / f"{re.sub(r'[^0-9A-Za-z]', '_', ticker)}.json"


def page_name(ticker):
    return f"forecast_{re.sub(r'[^0-9A-Za-z]', '_', ticker)}.html"


# ---------------------------------------------------------------- 종목 검색

def load_us_names():
    """미국 종목 이름. 뒤에서 받아 두고 7일 동안 다시 쓴다. 못 받아도 기호로는 찾을 수 있다."""
    global us_names
    cache = RECORDS / "us_list.json"
    try:
        us_names = json.loads(cache.read_text(encoding="utf-8"))
        if time.time() - cache.stat().st_mtime < 7 * 86400:
            return
    except (OSError, ValueError):
        pass
    try:
        import FinanceDataReader as fdr
        rows = []
        for market in ("NASDAQ", "NYSE"):
            t = fdr.StockListing(market)
            rows += [[str(a), str(b)] for a, b in t[["Symbol", "Name"]].to_numpy()]
        if len(rows) > 500:
            us_names = rows
            RECORDS.mkdir(exist_ok=True)
            cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def search(text):
    key = re.sub(r"\s+", "", text).upper()
    if not key:
        return []
    known = [[c, n] for c, n in sf.NAMES.items() if not sf.is_korean(c)]
    ranked, seen = [], set()
    for code, name in known + sf.krx_list() + us_names:
        plain = name.upper().replace(" ", "")
        if code in seen or not TICKER.fullmatch(code):
            continue
        rank = 0 if key in (code, plain) else 1 if plain.startswith(key) or code.startswith(key) else 2 if key in plain else 9
        if rank < 9:
            seen.add(code)
            ranked.append((rank, code, name))
    ranked.sort(key=lambda x: x[0])           # 같은 순위면 시가총액이 큰 순서가 유지된다
    out = [{"t": c, "name": n} for _, c, n in ranked[:12]]
    if key not in seen and TICKER.fullmatch(key) and (sf.is_korean(key) or re.fullmatch(r"[A-Z^][A-Z.\-]{0,6}", key)):
        out.append({"t": key, "name": f"{key} (기호로 찾기)"})
    return out


def name_of(ticker):
    return next((n for c, n in us_names if c == ticker), None) or sf.company_name(ticker) \
        if ticker not in sf.NAMES else sf.NAMES[ticker]


# ---------------------------------------------------------------- 주가와 예측 비교

def get_close(ticker, since):
    """확정된 종가와, 장중이면 현재가. 1분 동안은 받은 것을 다시 쓴다."""
    with price_lock:
        hit = prices.get(ticker)
        if hit and time.time() - hit[0] < 60 and hit[1] <= since:
            return hit[2], hit[3]
    import FinanceDataReader as fdr
    d = fdr.DataReader(ticker, since)
    d = d[d["Close"] > 0].sort_index()
    if not len(d):
        raise ValueError("주가 자료가 없는 종목입니다")
    done = sf.drop_unfinished_day(d, sf.is_korean(ticker))
    live = float(d["Close"].iloc[-1]) if len(done) < len(d) else None
    close = done["Close"].astype(float)
    with price_lock:
        prices[ticker] = (time.time(), since, close, live)
    return close, live


def fill_paths(ticker, path, records):
    """예시 경로 없이 저장된 예전 기록에, 같은 날 만든 화면에 있던 경로를 붙인다. 예측값은 건드리지 않는다."""
    old = [r for r in records if not r.get("paths")]
    if not old:
        return
    try:
        page = (HERE / page_name(ticker)).read_text(encoding="utf-8")
        d = json.JSONDecoder().raw_decode(page[page.index("const D=") + 8:])[0]
        for r in old:
            if (r["date"], r["h"], r["mid"]) == (d["date"], d["h"], d["mid"]):
                r["paths"] = [[[round(v, 2) for v in p] for p in line[:3]] for line in d["paths"]]
                sf.save_records(path, records)
    except (OSError, ValueError, KeyError, TypeError):
        pass


def stock(ticker):
    path = record_path(ticker)
    records = sf.load_records(path)
    fill_paths(ticker, path, records)
    first = min([pd.Timestamp(r["date"]) for r in records], default=pd.Timestamp.now())
    since = f"{first - pd.Timedelta(days=400):%Y-%m-%d}"
    close, live = get_close(ticker, since)
    return {"t": ticker, "name": name_of(ticker), "korean": sf.is_korean(ticker), "live": live,
            "dates": [f"{d:%Y-%m-%d}" for d in close.index], "close": [float(v) for v in close],
            "records": sf.compare(records, close),
            "page": page_name(ticker) if (HERE / page_name(ticker)).exists() else None}


def my_stocks():
    """예측을 저장한 종목들. 화면이 바로 뜨도록 인터넷 없이 저장된 내용만 읽는다."""
    out = []
    for p in RECORDS.glob("*.json"):
        if p.stem in ("krx_list", "us_list") or ".broken" in p.name or not TICKER.fullmatch(p.stem):
            continue
        records = sf.load_records(p)
        if records:
            out.append({"t": p.stem, "name": name_of(p.stem), "count": len(records), "last": records[-1]["date"]})
    return sorted(out, key=lambda x: x["name"])


# ---------------------------------------------------------------- 예측 만들기

def run_forecast(ticker):
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        exe = exe.with_name("python.exe")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    lines = []
    try:
        p = subprocess.Popen([str(exe), str(HERE / "stock_forecast.py"), ticker, "--no-open"], cwd=HERE, env=env,
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        timer = threading.Timer(900, p.kill)
        timer.start()
        for line in p.stdout:
            if line.strip():
                lines.append(line.strip())
                if line.rstrip().endswith("..."):
                    job["step"] = line.strip()
        code = p.wait()
        timer.cancel()
    except OSError as e:
        code, lines = 1, [str(e)]
    with price_lock:
        prices.pop(ticker, None)
    with job_lock:
        job.update(state="done" if code == 0 else "failed", step=lines[-1][:300] if code and lines else "")


def start_forecast(ticker):
    with job_lock:
        if job["state"] == "running":
            return False
        job.clear()
        job.update(state="running", t=ticker, step="시작하는 중...")
    threading.Thread(target=run_forecast, args=(ticker,), daemon=True).start()
    return True


# ---------------------------------------------------------------- 웹 서버

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, kind="application/json", status=200, cookie=False):
        if not isinstance(body, bytes):
            body = (body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
        if cookie:
            self.send_header("Set-Cookie", f"key={KEY}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000")
        self.end_headers()
        self.wfile.write(body)

    def allowed(self, query):
        """주소에 붙은 열쇠나, 전에 받아 둔 쿠키가 맞아야 볼 수 있다."""
        try:
            c = SimpleCookie(self.headers.get("Cookie", "")).get("key")
        except Exception:
            c = None
        given = [query.get("key", [""])[0], c.value if c else ""]
        return any(hmac.compare_digest(g.encode(), KEY.encode()) for g in given)

    def ticker(self, query):
        t = query.get("t", [""])[0].upper()
        if not TICKER.fullmatch(t):
            raise ValueError("종목코드가 올바르지 않습니다")
        return t

    def handle_safely(self, work):
        u = urlsplit(self.path)
        query = parse_qs(u.query)
        if not self.allowed(query):
            return self.reply("<meta charset=utf-8><p>앱을 실행한 컴퓨터 화면의 주소나 QR 코드로 다시 접속해 주세요.</p>", "text/html", 403)
        try:
            work(u.path, query)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as e:
            self.reply({"error": str(e)}, status=400)
        except Exception as e:
            self.reply({"error": f"자료를 받지 못했습니다 ({type(e).__name__})"}, status=502)

    def do_GET(self):
        self.handle_safely(self.get)

    def do_POST(self):
        self.handle_safely(self.post)

    def get(self, path, query):
        if path == "/":
            return self.reply(APP, "text/html", cookie=True)
        if path == "/api/list":
            return self.reply(my_stocks())
        if path == "/api/search":
            return self.reply(search(query.get("q", [""])[0][:40]))
        if path == "/api/stock":
            return self.reply(stock(self.ticker(query)))
        if path == "/api/job":
            return self.reply(dict(job))
        if path == "/api/phone":
            return self.reply({"url": URL, "qr": qr_code(URL) if URL else ""})
        if re.fullmatch(r"/forecast_([0-9A-Za-z_]+\.html|list\.js)", path) and (HERE / path[1:]).is_file():
            return self.reply((HERE / path[1:]).read_bytes(), "text/html" if path.endswith("html") else "text/javascript")
        self.reply({"error": "없는 주소입니다"}, status=404)

    def post(self, path, query):
        if path != "/api/forecast" or self.headers.get("X-App") != "1":
            return self.reply({"error": "없는 주소입니다"}, status=404)
        self.reply({"started": start_forecast(self.ticker(query))})


def qr_code(url):
    try:
        import segno
        return segno.make(url, micro=False).svg_inline(omitsize=True, border=3, dark="#000", light="#fff")
    except ImportError:
        return ""


def lan_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))        # 실제로 보내지는 않고, 쓰이는 주소만 알아낸다
            return s.getsockname()[0]
        except OSError:
            return ""


APP = r"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="mobile-web-app-capable" content="yes"><meta name="apple-mobile-web-app-capable" content="yes"><meta name="apple-mobile-web-app-title" content="내 주가 예측">
<title>내 주가 예측</title><link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%23191919'/%3E%3Cpath d='M5 22l7-7 5 4 10-11' fill='none' stroke='%2300a888' stroke-width='3'/%3E%3C/svg%3E"><style>
:root{color-scheme:light;--page:#f9f9f9;--card:#fff;--ink:#191919;--sub:#666;--grid:#e7e7e7;--axis:#c2c2c2;--up:#dc3c3d;--down:#257de0;--mid:#00a07f;--band:#8080801c}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--card:#191919;--ink:#efefef;--sub:#9c9c9c;--grid:#303030;--axis:#474747;--up:#eb6263;--down:#338ced;--mid:#00a888;--band:#a0a0a022}}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.55 "Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",sans-serif;word-break:keep-all}
main{max-width:820px;margin:auto;padding:16px 16px 56px}h1{font-size:22px;margin:0}h2{font-size:16px;margin:26px 0 8px}p{margin:6px 0}a{color:inherit}
.sub{color:var(--sub);font-size:14px}.search{position:relative}input{width:100%;font:inherit;padding:12px 14px;border:1px solid var(--axis);border-radius:10px;background:var(--card);color:var(--ink)}
button,select{font:inherit;font-size:15px;color:var(--ink);background:var(--card);border:1px solid var(--axis);border-radius:8px;padding:9px 14px;cursor:pointer;max-width:100%}button:disabled{opacity:.5}
.main{background:var(--ink);color:var(--card);border-color:var(--ink)}.list{border:1px solid var(--grid);border-radius:10px;background:var(--card);overflow:hidden}
.list button{display:flex;justify-content:space-between;gap:12px;width:100%;border:0;border-radius:0;border-bottom:1px solid var(--grid);padding:13px 14px;text-align:left}.list button:last-child{border-bottom:0}
#found{position:absolute;z-index:5;left:0;right:0;top:calc(100% + 4px);box-shadow:0 6px 20px #0003;max-height:60vh;overflow:auto}
.price{font-size:30px;font-weight:700;line-height:1.3}.row{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}.row [aria-pressed=true]{background:var(--ink);color:var(--card);border-color:var(--ink)}
.box{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:14px;margin-top:12px}.key{display:inline-block;width:16px;height:4px;border-radius:2px;vertical-align:middle;margin-right:6px}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;font-size:14px;color:var(--sub)}.chart{position:relative;margin-top:8px;touch-action:pan-y}svg{display:block;width:100%}.chart text{fill:var(--sub);font-size:12px;font-family:inherit}
.tip{position:absolute;top:0;pointer-events:none;background:var(--card);border:1px solid var(--axis);border-radius:6px;padding:6px 10px;font-size:13px;white-space:nowrap}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th{color:var(--sub);font-weight:400}th,td{padding:8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}
#qr svg{width:210px;height:210px;display:block;border-radius:8px}
</style></head><body><main>
<div class="search"><input id="q" type="search" placeholder="종목 검색 (예: 현대차, 005930, AAPL)" autocomplete="off" aria-label="종목 검색"><div id="found" class="list" hidden></div></div>
<section id="home"><h2>내 종목</h2><div id="mine" class="list"></div>
<h2>휴대폰으로 보기</h2><div class="box"><button id="phone" type="button">연결 방법 보기</button><div id="qr"></div></div></section>
<section id="view" hidden></section></main><script>
const $=i=>document.getElementById(i),esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const get=async(u,o)=>{let r;try{r=await fetch(u,o)}catch(e){throw Error("컴퓨터의 앱에 연결되지 않습니다. 앱이 켜져 있는지 확인해 주세요.")}const d=await r.json().catch(()=>({error:"다시 접속해 주세요"}));if(!r.ok)throw Error(d.error);return d};
const md=d=>+d.slice(5,7)+"/"+ +d.slice(8),sg=v=>(v>0?"+":"")+v.toFixed(1)+"%";
let S=null,only="전체",picked=0,mode="next",shape=0,span="3달",seq=0,timer=0,busy=null;
const n0=v=>S.korean?Math.round(v).toLocaleString("ko-KR"):v.toFixed(2),P=v=>S.korean?n0(v)+"원":"$"+n0(v),on=n=>only==="전체"||only===n;
const SPANS={"1달":21,"3달":63,"6달":126,"1년":250};try{const v=localStorage.getItem("span");if(SPANS[v])span=v}catch(e){}
const asked=new Set();
const go=t=>{location.hash=t?encodeURIComponent(t):""};
const items=(box,a,empty)=>{box.innerHTML=a.length?a.map((z,i)=>`<button type="button" data-i="${i}"><span>${esc(z.name)}</span><span class="sub">${esc(z.t)}${z.last?` · ${md(z.last)} 예측`:""}</span></button>`).join(""):`<p class="sub" style="padding:12px 14px;margin:0">${empty}</p>`;box.querySelectorAll("button").forEach(b=>b.onclick=()=>{$("found").hidden=true;$("q").value="";$("q").blur();go(a[b.dataset.i].t)})};
$("q").oninput=()=>{clearTimeout(timer);const v=$("q").value.trim(),k=++seq;if(!v){$("found").hidden=true;return}timer=setTimeout(async()=>{try{const a=await get("/api/search?q="+encodeURIComponent(v));if(k===seq){items($("found"),a,"찾는 종목이 없습니다. 종목코드로 검색해 보세요.");$("found").hidden=false}}catch(e){if(k===seq){$("found").innerHTML=`<p style="padding:12px 14px;margin:0">${esc(e.message)}</p>`;$("found").hidden=false}}},200)};
$("q").onkeydown=e=>{if(e.key==="Enter"){const b=$("found").querySelector("button");if(b&&!$("found").hidden)b.click()}if(e.key==="Escape")$("found").hidden=true};
document.addEventListener("click",e=>{if(!e.target.closest(".search"))$("found").hidden=true});
$("phone").onclick=async()=>{const d=await get("/api/phone").catch(e=>({error:e.message}));$("qr").innerHTML=d.url?`<p>휴대폰을 <b>같은 와이파이</b>에 연결하고 카메라로 비추거나 주소를 입력하세요.</p>${d.qr}<p style="word-break:break-all"><b>${esc(d.url)}</b></p><p class="sub">이 주소를 아는 사람은 같은 와이파이에서 앱을 볼 수 있으니 공유하지 마세요. 접속한 뒤 브라우저 메뉴의 "홈 화면에 추가"를 누르면 앱처럼 쓸 수 있습니다.</p>`:`<p>${esc(d.error||"지금은 이 컴퓨터에서만 볼 수 있게 실행되어 있습니다.")}</p>`};
async function route(){const t=decodeURIComponent(location.hash.slice(1));$("home").hidden=!!t;$("view").hidden=!t;S=null;if(!t){try{items($("mine"),await get("/api/list"),"아직 예측한 종목이 없습니다. 위에서 검색해 시작하세요.")}catch(e){$("mine").innerHTML=`<p style="padding:12px 14px">${esc(e.message)}</p>`}return}
only="전체";picked=0;mode="next";shape=0;await load(t)}
async function load(t){const now=()=>decodeURIComponent(location.hash.slice(1))===t;$("view").innerHTML=`<p style="margin-top:20px"><button type="button" onclick="go('')">← 내 종목</button></p><p>주가를 받는 중입니다...</p>`;
try{const d=await get("/api/stock?t="+encodeURIComponent(t));if(!now())return;S=d;S.records.reverse();picked=0;mode="next";render();await watch();const m=$("make"),k=t+S.dates.at(-1);if(now()&&m&&!m.hidden&&!m.disabled&&!asked.has(k)){asked.add(k);m.click()}}catch(e){if(now())$("view").innerHTML=`<p style="margin-top:20px"><button type="button" onclick="go('')">← 내 종목</button></p><p>${esc(e.message)}</p>`}}
function render(){const n=S.close.length,last=S.close[n-1],prev=S.close[n-2],R=S.records,r=R[picked],A=R.filter(z=>z.n),fresh=R.some(z=>z.date===S.dates[n-1]);
$("view").innerHTML=`<p style="margin-top:20px"><button type="button" onclick="go('')">← 내 종목</button></p><h1>${esc(S.name)} <span class="sub">${esc(S.t)}</span></h1>
<p class="price">${P(last)}</p><p class="sub">${md(S.dates[n-1])} 종가${prev?`, 전날보다 ${sg((last/prev-1)*100)}`:""}${S.live?`. 지금 장중 ${P(S.live)}`:""}</p>
<div class="row"><button id="make" class="main" type="button" ${fresh?"disabled":""}>${fresh?"최신 예측이 저장되어 있습니다":R.length?"오늘 기준으로 다시 예측":"이 종목 예측 시작하기"}</button>${S.page?`<button type="button" onclick="location.href='/${S.page}'">자세한 분석 보기</button>`:""}</div><p id="job" role="status"></p>
<div class="box">${r?`<div class="row" style="margin-top:0"><button type="button" class="md" data-m="next" aria-pressed="${mode==="next"}">앞으로 ${R[0].h===20?"1달":R[0].h+"거래일"}</button>${A.length?`<button type="button" class="md" data-m="past" aria-pressed="${mode==="past"}">지난 예측과 비교</button>`:""}</div><h2 style="margin:0">${mode==="next"?`${md(r.date)} 종가 기준, ${md(r.days.at(-1))}까지 예측`:"지난 예측과 실제 주가"}</h2><div class="row">${["전체","낙관","중립","비관"].map(x=>`<button type="button" class="sc" aria-pressed="${x===only}">${x}</button>`).join("")}</div>
${mode==="past"?`<label class="sub">비교할 예측 <select id="pick">${R.map((z,i)=>z.n?`<option value="${i}"${i===picked?" selected":""}>${z.date} 기준 (${z.n}/${z.h}일 지남)</option>`:"").join("")}</select></label>`:""}
<p>${mode==="next"?`${md(r.days.at(-1))} 예상: ${[["낙관",r.high],["중립",r.mid],["비관",r.low]].filter(z=>on(z[0])).map(z=>`${z[0]} <b>${P(z[1].at(-1))}</b>`).join(", ")}`:r.n?`${r.n}거래일이 지난 지금, 실제 주가는 중립선보다 <b>${sg(r.err)}</b>이고 비관과 낙관 사이 <b>${r.inside?"안에 있습니다":"밖에 있습니다"}</b>.`:"아직 비교할 실제 주가가 없습니다. 다음 거래일 장이 끝나면 검은 선이 예측 위에 이어집니다."}</p>`:`<h2 style="margin:0">최근 실제 주가</h2><p class="sub">아직 이 종목의 예측이 없습니다. 위 버튼을 누르면 예측을 만들고, 그때부터 실제 주가와 비교합니다. 보통 1분 안팎 걸립니다.</p>`}
<div class="row" role="group" aria-label="지난 주가 기간">${Object.keys(SPANS).map(x=>`<button type="button" class="sp" aria-pressed="${x===span}">${x}</button>`).join("")}</div>
<div class="legend"><span><i class="key" style="background:var(--ink)"></i>실제 주가</span>${r?[["낙관","up"],["중립","mid"],["비관","down"]].filter(a=>on(a[0])).map(([a,c])=>`<span><i class="key" style="background:var(--${c})"></i>${a}</span>`).join("")+(r.paths?"<span>점선: 기준선</span>":""):""}</div><div class="chart" id="c"></div>
${r&&r.paths?`<p><button id="shape" type="button">다른 모양 보기</button> <span class="sub">${shape+1} / ${r.paths[0].length}</span></p><p class="sub">흔들리는 선은 과거에 실제로 나온 움직임을 입힌 <b>예시</b>입니다. 어느 날 오르고 내릴지를 맞힌 것이 아니므로, 맞았는지는 점선과 회색 범위로 계산합니다.</p>`:""}</div>
${A.length?`<h2>지금까지의 예측 성적</h2><p>비교한 예측 ${A.length}개 중 <b>${A.filter(z=>z.inside).length}개</b>가 지금 범위 안에 있습니다. 평균 오차는 중립선 ${avg(A,"err")}%, "가격 그대로"라고만 했을 때 ${avg(A,"flat")}%입니다.</p>${A.filter(z=>z.n===z.h).length<20?'<p class="sub">끝난 예측이 적어 아직 잘 맞는지 판단하기는 이릅니다. 목표는 10개 중 8개가 범위 안에서 끝나는 것입니다.</p>':""}
<div class="box scroll"><table><thead><tr><th>예측일</th><th>지난 날</th><th>중립</th><th>실제</th><th>차이</th><th>범위</th></tr></thead><tbody>${A.map(z=>`<tr><td>${md(z.date)}</td><td>${z.n}/${z.h}</td><td>${n0(z.mid[z.n-1])}</td><td><b>${n0(z.real[z.n-1])}</b></td><td>${sg(z.err)}</td><td>${z.inside?"안":"벗어남"}</td></tr>`).join("")}</tbody></table></div>`:""}
<p class="sub" style="margin-top:16px">선은 가격을 맞히는 것이 아니라 예상 범위입니다. 학습용이며 투자 권유가 아닙니다.</p>`;
document.querySelectorAll(".md").forEach(b=>b.onclick=()=>{mode=b.dataset.m;shape=0;picked=mode==="next"?0:R.reduce((m,z,i)=>z.n>R[m].n?i:m,0);render();watch()});
document.querySelectorAll(".sc").forEach(b=>b.onclick=()=>{only=b.textContent;render();watch()});if($("pick"))$("pick").onchange=e=>{picked=+e.target.value;render();watch()};
document.querySelectorAll(".sp").forEach(b=>b.onclick=()=>{span=b.textContent;try{localStorage.setItem("span",span)}catch(e){}render();watch()});
if($("shape"))$("shape").onclick=()=>{shape=(shape+1)%r.paths[0].length;render();watch()};
$("make").onclick=async()=>{$("make").disabled=true;try{const d=await get("/api/forecast?t="+encodeURIComponent(S.t),{method:"POST",headers:{"X-App":"1"}});if(!d.started)$("job").textContent="다른 종목을 예측하는 중입니다. 끝난 뒤 다시 눌러 주세요.";busy=d.started?S.t:null;if(busy)watch();else $("make").disabled=false}catch(e){$("job").textContent=e.message;$("make").disabled=false}};draw(r)}
const avg=(a,k)=>(a.reduce((p,z)=>p+Math.abs(z[k]),0)/a.length).toFixed(1);
async function watch(){clearTimeout(watch.t);const mine=S&&S.t;if(!mine)return;let j;try{j=await get("/api/job")}catch(e){watch.t=setTimeout(watch,3000);return}if(!S||S.t!==mine||j.t!==mine)return;
if(j.state==="running"){busy=mine;$("make").disabled=true;$("job").textContent="예측을 만들고 있습니다. "+(j.step||"");watch.t=setTimeout(watch,1500)}
else if(busy===mine){busy=null;if(j.state==="done")load(mine);else{$("make").disabled=false;$("job").textContent="예측을 만들지 못했습니다: "+j.step}}}
function draw(r){const box=$("c"),W=Math.max(300,box.clientWidth),H=W<500?300:360,L=S.korean&&Math.max(...S.close)>=1e6?70:58,R=12,T=14,B=26;
let b=r?S.dates.indexOf(r.date):S.close.length-1;const a0=Math.max(0,b-SPANS[span]),end=r?b+r.h:b,past=S.dates.slice(a0,b+1),dates=r?[...past,...r.days]:past,k=past.length-1;
const real=S.close.slice(a0,Math.min(S.close.length,end+1)),lines=r?[["낙관","up",r.high,2],["중립","mid",r.mid,1],["비관","down",r.low,0]].filter(z=>on(z[0])).map(z=>[...z.slice(0,3),r.paths&&r.paths[z[3]][shape]]):[],wild=r&&r.paths?r.paths.flat(2):[];
let lo=Math.min(...real,...wild,...(r?r.low:[])),hi=Math.max(...real,...wild,...(r?r.high:[]));const raw=(hi-lo||hi*.02)/4,m=10**Math.floor(Math.log10(raw)),st=[1,2,2.5,5,10].map(x=>x*m).find(x=>x>=raw);lo=Math.floor((lo-raw*.15)/st)*st;hi=Math.ceil((hi+raw*.15)/st)*st;
const n=dates.length,x=i=>L+i*(W-L-R)/(n-1),y=v=>H-B-(v-lo)*(H-T-B)/(hi-lo),line=(v,o,c,w,d)=>`<path d="${v.map((q,i)=>(i?"L":"M")+x(i+o).toFixed(1)+" "+y(q).toFixed(1)).join("")}" fill="none" stroke="var(--${c})" stroke-width="${w}"${d?' stroke-dasharray="4 4"':""} stroke-linejoin="round"/>`;let s="";
for(let v=lo;v<=hi+st/9;v+=st)s+=`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${L-6}" y="${y(v)+4}" text-anchor="end">${n0(v)}</text>`;
const every=Math.ceil(n/(W<500?4:7));for(let i=k%every;i<n;i+=every)s+=`<text x="${Math.min(x(i),W-18)}" y="${H-6}" text-anchor="middle">${SPANS[span]>100?dates[i].slice(2,7).replace("-","."):md(dates[i])}</text>`;
if(r){const f=v=>[r.close,...v],p=(v,d)=>f(v).map((q,i)=>x(k+i)+","+y(q));if(only==="전체")s+=`<polygon points="${p(r.high).concat(p(r.low).reverse()).join(" ")}" fill="var(--band)"/>`;s+=`<line x1="${x(k)}" x2="${x(k)}" y1="${T}" y2="${H-B}" stroke="var(--axis)"/><text x="${x(k)-5}" y="${T+8}" text-anchor="end">예측한 날</text>`+lines.map(z=>z[3]?line(f(z[2]),k,z[1],1,1)+line(f(z[3]),k,z[1],2):line(f(z[2]),k,z[1],2)).join("")}
s+=line(real,0,"ink",2.5);box.innerHTML=`<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="실제 주가와 예측 비교">${s}<line class="h" y1="${T}" y2="${H-B}" stroke="var(--sub)" visibility="hidden"/></svg><div class="tip" hidden></div>`;
const g=box.firstChild,t=box.lastChild,h=g.querySelector(".h");g.onpointermove=g.onpointerdown=e=>{const q=g.getBoundingClientRect(),i=Math.max(0,Math.min(n-1,Math.round((e.clientX-q.left-L)/(W-L-R)*(n-1))));h.setAttribute("x1",x(i));h.setAttribute("x2",x(i));h.setAttribute("visibility","visible");t.hidden=false;
t.innerHTML=dates[i]+(real[i]!=null?`<br>실제 <b>${P(real[i])}</b>`:"")+(i>k?lines.map(z=>`<br>${z[0]} <b>${P((z[3]||z[2])[i-k-1])}</b>${z[3]?` (기준 ${n0(z[2][i-k-1])})`:""}`).join(""):"");t.style.left=(x(i)>W/2?x(i)-t.offsetWidth-10:x(i)+10)+"px"};g.onpointerleave=()=>{t.hidden=true;h.setAttribute("visibility","hidden")}}
let wide=innerWidth;addEventListener("resize",()=>{if(S&&innerWidth!==wide){wide=innerWidth;draw(S.records[picked])}});addEventListener("hashchange",route);route();
</script></body></html>"""


def main():
    global KEY, URL
    p = argparse.ArgumentParser(description="내 주가 예측 앱")
    p.add_argument("--pc-only", action="store_true", help="이 컴퓨터에서만 볼 수 있게 실행")
    p.add_argument("--port", type=int, default=8765, help="포트 번호 (기본 8765)")
    p.add_argument("--no-open", action="store_true", help="브라우저를 자동으로 열지 않기")
    args = p.parse_args()

    RECORDS.mkdir(exist_ok=True)
    key_file = RECORDS / "app_key.txt"
    KEY = key_file.read_text(encoding="utf-8").strip() if key_file.exists() else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{12,}", KEY):
        KEY = secrets.token_urlsafe(12)
        key_file.write_text(KEY, encoding="utf-8")
    try:
        ThreadingHTTPServer.allow_reuse_address = os.name != "nt"
        server = ThreadingHTTPServer(("127.0.0.1" if args.pc_only else "0.0.0.0", args.port), Handler)
    except OSError:
        sys.exit(f"{args.port}번 포트를 쓸 수 없습니다. 앱이 이미 켜져 있는지 확인하거나 --port 8770처럼 바꿔 보세요.")
    server.daemon_threads = True
    ip = "" if args.pc_only else lan_address()
    URL = f"http://{ip}:{args.port}/?key={KEY}" if ip else ""
    here = f"http://127.0.0.1:{args.port}/?key={KEY}"
    sf.set_timeout()
    threading.Thread(target=load_us_names, daemon=True).start()
    print("앱을 켰습니다. 이 창을 닫으면 앱도 꺼집니다.")
    print(f"  이 컴퓨터: {here}")
    if URL:
        print(f"  휴대폰(같은 와이파이): {URL}")
        print("  윈도우 방화벽 창이 뜨면 '개인 네트워크'만 허용해 주세요.")
    if not args.no_open:
        threading.Timer(0.5, webbrowser.open, [here]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("앱을 껐습니다.")


if __name__ == "__main__":
    main()
