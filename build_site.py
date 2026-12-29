"""
GitHub에서 매일 실행되는 프로그램: 목록의 종목을 예측하고, 휴대폰용 웹페이지를 만든다.

python build_site.py               목록 전체를 예측하고 페이지를 만든다
python build_site.py --add 현대차   종목을 목록에 더하고 그 종목만 예측한 뒤 페이지를 만든다
"""
import argparse
import json
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import FinanceDataReader as fdr

import stock_app as app
import stock_forecast as sf

HERE = Path(__file__).resolve().parent
LIST, SITE = HERE / "stocks.txt", HERE / "site"
ADD_URL = "https://github.com/sangbokjang1981-stack/stock-forecast/actions/workflows/forecast.yml"


def read_list():
    """stocks.txt: 한 줄에 '종목코드 이름'. #으로 시작하는 줄은 무시한다."""
    out = {}
    for line in LIST.read_text(encoding="utf-8").splitlines():
        code, _, name = line.strip().partition(" ")
        if code and not code.startswith("#") and app.TICKER.fullmatch(code.upper()):
            out[code.upper()] = name.strip() or code.upper()
    return out


def share_downloads():
    """환율, 지수처럼 모든 종목이 함께 쓰는 자료는 한 번만 받는다."""
    original, kept = fdr.DataReader, {}

    def reader(symbol, *args, **kw):
        key = (symbol, args, tuple(kw.items()))
        if key not in kept:
            for wait in (5, None):
                try:
                    kept[key] = original(symbol, *args, **kw)
                    break
                except Exception:
                    if wait is None:
                        raise
                    time.sleep(wait)
        return kept[key].copy()
    fdr.DataReader = reader


def download_ahead(tickers):
    """앞 종목을 계산하는 동안 다음 종목들의 주가와 수급을 미리 받는다. 수급 받기가 가장 오래 걸린다."""
    original = sf.fetch_flow

    def work(ticker):
        price = fdr.DataReader(ticker, "2013-01-01")
        return original(ticker, len(price) + 5)
    pool = ThreadPoolExecutor(2)
    waiting = {t: pool.submit(work, t) for t in tickers if sf.is_korean(t)}

    def fetch_flow(code, count):
        job = waiting.pop(code, None)
        try:
            if job:
                return job.result()
        except Exception:
            pass                             # 미리 받기에 실패했으면 지금 다시 받는다
        return original(code, count)
    sf.fetch_flow = fetch_flow


probe = fdr.DataReader               # 받은 것을 다시 쓰지 않고 매번 새로 받는 원래 기능


def wait_for_prices(minutes=40):
    """주가 서버가 응답하지 않으면 돌아올 때까지 잠시 기다린다."""
    end = time.time() + minutes * 60
    while True:
        try:
            probe("005930", f"{datetime.now() - timedelta(days=10):%Y-%m-%d}")
            return
        except Exception as e:
            if time.time() > end:
                print("주가 서버가 계속 응답하지 않아 그대로 진행합니다.", flush=True)
                return
            print(f"주가 서버를 기다리는 중 ({type(e).__name__})", flush=True)
            time.sleep(60)


def forecast(ticker):
    """예측 한 번. 자료가 부족한 종목 등은 이유를 돌려주고 넘어간다."""
    sys.argv = ["stock_forecast.py", ticker, "--no-open"]
    try:
        sf.main()
        return ""
    except SystemExit as e:
        return str(e.code) if e.code else ""
    except Exception as e:
        return f"{type(e).__name__}: {e}"[:200]


def static_page():
    """컴퓨터용 앱 화면을, 미리 만들어 둔 자료를 읽는 화면으로 바꾼다."""
    page = app.APP

    def swap(old, new):
        nonlocal page
        if page.count(old) != 1:
            raise RuntimeError(f"stock_app.py의 화면이 바뀌어 고칠 곳을 찾지 못했습니다: {old[:50]}")
        page = page.replace(old, new)
    start = page.index("const get=async(u,o)=>")
    end = page.index("\n", start)
    page = page[:start] + r"""const read=async f=>{let r;try{r=await fetch("data/"+f,{cache:"no-cache"})}catch(e){throw Error("인터넷 연결을 확인해 주세요.")}if(!r.ok)throw Error("이 종목은 목록에 없습니다.");return r.json()};
let LIST=null;const list=async()=>LIST||(LIST=await read("list.json"));
const get=async u=>{const q=new URL(u,location.href),v=k=>q.searchParams.get(k)||"";
if(q.pathname.endsWith("/api/list")){const d=await list();$("when").textContent=d.updated+" 갱신";return d.stocks}
if(q.pathname.endsWith("/api/search")){const k=v("q").replace(/\s/g,"").toUpperCase(),d=await list();return d.stocks.filter(z=>(z.t+" "+z.name.replace(/\s/g,"")).toUpperCase().includes(k)).slice(0,12)}
if(q.pathname.endsWith("/api/stock"))return read(v("t").replace(/[^0-9A-Za-z]/g,"_")+".json");
return{state:"idle"}};""" + page[end:]
    phone = page.index("<h2>휴대폰으로 보기</h2>")
    page = page[:phone] + f"""<p class="sub" id="when"></p><h2>종목 추가</h2><div class="box"><p>목록에 없는 종목은 GitHub에 로그인한 뒤 <a href="{ADD_URL}">실행 화면</a>에서 <b>Run workflow</b>를 누르고 회사 이름이나 종목코드를 입력하세요. 몇 분 뒤 여기에 나옵니다.</p></div>
<p class="sub">평일 오후 5시 반쯤과 밤 9시쯤, 하루 두 번 갱신됩니다. 학습용이며 투자 권유가 아닙니다.</p></section>""" + page[page.index("</section>", phone) + len("</section>"):]
    a = page.index('$("phone").onclick=')
    page = page[:a] + page[page.index("\n", a) + 1:]
    swap('<title>', '<meta name="robots" content="noindex"><title>')
    swap("찾는 종목이 없습니다. 종목코드로 검색해 보세요.", "목록에 없는 종목입니다. 첫 화면 아래의 종목 추가를 이용해 주세요.")
    swap('"아직 예측한 종목이 없습니다. 위에서 검색해 시작하세요."', '"아직 만들어진 예측이 없습니다."')
    a = page.index('<button id="make"')
    page = page[:a] + '<button id="make" type="button" hidden></button>' + page[page.index("</button>", a) + len("</button>"):]
    swap("location.href='/${S.page}'", "location.href='${S.page}'")
    swap("아직 이 종목의 예측이 없습니다. 위 버튼을 누르면 예측을 만들고, 그때부터 실제 주가와 비교합니다. 보통 1분 안팎 걸립니다.",
         "아직 이 종목의 예측이 없습니다.")
    return page


def build(names):
    shutil.rmtree(SITE, ignore_errors=True)
    (SITE / "data").mkdir(parents=True)
    rows = []
    for ticker, name in names.items():
        if not app.record_path(ticker).exists():
            continue
        try:
            d = app.stock(ticker)
        except Exception as e:
            print(f"[{name}] 주가를 받지 못해 화면에서 뺐습니다: {type(e).__name__}")
            continue
        d["live"] = None                     # 하루 한 번 만드는 화면이라 장중 가격은 넣지 않는다
        file = re.sub(r"[^0-9A-Za-z]", "_", ticker)
        (SITE / "data" / f"{file}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        if d["page"]:
            shutil.copy(HERE / d["page"], SITE / d["page"])
        rows.append({"t": ticker, "name": name, "last": d["records"][-1]["date"] if d["records"] else ""})
    if (HERE / "forecast_list.js").exists():
        shutil.copy(HERE / "forecast_list.js", SITE)
    now = datetime.now(timezone.utc) + timedelta(hours=9)
    (SITE / "data" / "list.json").write_text(
        json.dumps({"updated": f"{now:%Y-%m-%d %H:%M}", "stocks": rows}, ensure_ascii=False), encoding="utf-8")
    (SITE / "index.html").write_text(static_page(), encoding="utf-8")
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--add", default="", help="목록에 더할 회사 이름이나 종목코드")
    args = p.parse_args()
    names = read_list()
    sf.NAMES.update(names)
    sf.set_timeout()
    share_downloads()
    todo, wanted = list(names), args.add.strip()[:40]
    if wanted:
        ticker = sf.find_ticker(wanted)
        name = names.get(ticker) or app.name_of(ticker)
        sf.NAMES[ticker] = name
        todo = [ticker]
    wait_for_prices()
    download_ahead(todo)
    failed = {}
    for i, ticker in enumerate(todo, 1):
        print(f"\n===== {i}/{len(todo)} {sf.NAMES.get(ticker, ticker)} ({ticker})", flush=True)
        reason = forecast(ticker)
        if reason:
            failed[ticker] = reason
            print(f"건너뜀: {reason}")
    again = [t for t, reason in failed.items() if "부족" not in reason]
    if again:
        print(f"\n받지 못한 {len(again)}개 종목을 한 번 더 시도합니다.")
        wait_for_prices()
        for ticker in again:
            reason = forecast(ticker)
            if reason:
                failed[ticker] = reason
            else:
                del failed[ticker]
    if wanted and not failed and ticker not in names:
        with LIST.open("a", encoding="utf-8") as f:
            f.write(f"{ticker} {name}\n")
        names[ticker] = name
    count = build(names)
    print(f"\n예측 {len(todo) - len(failed)}개 성공, {len(failed)}개 건너뜀. 화면에 {count}개 종목.")
    for t, reason in failed.items():
        print(f"  {sf.NAMES.get(t, t)}: {reason}")
    if not count or len(failed) == len(todo):
        sys.exit("성공한 예측이 없습니다.")


if __name__ == "__main__":
    main()
