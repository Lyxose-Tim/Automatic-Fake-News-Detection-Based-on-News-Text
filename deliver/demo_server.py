# -*- coding: utf-8 -*-
"""本地演示页面（只用标准库 http.server，只监听 127.0.0.1，不引用任何外部资源）。CUMCM 环境。
用法（在 fake_news 目录下）：python -I deliver/demo_server.py [--port 8765]，然后浏览器打开 http://127.0.0.1:8765/
功能：输入标题和正文；以 DETECTOR（O 阶段识别模型：校准后的 P(FAKE) 与 FAKE / REAL / UNCERTAIN）为主显示，同时显示 STD 作为对照（另附 ROBUST、LR 参考）；显示 LR 贡献最大的 10 个字符 n-gram；可展开查看 DETECTOR 预处理后的文本；
内置开发集示例（含"弯引号改直引号后 STD 判断翻转"的例子）。"""
import sys
import json
import argparse
import threading
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import Predictor, fl  # noqa: E402
import common  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXAMPLES_PATH = HERE / "examples.json"
EXAMPLES = []          # 在 main() 中解析参数之后再读取（examples.json 不进仓库，需先生成）
LOCK = threading.Lock()
P = {}

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fake-news classifier demo</title><style>
:root{--fg:#1f2328;--muted:#59636e;--bg:#fff;--card:#f6f8fa;--line:#d0d7de;--fake:#c0504d;--real:#4f81bd}
body{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--fg);background:var(--bg);margin:0;padding:16px;max-width:980px;margin:auto}
h1{font-size:20px;margin:8px 0} .muted{color:var(--muted);font-size:13px}
label{font-weight:600;display:block;margin-top:10px} input,textarea,select{width:100%;box-sizing:border-box;font:inherit;padding:8px;border:1px solid var(--line);border-radius:6px}
textarea{min-height:180px} button{margin-top:10px;padding:8px 16px;font:inherit;border:0;border-radius:6px;background:#1f6feb;color:#fff;cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}
.big{font-size:26px;font-weight:700} .bar{height:10px;background:#e5e7eb;border-radius:5px;overflow:hidden;margin-top:6px}
.bar>div{height:100%} table{border-collapse:collapse;width:100%;font-size:13px} td,th{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left}
code{background:#eef1f4;padding:1px 4px;border-radius:4px;white-space:pre} pre{white-space:pre-wrap;font-size:13px}
</style></head><body>
<h1>Fake-news classifier — local demo</h1>
<p class="muted">DETECTOR = the recognition model (O stage): anti-shortcut training, temperature-calibrated P(FAKE), and UNCERTAIN when the calibrated probability is within &plusmn;&delta; of 0.5. STD = DistilBERT on the original text (v2 model, shown for comparison; it is sensitive to quote style). ROBUST = the same model trained and applied on shortcut-masked text (V4: source names, web traces, dates removed; curly quotes straightened). LR = TF-IDF + logistic regression (reference). Probabilities are P(FAKE). Not a fact-checking tool: it judges writing style and source patterns from a 2015–2016 US news corpus.</p>
<label for="ex">Built-in examples (development set — these documents were part of the training data)</label>
<select id="ex"><option value="">— choose an example —</option></select>
<p id="exnote" class="muted"></p>
<label for="title">Title</label><input id="title">
<label for="text">Body text</label><textarea id="text"></textarea>
<button id="go">Classify</button> <span id="status" class="muted"></span>
<div class="grid" id="res"></div>
<div class="card" style="margin-top:12px"><b>Top 10 character n-grams in the LR decision</b> <span class="muted">(coefficient × TF-IDF value; positive = towards FAKE; ␣ = space)</span>
<table id="top"><thead><tr><th>#</th><th>n-gram</th><th>contribution</th></tr></thead><tbody></tbody></table></div>
<details class="card" style="margin-top:12px"><summary><b>Show the text the DETECTOR sees after its preprocessing</b></summary><pre id="v4"></pre></details>
<script>
const ex=__EXAMPLES__;const sel=document.getElementById('ex');
ex.forEach((e,i)=>{const o=document.createElement('option');o.value=i;o.textContent=e.name;sel.appendChild(o);});
sel.onchange=()=>{const e=ex[sel.value];if(!e)return;title.value=e.title;text.value=e.text;
 document.getElementById('exnote').textContent=e.note+' True label: '+e.true_label+'.';};
function card(name,r,main){const c=document.createElement('div');c.className='card';if(main)c.style.border='2px solid #1f6feb';const col=r.label=='UNCERTAIN'?'#8a6d00':(r.p>0.5?'var(--fake)':'var(--real)');
 const h=document.createElement('b');h.textContent=name;const v=document.createElement('div');v.className='big';v.style.color=col;
 v.textContent=r.label+'  '+(r.p*100).toFixed(1)+'%';const b=document.createElement('div');b.className='bar';const f=document.createElement('div');
 f.style.width=(r.p*100)+'%';f.style.background=col;b.appendChild(f);const m=document.createElement('div');m.className='muted';
 m.textContent=(main?'calibrated P(FAKE) · ':'P(FAKE) · ')+r.version;c.append(h,v,b,m);return c;}
document.getElementById('go').onclick=async()=>{const st=document.getElementById('status');st.textContent='running…';
 const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({title:title.value,text:text.value})});
 const d=await r.json();const res=document.getElementById('res');res.innerHTML='';
 res.append(card('DETECTOR (recognition model)',d.detector,true),card('STD (comparison)',d.std),card('ROBUST (reference)',d.robust),card('LR (reference)',d.lr));
 const tb=document.querySelector('#top tbody');tb.innerHTML='';d.lr_top.forEach((t,i)=>{const tr=document.createElement('tr');
 [String(i+1),t[0].replace(/ /g,'␣'),(t[1]>0?'+':'')+t[1].toFixed(3)].forEach((x,j)=>{const td=document.createElement('td');
 if(j==1){const c=document.createElement('code');c.textContent=x;td.appendChild(c);}else td.textContent=x;tr.appendChild(td);});tb.appendChild(tr);});
 document.getElementById('v4').textContent='['+d.pre+']\\n'+d.v4.title+'\\n\\n'+d.v4.text;st.textContent=d.device+' · '+d.ms+' ms';};
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        b = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.replace("__EXAMPLES__", json.dumps(EXAMPLES, ensure_ascii=False).replace("</", "<\\/")),
                       "text/html; charset=utf-8")
        elif self.path == "/api/examples":
            self._send(200, json.dumps(EXAMPLES, ensure_ascii=False), "application/json; charset=utf-8")
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if self.path != "/api/predict":
            return self._send(404, "not found", "text/plain; charset=utf-8")
        import time
        n = int(self.headers.get("Content-Length", "0"))
        if n > 2_000_000:
            return self._send(413, "too large", "text/plain; charset=utf-8")
        try:
            d = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            title, text = str(d.get("title", "")), str(d.get("text", ""))
        except (ValueError, AttributeError) as e:
            return self._send(400, json.dumps({"error": f"bad request: {e}"}), "application/json; charset=utf-8")
        df = pd.DataFrame({"title": [title], "text": [text]})
        t0 = time.perf_counter()
        with LOCK:
            out = {}
            for m in ("detector", "std", "robust", "lr"):
                pa = P[m].p_fake(df)
                out[m] = {"p": float(pa[0]), "label": str(P[m].labels(pa)[0]), "version": P[m].version}
            out["detector"]["delta"] = P["detector"].delta
            out["lr_top"] = fl.lr_contributions(P["lr"].bundle, title, text, 10)
            pre = P["detector"].pre
            v4 = (common.masked_df(df, pre) if pre else df).iloc[0]
            out["pre"] = f"preprocessing: {pre or 'none'}"
        out["v4"] = {"title": v4["title"], "text": v4["text"]}
        out["device"] = P["detector"].device.type
        out["ms"] = round((time.perf_counter() - t0) * 1000)
        self._send(200, json.dumps(out, ensure_ascii=False), "application/json; charset=utf-8")

    def log_message(self, fmt, *args):
        sys.stderr.write("[demo] " + fmt % args + "\n")


def main():
    global EXAMPLES
    ap = argparse.ArgumentParser(description="Local demo page (127.0.0.1 only). Requires deliver/examples.json "
                                             "(generate it with: python -I deliver/build_examples.py) and the four delivered models.")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    if not EXAMPLES_PATH.exists():
        sys.stderr.write(f"[demo] missing {EXAMPLES_PATH.name}: it contains development-set text and is not in the repository.\n"
                         "[demo] generate it first:  python -I deliver/build_examples.py\n")
        sys.exit(2)
    EXAMPLES = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    for m in ("detector", "std", "robust", "lr"):
        P[m] = Predictor(m)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"Demo running at http://127.0.0.1:{a.port}/  (Ctrl+C to stop)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
