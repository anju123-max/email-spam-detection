"""
Email Spam Detector – Flask App
Serves the web UI at  http://localhost:5000
API endpoints:
  POST /predict   → single email
  POST /batch     → multiple emails
  GET  /health    → status check
"""

import os
import webbrowser
import threading
from flask import Flask, request, jsonify, Response

app = Flask(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "model/spam_model.pkl")

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SpamShield · Email Spam Detector</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:ital,wght@0,400;0,500;1,400&display=swap" rel="stylesheet" />
<style>
  :root {
    --bg:#0a0a0f;--surface:#13131a;--card:#1a1a24;--border:#2a2a3a;
    --accent:#00e5ff;--accent2:#ff3d6b;--spam-clr:#ff3d6b;--ham-clr:#00e5a0;
    --text:#e8e8f0;--muted:#6b6b88;
    --font-head:'Syne',sans-serif;--font-mono:'DM Mono',monospace;
  }
  *,*::before,*::after{box-sizing:border-box;margin:0;padding:0;}
  body{background:var(--bg);color:var(--text);font-family:var(--font-mono);min-height:100vh;overflow-x:hidden;}
  body::before{content:'';position:fixed;inset:0;background-image:linear-gradient(rgba(0,229,255,0.03) 1px,transparent 1px),linear-gradient(90deg,rgba(0,229,255,0.03) 1px,transparent 1px);background-size:40px 40px;pointer-events:none;z-index:0;}
  .glow-orb{position:fixed;border-radius:50%;filter:blur(120px);pointer-events:none;z-index:0;}
  .glow-orb.a{width:500px;height:500px;top:-100px;left:-100px;background:rgba(0,229,255,0.07);}
  .glow-orb.b{width:400px;height:400px;bottom:-80px;right:-80px;background:rgba(255,61,107,0.06);}
  .wrapper{position:relative;z-index:1;max-width:820px;margin:0 auto;padding:48px 24px 80px;}
  header{display:flex;align-items:center;gap:16px;margin-bottom:48px;animation:fadeDown .6s ease both;}
  .logo-icon{width:52px;height:52px;background:linear-gradient(135deg,var(--accent),#0077ff);border-radius:14px;display:flex;align-items:center;justify-content:center;font-size:26px;box-shadow:0 0 24px rgba(0,229,255,0.3);flex-shrink:0;}
  .logo-text h1{font-family:var(--font-head);font-size:28px;font-weight:800;letter-spacing:-0.5px;line-height:1;}
  .logo-text span{font-size:12px;color:var(--muted);letter-spacing:2px;text-transform:uppercase;}
  .badge{margin-left:auto;background:rgba(0,229,255,0.1);border:1px solid rgba(0,229,255,0.2);color:var(--accent);font-size:11px;letter-spacing:1.5px;text-transform:uppercase;padding:5px 12px;border-radius:6px;}
  .card{background:var(--card);border:1px solid var(--border);border-radius:20px;padding:32px;margin-bottom:20px;animation:fadeUp .6s ease both;}
  .card:nth-child(2){animation-delay:.1s;}.card:nth-child(3){animation-delay:.2s;}
  .card-label{font-size:10px;letter-spacing:3px;text-transform:uppercase;color:var(--muted);margin-bottom:14px;}
  textarea{width:100%;background:var(--surface);border:1px solid var(--border);border-radius:12px;color:var(--text);font-family:var(--font-mono);font-size:14px;line-height:1.7;padding:16px 18px;resize:vertical;min-height:140px;transition:border-color .2s,box-shadow .2s;outline:none;}
  textarea:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(0,229,255,0.1);}
  textarea::placeholder{color:var(--muted);}
  .actions{display:flex;gap:12px;margin-top:16px;flex-wrap:wrap;}
  .btn{display:inline-flex;align-items:center;gap:8px;font-family:var(--font-head);font-weight:600;font-size:14px;padding:12px 24px;border-radius:10px;border:none;cursor:pointer;transition:transform .15s,box-shadow .2s,opacity .2s;letter-spacing:.3px;}
  .btn:hover{transform:translateY(-2px);}.btn:active{transform:translateY(0);}.btn:disabled{opacity:.45;cursor:not-allowed;transform:none;}
  .btn-primary{background:linear-gradient(135deg,var(--accent),#0077ff);color:#000;box-shadow:0 4px 20px rgba(0,229,255,0.25);}
  .btn-primary:hover{box-shadow:0 6px 28px rgba(0,229,255,0.4);}
  .btn-ghost{background:transparent;color:var(--muted);border:1px solid var(--border);}
  .btn-ghost:hover{color:var(--text);border-color:var(--muted);}
  #result-card{display:none;animation:fadeUp .4s ease both;}
  .verdict{display:flex;align-items:center;gap:20px;flex-wrap:wrap;}
  .verdict-icon{font-size:52px;line-height:1;animation:pop .4s cubic-bezier(.175,.885,.32,1.275) both;}
  .verdict-info h2{font-family:var(--font-head);font-size:32px;font-weight:800;letter-spacing:-1px;line-height:1;}
  .verdict-info .sub{font-size:12px;letter-spacing:2px;text-transform:uppercase;color:var(--muted);margin-top:4px;}
  .verdict-info h2.spam-label{color:var(--spam-clr);}.verdict-info h2.ham-label{color:var(--ham-clr);}
  .prob-section{margin-top:24px;}
  .prob-header{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);margin-bottom:8px;}
  .prob-val{color:var(--text);font-weight:500;}
  .bar-track{background:var(--surface);border-radius:99px;height:8px;overflow:hidden;border:1px solid var(--border);}
  .bar-fill{height:100%;border-radius:99px;transition:width 1s cubic-bezier(.4,0,.2,1);width:0;}
  .bar-fill.spam{background:linear-gradient(90deg,#ff3d6b,#ff8c42);}.bar-fill.ham{background:linear-gradient(90deg,#00e5a0,#00b4d8);}
  .stats-row{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:20px;}
  .stat-box{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 16px;}
  .stat-box .s-label{font-size:10px;letter-spacing:2px;text-transform:uppercase;color:var(--muted);margin-bottom:4px;}
  .stat-box .s-val{font-family:var(--font-head);font-size:20px;font-weight:700;}
  .batch-results{margin-top:16px;}
  .batch-item{display:flex;align-items:center;gap:12px;padding:12px 14px;border-radius:10px;border:1px solid var(--border);margin-bottom:8px;background:var(--surface);animation:fadeUp .3s ease both;font-size:13px;}
  .batch-dot{width:10px;height:10px;border-radius:50%;flex-shrink:0;}
  .batch-dot.spam{background:var(--spam-clr);box-shadow:0 0 8px var(--spam-clr);}.batch-dot.ham{background:var(--ham-clr);box-shadow:0 0 8px var(--ham-clr);}
  .batch-text{flex:1;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
  .batch-pill{font-size:10px;font-family:var(--font-head);font-weight:700;padding:3px 10px;border-radius:6px;letter-spacing:1px;text-transform:uppercase;flex-shrink:0;}
  .batch-pill.spam{background:rgba(255,61,107,0.15);color:var(--spam-clr);}.batch-pill.ham{background:rgba(0,229,160,0.12);color:var(--ham-clr);}
  .batch-prob{font-size:12px;color:var(--muted);flex-shrink:0;}
  .error-msg{background:rgba(255,61,107,0.1);border:1px solid rgba(255,61,107,0.3);color:var(--spam-clr);border-radius:10px;padding:12px 16px;font-size:13px;margin-top:12px;display:none;}
  .spinner{width:18px;height:18px;border:2px solid rgba(0,0,0,0.3);border-top-color:#000;border-radius:50%;animation:spin .7s linear infinite;display:none;}
  footer{text-align:center;color:var(--muted);font-size:12px;margin-top:40px;letter-spacing:.5px;animation:fadeUp .6s .3s ease both;}
  footer a{color:var(--accent);text-decoration:none;}
  @keyframes fadeDown{from{opacity:0;transform:translateY(-20px)}to{opacity:1;transform:none}}
  @keyframes fadeUp{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:none}}
  @keyframes spin{to{transform:rotate(360deg)}}
  @keyframes pop{from{opacity:0;transform:scale(.5)}to{opacity:1;transform:scale(1)}}
  @media(max-width:500px){.stats-row{grid-template-columns:1fr 1fr}.logo-text h1{font-size:22px}}
</style>
</head>
<body>
<div class="glow-orb a"></div>
<div class="glow-orb b"></div>
<div class="wrapper">
  <header>
    <div class="logo-icon">&#x1F6E1;</div>
    <div class="logo-text">
      <h1>SpamShield</h1>
      <span>Email Spam Detector</span>
    </div>
    <div class="badge" id="model-badge">ML Ready</div>
  </header>

  <div class="card">
    <div class="card-label">&#x26A1; Single Email Analysis</div>
    <textarea id="email-input" placeholder="Paste your email text here&#10;&#10;e.g. WINNER!! You have been selected for a $1000 prize. Call now!"></textarea>
    <div class="actions">
      <button class="btn btn-primary" id="analyze-btn" onclick="analyze()">
        <span>Analyze</span><div class="spinner" id="spinner1"></div>
      </button>
      <button class="btn btn-ghost" onclick="loadSample('spam')">Try Spam Sample</button>
      <button class="btn btn-ghost" onclick="loadSample('ham')">Try Ham Sample</button>
      <button class="btn btn-ghost" onclick="clearAll()">Clear</button>
    </div>
    <div class="error-msg" id="single-error"></div>
  </div>

  <div class="card" id="result-card">
    <div class="card-label">&#x1F4CA; Analysis Result</div>
    <div class="verdict">
      <div class="verdict-icon" id="verdict-icon">&#x2014;</div>
      <div class="verdict-info">
        <h2 id="verdict-label">&#x2014;</h2>
        <div class="sub" id="verdict-sub">Awaiting analysis</div>
      </div>
    </div>
    <div class="prob-section">
      <div class="prob-header">
        <span>Spam Probability</span>
        <span class="prob-val" id="prob-text">0%</span>
      </div>
      <div class="bar-track"><div class="bar-fill" id="bar-fill"></div></div>
    </div>
    <div class="stats-row">
      <div class="stat-box"><div class="s-label">Verdict</div><div class="s-val" id="stat-verdict">&#x2014;</div></div>
      <div class="stat-box"><div class="s-label">Confidence</div><div class="s-val" id="stat-conf">&#x2014;</div></div>
      <div class="stat-box"><div class="s-label">Risk Level</div><div class="s-val" id="stat-risk">&#x2014;</div></div>
    </div>
  </div>

  <div class="card" style="animation-delay:.15s">
    <div class="card-label">&#x1F4CB; Batch Analysis &mdash; one email per line</div>
    <textarea id="batch-input" placeholder="Email 1 text here&#10;Email 2 text here&#10;Email 3 text here&#x2026;" style="min-height:110px;"></textarea>
    <div class="actions" style="margin-top:14px;">
      <button class="btn btn-primary" id="batch-btn" onclick="batchAnalyze()">
        <span>Analyze All</span><div class="spinner" id="spinner2"></div>
      </button>
      <button class="btn btn-ghost" onclick="loadBatchSample()">Load Samples</button>
    </div>
    <div class="error-msg" id="batch-error"></div>
    <div class="batch-results" id="batch-results"></div>
  </div>

  <footer>SpamShield &middot; Python + Scikit-learn + Flask &middot; <a href="/health" target="_blank">API Health</a></footer>
</div>

<script>
  const SAMPLES = {
    spam: [
      "WINNER!! You have been selected for a cash prize of $5,000! Call 09876543210 NOW to claim your reward.",
      "Congratulations! Your mobile number has won our weekly lottery. Reply WIN to 80085 to claim.",
      "FREE entry! Win 2 tickets to the FA Cup Final. Text CUP to 87121. Std rates apply.",
    ],
    ham: [
      "Hey, are we still on for lunch tomorrow at 1 PM? Let me know if the time works.",
      "Please find attached the quarterly report. Let me know if you have any questions.",
      "Can you pick up some groceries on your way home? We need milk, eggs, and bread.",
    ],
  };
  function loadSample(t){document.getElementById('email-input').value=SAMPLES[t][Math.floor(Math.random()*3)];}
  function loadBatchSample(){document.getElementById('batch-input').value=[...SAMPLES.spam.slice(0,2),...SAMPLES.ham.slice(0,2)].join('\\n');}
  function clearAll(){document.getElementById('email-input').value='';document.getElementById('result-card').style.display='none';}
  function setLoading(b,s,v){
    var btn=document.getElementById(b),sp=document.getElementById(s);
    btn.disabled=v;sp.style.display=v?'block':'none';
    btn.querySelector('span').textContent=v?'Analyzing\u2026':(b==='analyze-btn'?'Analyze':'Analyze All');
  }
  function showError(id,msg){var e=document.getElementById(id);e.textContent='\\u26a0 '+msg;e.style.display='block';}
  function clearError(id){document.getElementById(id).style.display='none';}
  async function analyze(){
    var text=document.getElementById('email-input').value.trim();
    clearError('single-error');
    if(!text){showError('single-error','Please enter email text first.');return;}
    setLoading('analyze-btn','spinner1',true);
    try{
      var res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:text})});
      var data=await res.json();
      if(!res.ok)throw new Error(data.error||'Server error');
      showResult(data);
    }catch(e){showError('single-error',e.message||'Cannot reach API.');}
    finally{setLoading('analyze-btn','spinner1',false);}
  }
  function showResult(data){
    var isSpam=data.label==='spam',prob=Math.round(data.spam_probability*100),conf=isSpam?prob:(100-prob);
    var risk=prob>=80?'HIGH':prob>=40?'MEDIUM':'LOW',riskClr=prob>=80?'#ff3d6b':prob>=40?'#ff8c42':'#00e5a0';
    document.getElementById('verdict-icon').textContent=isSpam?'\\uD83D\\uDEA8':'\\u2705';
    var lbl=document.getElementById('verdict-label');
    lbl.className=isSpam?'spam-label':'ham-label';lbl.textContent=isSpam?'SPAM':'NOT SPAM';
    document.getElementById('verdict-sub').textContent=isSpam?'This email appears to be spam.':'This email looks legitimate.';
    document.getElementById('prob-text').textContent=prob+'%';
    var fill=document.getElementById('bar-fill');fill.className='bar-fill '+data.label;
    setTimeout(function(){fill.style.width=prob+'%';},50);
    document.getElementById('stat-verdict').textContent=isSpam?'Spam':'Ham';
    document.getElementById('stat-conf').textContent=conf+'%';
    var sr=document.getElementById('stat-risk');sr.textContent=risk;sr.style.color=riskClr;
    var rc=document.getElementById('result-card');rc.style.display='block';rc.scrollIntoView({behavior:'smooth',block:'nearest'});
  }
  async function batchAnalyze(){
    var raw=document.getElementById('batch-input').value.trim();
    clearError('batch-error');document.getElementById('batch-results').innerHTML='';
    if(!raw){showError('batch-error','Please enter at least one email per line.');return;}
    var emails=raw.split('\\n').map(function(l){return l.trim();}).filter(Boolean);
    if(!emails.length){showError('batch-error','No valid lines found.');return;}
    setLoading('batch-btn','spinner2',true);
    try{
      var res=await fetch('/batch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({emails:emails})});
      var data=await res.json();
      if(!res.ok)throw new Error(data.error||'Server error');
      var container=document.getElementById('batch-results'),spamCount=0;
      data.results.forEach(function(r,i){
        if(r.label==='spam')spamCount++;
        var prob=r.spam_probability!==null?Math.round(r.spam_probability*100):0;
        var div=document.createElement('div');div.className='batch-item';div.style.animationDelay=(i*0.05)+'s';
        var txt=emails[i].substring(0,90)+(emails[i].length>90?'\\u2026':'');
        div.innerHTML='<div class="batch-dot '+r.label+'"></div><div class="batch-text">'+txt+'</div><div class="batch-prob">'+prob+'%</div><div class="batch-pill '+r.label+'">'+r.label+'</div>';
        container.appendChild(div);
      });
      var summary=document.createElement('div');
      summary.style.cssText='padding:10px 0;font-size:12px;color:var(--muted);letter-spacing:.5px;';
      summary.textContent='\\u2713 '+data.count+' emails analyzed \\u00b7 '+spamCount+' spam \\u00b7 '+(data.count-spamCount)+' ham';
      container.appendChild(summary);
    }catch(e){showError('batch-error',e.message||'Cannot reach API.');}
    finally{setLoading('batch-btn','spinner2',false);}
  }
  window.addEventListener('DOMContentLoaded',async function(){
    try{
      var r=await fetch('/health');
      if(r.ok){
        var b=document.getElementById('model-badge');
        b.textContent='\\u25cf API Online';b.style.color='#00e5a0';
        b.style.borderColor='rgba(0,229,160,0.3)';b.style.background='rgba(0,229,160,0.08)';
      }
    }catch(e){}
  });
  document.addEventListener('keydown',function(e){if(e.ctrlKey&&e.key==='Enter')analyze();});
</script>
</body>
</html>"""


# ── lazy-load predict from spam_classifier ──────────────────────────────────
def _get_predict():
    if not hasattr(_get_predict, "_fn"):
        from spam_classifier import predict
        _get_predict._fn = predict
    return _get_predict._fn


# ── Web UI ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return Response(HTML_PAGE, mimetype="text/html")


# ── API ──────────────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    model_exists = os.path.exists(MODEL_PATH)
    return jsonify({
        "status": "ok",
        "model_loaded": model_exists,
        "model_path": MODEL_PATH,
    }), 200


@app.route("/predict", methods=["POST"])
def predict_single():
    data = request.get_json(force=True, silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Provide JSON with a 'text' field."}), 400
    text = str(data["text"]).strip()
    if not text:
        return jsonify({"error": "'text' is empty."}), 400
    try:
        result = _get_predict()(text, model_path=MODEL_PATH)
        result["text_snippet"] = text[:120]
        return jsonify(result), 200
    except FileNotFoundError:
        return jsonify({"error": "Model not found. Run: python spam_classifier.py"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/batch", methods=["POST"])
def predict_batch():
    data = request.get_json(force=True, silent=True)
    if not data or "emails" not in data or not isinstance(data["emails"], list):
        return jsonify({"error": "Provide JSON with an 'emails' list."}), 400
    emails = data["emails"][:100]
    try:
        _predict = _get_predict()
        results = []
        for email in emails:
            t = str(email).strip()
            if t:
                r = _predict(t, model_path=MODEL_PATH)
                r["text_snippet"] = t[:80]
                results.append(r)
            else:
                results.append({"label": "unknown", "spam_probability": None})
        return jsonify({"count": len(results), "results": results}), 200
    except FileNotFoundError:
        return jsonify({"error": "Model not found. Run: python spam_classifier.py"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Auto-open browser ─────────────────────────────────────────────────────────
def open_browser():
    webbrowser.open("http://localhost:5000")


if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print("⚠️  Model not found. Training now...\n")
        from spam_classifier import load_data, explore_data, train_and_evaluate, save_best_model
        df = load_data()
        explore_data(df)
        results, _, _ = train_and_evaluate(df)
        save_best_model(results)
        print()

    port = int(os.getenv("PORT", 5000))
    print("=" * 50)
    print("  🛡  SpamShield is running!")
    print(f"  🌐  Open → http://localhost:{port}")
    print("  Press Ctrl+C to stop")
    print("=" * 50)

    threading.Timer(1.0, open_browser).start()
    app.run(host="0.0.0.0", port=port, debug=False)
