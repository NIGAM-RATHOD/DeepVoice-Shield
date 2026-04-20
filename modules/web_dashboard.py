"""
web_dashboard.py — Flask + SocketIO Real-time Web Dashboard
DeepVoice Shield | Professional AI Voice Deepfake Detector
"""

import threading
import time
import os
from flask import Flask, render_template_string, jsonify, request
from flask_socketio import SocketIO, emit
from flask_cors import CORS

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET", "deepvoice-shield-secret")
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# Global reference set by DeepVoiceSystem
_system = None


def set_system(system):
    global _system
    _system = system


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>DeepVoice Shield — Live Dashboard</title>
<script src="https://cdn.socket.io/4.7.2/socket.io.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
*{margin:0;padding:0;box-sizing:border-box}
:root{
  --bg:#080c14;--surface:#0f1623;--surface2:#161e2e;--border:#1e2d45;
  --green:#22c55e;--lime:#84cc16;--amber:#f59e0b;--red:#ef4444;--purple:#7c3aed;
  --text:#e2e8f0;--muted:#64748b;--accent:#3b82f6;
}
body{background:var(--bg);color:var(--text);font-family:'Inter',sans-serif;min-height:100vh;overflow-x:hidden}
/* Header */
header{display:flex;align-items:center;justify-content:space-between;padding:16px 32px;
  background:var(--surface);border-bottom:1px solid var(--border);position:sticky;top:0;z-index:100}
.logo{display:flex;align-items:center;gap:12px}
.logo-icon{width:36px;height:36px;background:linear-gradient(135deg,#3b82f6,#7c3aed);border-radius:10px;
  display:flex;align-items:center;justify-content:center;font-size:18px}
.logo-text{font-size:18px;font-weight:700;background:linear-gradient(90deg,#3b82f6,#7c3aed);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.header-status{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--muted)}
.pulse{width:8px;height:8px;border-radius:50%;background:var(--green);animation:pulse 1.5s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(1.4)}}
/* Main grid */
.grid{display:grid;grid-template-columns:1fr 340px;grid-template-rows:auto auto;gap:20px;padding:24px 32px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:20px}
.card-title{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.1em;color:var(--muted);margin-bottom:16px}
/* Threat meter */
.meter-card{grid-row:1;display:flex;flex-direction:column;align-items:center;gap:16px}
.confidence-ring{position:relative;width:160px;height:160px}
.confidence-ring svg{transform:rotate(-90deg)}
.ring-bg{fill:none;stroke:var(--surface2);stroke-width:12}
.ring-fill{fill:none;stroke-width:12;stroke-linecap:round;
  stroke-dasharray:440;transition:stroke-dashoffset 0.6s ease,stroke 0.4s}
.ring-label{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center}
.ring-pct{font-size:28px;font-weight:700;font-family:'JetBrains Mono',monospace}
.ring-sub{font-size:11px;color:var(--muted)}
.threat-badge{padding:6px 20px;border-radius:99px;font-size:13px;font-weight:700;
  letter-spacing:.05em;transition:all .4s}
/* Stats row */
.stats-row{display:flex;gap:12px;width:100%}
.stat{flex:1;background:var(--surface2);border-radius:12px;padding:12px 16px}
.stat-val{font-size:22px;font-weight:700;font-family:'JetBrains Mono',monospace}
.stat-label{font-size:11px;color:var(--muted);margin-top:2px}
/* Chart */
.chart-card{grid-column:1;grid-row:2}
canvas{max-height:200px}
/* Transcript */
.transcript-card{grid-column:2;grid-row:1/3;display:flex;flex-direction:column}
.transcript-box{flex:1;background:var(--surface2);border-radius:12px;padding:14px;
  font-size:13px;line-height:1.7;overflow-y:auto;max-height:300px;font-family:'Inter',sans-serif}
.flag-item{background:rgba(239,68,68,.12);border-left:3px solid var(--red);
  padding:8px 12px;border-radius:0 8px 8px 0;margin-top:8px;font-size:12px;color:#fca5a5}
.claude-box{margin-top:16px}
.breakdown{display:flex;flex-direction:column;gap:8px;margin-top:12px}
.bk-row{display:flex;align-items:center;gap:10px;font-size:12px}
.bk-bar-wrap{flex:1;background:var(--surface2);border-radius:4px;height:6px;overflow:hidden}
.bk-bar{height:6px;border-radius:4px;transition:width .5s;background:var(--accent)}
.bk-label{width:110px;color:var(--muted)}
.bk-val{width:40px;text-align:right;font-family:'JetBrains Mono',monospace}
/* Footer */
footer{padding:16px 32px;border-top:1px solid var(--border);text-align:center;
  font-size:12px;color:var(--muted)}
/* Alert toast */
.toast{position:fixed;top:80px;right:20px;max-width:340px;background:#7c3aed;
  border:1px solid #a78bfa;border-radius:12px;padding:16px 20px;z-index:999;
  display:none;animation:slideIn .3s ease}
@keyframes slideIn{from{transform:translateX(100%)}to{transform:translateX(0)}}
.toast h4{font-size:14px;font-weight:700;margin-bottom:4px}
.toast p{font-size:12px;opacity:.8}
</style>
</head>
<body>
<header>
  <div class="logo">
    <div class="logo-icon">🛡️</div>
    <span class="logo-text">DeepVoice Shield</span>
  </div>
  <div class="header-status">
    <div class="pulse" id="statusDot"></div>
    <span id="statusText">Connecting...</span>
    &nbsp;|&nbsp; Session: <span id="sessionId" style="font-family:'JetBrains Mono',monospace;font-size:12px">—</span>
    &nbsp;|&nbsp; Elapsed: <span id="elapsed">0s</span>
  </div>
</header>

<div class="grid">
  <!-- Threat Meter Card -->
  <div class="card meter-card">
    <div class="card-title">Acoustic Confidence</div>
    <div class="confidence-ring">
      <svg width="160" height="160" viewBox="0 0 160 160">
        <circle class="ring-bg" cx="80" cy="80" r="70"/>
        <circle class="ring-fill" id="ringFill" cx="80" cy="80" r="70" stroke="#22c55e" stroke-dashoffset="110"/>
      </svg>
      <div class="ring-label">
        <div class="ring-pct" id="confPct">100%</div>
        <div class="ring-sub">Human</div>
      </div>
    </div>
    <div class="threat-badge" id="threatBadge" style="background:#22c55e22;color:#22c55e">✅ CLEAR</div>
    <div class="stats-row">
      <div class="stat">
        <div class="stat-val" id="minConf">100</div>
        <div class="stat-label">Min %</div>
      </div>
      <div class="stat">
        <div class="stat-val" id="avgConf">100</div>
        <div class="stat-label">Avg %</div>
      </div>
      <div class="stat">
        <div class="stat-val" id="alertCount">0</div>
        <div class="stat-label">Alerts</div>
      </div>
    </div>
    <!-- Model Breakdown -->
    <div style="width:100%;margin-top:8px">
      <div class="card-title">Model Breakdown</div>
      <div class="breakdown">
        <div class="bk-row"><span class="bk-label">Random Forest</span>
          <div class="bk-bar-wrap"><div class="bk-bar" id="bkRF" style="width:100%"></div></div>
          <span class="bk-val" id="bkRFv">—</span></div>
        <div class="bk-row"><span class="bk-label">Gradient Boost</span>
          <div class="bk-bar-wrap"><div class="bk-bar" id="bkGBT" style="width:100%"></div></div>
          <span class="bk-val" id="bkGBTv">—</span></div>
        <div class="bk-row"><span class="bk-label">SVM (RBF)</span>
          <div class="bk-bar-wrap"><div class="bk-bar" id="bkSVM" style="width:100%"></div></div>
          <span class="bk-val" id="bkSVMv">—</span></div>
      </div>
    </div>
  </div>

  <!-- Confidence Chart -->
  <div class="card chart-card">
    <div class="card-title">Confidence Timeline</div>
    <canvas id="confChart"></canvas>
  </div>

  <!-- Transcript + Claude -->
  <div class="card transcript-card">
    <div class="card-title">Live Transcript</div>
    <div class="transcript-box" id="transcript">Waiting for speech...</div>
    <div class="claude-box">
      <div class="card-title" style="margin-top:16px">🤖 Claude Analysis</div>
      <div id="claudeSummary" style="font-size:12px;color:var(--muted);line-height:1.6">
        Analysis will appear every 30 seconds...
      </div>
      <div id="flagsList"></div>
    </div>
  </div>
</div>

<div class="toast" id="alertToast">
  <h4>🚨 DeepVoice Alert</h4>
  <p id="alertMsg">Possible AI voice detected. Do not share personal information.</p>
</div>

<footer>DeepVoice Shield v2.0 — For use only on calls you are a party to. ⚠️ Legal Use Only.</footer>

<script>
const socket = io();
let chart;
let alerted = false;

const THREAT_STYLES = {
  CLEAR:    {bg:'#22c55e22', color:'#22c55e', icon:'✅'},
  LOW:      {bg:'#84cc1622', color:'#84cc16', icon:'🟡'},
  MEDIUM:   {bg:'#f59e0b22', color:'#f59e0b', icon:'⚠️'},
  HIGH:     {bg:'#ef444422', color:'#ef4444', icon:'🔴'},
  CRITICAL: {bg:'#7c3aed22', color:'#7c3aed', icon:'🚨'},
};

function initChart(){
  const ctx = document.getElementById('confChart').getContext('2d');
  chart = new Chart(ctx,{
    type:'line',
    data:{labels:[],datasets:[{
      label:'Human Confidence %',
      data:[],
      borderColor:'#3b82f6',
      backgroundColor:'rgba(59,130,246,.08)',
      borderWidth:2,
      pointRadius:0,
      fill:true,
      tension:0.4
    }]},
    options:{
      responsive:true,maintainAspectRatio:true,
      animation:{duration:400},
      scales:{
        y:{min:0,max:100,grid:{color:'#1e2d45'},ticks:{color:'#64748b',stepSize:20}},
        x:{display:false}
      },
      plugins:{legend:{display:false},tooltip:{callbacks:{label:v=>`${v.parsed.y.toFixed(1)}% Human`}}}
    }
  });
}

function updateRing(pct){
  const circumference = 440;
  const offset = circumference - (pct/100)*circumference;
  document.getElementById('ringFill').style.strokeDashoffset = offset;
  document.getElementById('confPct').textContent = pct.toFixed(1)+'%';
}

function updateThreat(level){
  const s = THREAT_STYLES[level]||THREAT_STYLES.CLEAR;
  const badge = document.getElementById('threatBadge');
  badge.textContent = `${s.icon} ${level}`;
  badge.style.background = s.bg;
  badge.style.color = s.color;
  const ring = document.getElementById('ringFill');
  ring.style.stroke = s.color;
}

function showToast(msg){
  const t = document.getElementById('alertToast');
  document.getElementById('alertMsg').textContent = msg;
  t.style.display = 'block';
  setTimeout(()=>t.style.display='none', 6000);
}

socket.on('connect', ()=>{
  document.getElementById('statusDot').style.background='#22c55e';
  document.getElementById('statusText').textContent='Live';
});
socket.on('disconnect', ()=>{
  document.getElementById('statusDot').style.background='#ef4444';
  document.getElementById('statusText').textContent='Disconnected';
});

socket.on('state_update', d=>{
  document.getElementById('sessionId').textContent = (d.session_id||'').replace('session_','');
  document.getElementById('elapsed').textContent = Math.floor(d.elapsed||0)+'s';
  document.getElementById('minConf').textContent = (d.min_confidence||0).toFixed(0);
  document.getElementById('avgConf').textContent = (d.avg_confidence||0).toFixed(0);
  document.getElementById('alertCount').textContent = d.alert_count||0;

  const conf = d.confidence||100;
  updateRing(conf);
  updateThreat(d.threat_level||'CLEAR');

  // Transcript
  if(d.transcript_preview){
    document.getElementById('transcript').textContent = d.transcript_preview;
  }

  // Chart
  if(d.confidence_series && chart){
    const labels = d.confidence_series.map((_,i)=>i);
    chart.data.labels = labels;
    chart.data.datasets[0].data = d.confidence_series;
    chart.update('none');
  }

  // Model breakdown
  const bd = d.claude?.breakdown||{};
  function setBk(id,bv,val){
    const v = val!=null?val:null;
    document.getElementById(id).style.width=(v!=null?v:100)+'%';
    document.getElementById(bv).textContent=v!=null?v.toFixed(1)+'%':'—';
  }
  if(d.breakdown){
    setBk('bkRF','bkRFv',d.breakdown.random_forest);
    setBk('bkGBT','bkGBTv',d.breakdown.gradient_boost);
    setBk('bkSVM','bkSVMv',d.breakdown.svm);
  }

  // Claude analysis
  if(d.claude && d.claude.summary){
    document.getElementById('claudeSummary').textContent = d.claude.summary;
    const flags = d.claude.red_flags||[];
    const urgency = d.claude.urgency_indicators||[];
    const all = [...flags,...urgency];
    const fl = document.getElementById('flagsList');
    fl.innerHTML = all.map(f=>`<div class="flag-item">⚑ ${f}</div>`).join('');
  }

  // Alert toast
  if(conf < 60 && !alerted){
    alerted = true;
    showToast('Human confidence below 60%. Possible AI deepfake detected. Do NOT share personal information.');
  } else if(conf >= 65){
    alerted = false;
  }
});

initChart();
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML_PAGE)


@app.route("/api/state")
def api_state():
    if _system:
        return jsonify(_system.session.get_dashboard_state())
    return jsonify({"error": "system not ready"}), 503


@app.route("/api/report", methods=["POST"])
def api_save_report():
    if _system:
        path = _system.session.save_report()
        return jsonify({"saved": path})
    return jsonify({"error": "system not ready"}), 503


def push_state_loop(system, interval=2.0):
    """Background thread pushing state to all connected clients."""
    while getattr(system, "running", False):
        try:
            state = system.session.get_dashboard_state()
            # Inject latest acoustic breakdown
            if system.latest_breakdown:
                state["breakdown"] = system.latest_breakdown
            socketio.emit("state_update", state)
        except Exception as e:
            print(f"[WebDashboard] Push error: {e}")
        time.sleep(interval)


def run_server(system, host="127.0.0.1", port=5050):
    """Launch Flask-SocketIO server in a daemon thread."""
    set_system(system)
    t = threading.Thread(
        target=lambda: socketio.run(app, host=host, port=port, log_output=False),
        daemon=True,
    )
    t.start()

    push_t = threading.Thread(target=push_state_loop, args=(system,), daemon=True)
    push_t.start()

    print(f"[WebDashboard] ✓ Live dashboard → http://{host}:{port}")
    return t
