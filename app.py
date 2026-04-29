from flask import Flask, request, jsonify, render_template_string
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# ─── LOAD MODEL ────────────────────────────────────
print("[+] Loading model...")
with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("label_encoder.pkl", "rb") as f:
    le_label = pickle.load(f)
with open("feature_encoders.pkl", "rb") as f:
    le_dict = pickle.load(f)
with open("feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)
print("[+] Model loaded!")

# ─── HTML UI ───────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html>
<head>
<title>AI Intrusion Detection System</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #0a0e0f; color: #cde8e0; min-height: 100vh; }
  .header { background: #111518; border-bottom: 1px solid #1e2729; padding: 16px 32px; display: flex; align-items: center; gap: 12px; }
  .logo { font-size: 20px; font-weight: 700; color: #00ff88; letter-spacing: 2px; }
  .badge { background: #00ff8822; border: 1px solid #00ff88; color: #00ff88; font-size: 11px; padding: 3px 10px; border-radius: 4px; margin-left: auto; }
  .container { max-width: 900px; margin: 32px auto; padding: 0 24px; }
  .card { background: #111518; border: 1px solid #1e2729; border-radius: 10px; margin-bottom: 20px; overflow: hidden; }
  .card-header { padding: 14px 20px; border-bottom: 1px solid #1e2729; font-size: 13px; color: #6a8a80; text-transform: uppercase; letter-spacing: 1px; }
  .card-body { padding: 20px; }
  .form-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
  label { font-size: 12px; color: #6a8a80; display: block; margin-bottom: 5px; }
  input, select { width: 100%; background: #161c1e; border: 1px solid #1e2729; color: #cde8e0; border-radius: 5px; padding: 8px 12px; font-size: 13px; font-family: inherit; }
  input:focus, select:focus { outline: none; border-color: #00ff88; }
  .btn { background: #00ff88; color: #000; border: none; border-radius: 5px; padding: 11px 28px; font-size: 14px; font-weight: 700; cursor: pointer; font-family: inherit; margin-top: 16px; }
  .btn:hover { background: #00dd77; }
  .btn-upload { background: #1a73e8; color: white; border: none; border-radius: 5px; padding: 11px 24px; font-size: 14px; cursor: pointer; font-family: inherit; }
  .result { margin-top: 16px; padding: 16px; border-radius: 8px; display: none; }
  .result.attack { background: #ff444422; border: 1px solid #ff4444; }
  .result.normal { background: #00ff8822; border: 1px solid #00ff88; }
  .result-title { font-size: 20px; font-weight: 700; margin-bottom: 8px; }
  .result.attack .result-title { color: #ff4444; }
  .result.normal .result-title { color: #00ff88; }
  .conf { font-size: 13px; color: #6a8a80; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { text-align: left; padding: 10px 12px; border-bottom: 1px solid #1e2729; color: #6a8a80; font-weight: 600; }
  td { padding: 10px 12px; border-bottom: 1px solid #1e2729; }
  .tag-attack { color: #ff4444; font-weight: 700; }
  .tag-normal { color: #00ff88; font-weight: 700; }
  .upload-area { border: 2px dashed #1e2729; border-radius: 8px; padding: 24px; text-align: center; cursor: pointer; transition: .2s; }
  .upload-area:hover { border-color: #00ff88; }
</style>
</head>
<body>
<div class="header">
  <div class="logo">&#9671; NETGUARD-AI IDS</div>
  <div class="badge">&#9679; LIVE</div>
</div>
<div class="container">

  <!-- Manual Input -->
  <div class="card">
    <div class="card-header">&#9654; Manual Packet Analysis</div>
    <div class="card-body">
      <div class="form-grid">
        <div><label>Protocol</label>
          <select id="protocol_type"><option>tcp</option><option>udp</option><option>icmp</option></select></div>
        <div><label>Service</label>
          <select id="service"><option>http</option><option>ftp</option><option>ssh</option><option>smtp</option><option>dns</option><option>telnet</option></select></div>
        <div><label>Flag</label>
          <select id="flag"><option>SF</option><option>S0</option><option>REJ</option><option>RSTO</option><option>SH</option></select></div>
        <div><label>Duration (s)</label><input type="number" id="duration" value="0"></div>
        <div><label>Src Bytes</label><input type="number" id="src_bytes" value="491"></div>
        <div><label>Dst Bytes</label><input type="number" id="dst_bytes" value="0"></div>
        <div><label>Count</label><input type="number" id="count" value="2"></div>
        <div><label>Srv Count</label><input type="number" id="srv_count" value="2"></div>
        <div><label>Logged In</label><select id="logged_in"><option value="1">Yes</option><option value="0">No</option></select></div>
      </div>
      <button class="btn" onclick="predict()">&#9654; Analyze Packet</button>
      <div class="result" id="result">
        <div class="result-title" id="result-title"></div>
        <div class="conf" id="result-conf"></div>
      </div>
    </div>
  </div>

  <!-- CSV Upload -->
  <div class="card">
    <div class="card-header">&#128196; Bulk CSV Analysis</div>
    <div class="card-body">
      <div class="upload-area" onclick="document.getElementById('csvfile').click()">
        <div style="font-size:32px">&#128196;</div>
        <div style="margin-top:8px">Click to upload CSV file</div>
        <div style="font-size:12px;color:#6a8a80;margin-top:4px">NSL-KDD format with 41 features</div>
        <input type="file" id="csvfile" accept=".csv,.txt" style="display:none" onchange="uploadCSV()">
      </div>
      <div id="csv-results" style="margin-top:16px"></div>
    </div>
  </div>

</div>

<script>
async function predict() {
  const data = {
    duration: parseInt(document.getElementById('duration').value)||0,
    protocol_type: document.getElementById('protocol_type').value,
    service: document.getElementById('service').value,
    flag: document.getElementById('flag').value,
    src_bytes: parseInt(document.getElementById('src_bytes').value)||0,
    dst_bytes: parseInt(document.getElementById('dst_bytes').value)||0,
    count: parseInt(document.getElementById('count').value)||0,
    srv_count: parseInt(document.getElementById('srv_count').value)||0,
    logged_in: parseInt(document.getElementById('logged_in').value)||0,
  };
  const res = await fetch('/predict', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const json = await res.json();
  const box = document.getElementById('result');
  box.style.display = 'block';
  box.className = 'result ' + (json.prediction==='attack'?'attack':'normal');
  document.getElementById('result-title').innerHTML = json.prediction==='attack' ? '&#9888; ATTACK DETECTED' : '&#10003; NORMAL TRAFFIC';
  document.getElementById('result-conf').textContent = 'Confidence: ' + json.confidence + '%';
}

async function uploadCSV() {
  const file = document.getElementById('csvfile').files[0];
  if (!file) return;
  const form = new FormData();
  form.append('file', file);
  document.getElementById('csv-results').innerHTML = '<p style="color:#6a8a80">Analyzing...</p>';
  const res = await fetch('/predict_csv', {method:'POST',body:form});
  const json = await res.json();
  if (json.error) { document.getElementById('csv-results').innerHTML = '<p style="color:#ff4444">'+json.error+'</p>'; return; }
  let html = '<table><tr><th>#</th><th>Prediction</th><th>Confidence</th></tr>';
  json.results.forEach((r,i) => {
    html += `<tr><td>${i+1}</td><td class="tag-${r.prediction}">${r.prediction.toUpperCase()}</td><td>${r.confidence}%</td></tr>`;
  });
  html += '</table>';
  document.getElementById('csv-results').innerHTML = html;
}
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        row = {col: 0 for col in feature_names}
        for key, val in data.items():
            if key in le_dict:
                try:
                    val = le_dict[key].transform([str(val)])[0]
                except:
                    val = 0
            if key in row:
                row[key] = val
        X = pd.DataFrame([row])[feature_names]
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        label = le_label.inverse_transform([pred])[0]
        conf = round(max(proba) * 100, 1)
        return jsonify({"prediction": label, "confidence": conf})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict_csv", methods=["POST"])
def predict_csv():
    try:
        file = request.files["file"]
        df = pd.read_csv(file, header=None)
        results = []
        for _, row_data in df.iterrows():
            row = {col: 0 for col in feature_names}
            for i, col in enumerate(feature_names):
                if i < len(row_data):
                    val = row_data.iloc[i]
                    if col in le_dict:
                        try:
                            val = le_dict[col].transform([str(val)])[0]
                        except:
                            val = 0
                    row[col] = val
            X = pd.DataFrame([row])[feature_names]
            pred = model.predict(X)[0]
            proba = model.predict_proba(X)[0]
            label = le_label.inverse_transform([pred])[0]
            conf = round(max(proba) * 100, 1)
            results.append({"prediction": label, "confidence": conf})
        return jsonify({"results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
