from flask import Flask, render_template, request, jsonify
import os
import sqlite3
import numpy as np
import pandas as pd
import joblib
from datetime import datetime

app = Flask(__name__)

BASE_DIR   = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DB_PATH    = os.path.join(BASE_DIR, 'detections.db')

# The 15 NSL-KDD features, in the exact training order.
FEATURE_COLS = [
    'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'logged_in',
    'count', 'srv_count', 'serror_rate', 'rerror_rate', 'srv_rerror_rate',
    'same_srv_rate', 'diff_srv_rate', 'dst_host_srv_count', 'dst_host_serror_rate'
]
TEXT_COLS = ['protocol_type', 'service', 'flag']

# Binary classes for this project.
CLASS_NAMES = ['normal', 'anomaly']

CLASS_COLORS = {'normal': '#27ae60', 'anomaly': '#e74c3c'}
CLASS_DESCRIPTIONS = {
    'normal':  'No attack detected. This is legitimate network traffic.',
    'anomaly': 'Intrusion detected — this connection deviates from normal traffic patterns and is flagged as a possible attack.',
}

# ── Load deep-learning model + preprocessors on startup ───────────
# The trained Keras model is served via TFLite/LiteRT: same weights and
# architecture, but a tiny runtime that fits small instances (no full
# TensorFlow at serving time).
model = None          # the LiteRT interpreter
in_detail = None      # cached input tensor details
out_detail = None     # cached output tensor details
scaler = None
label_le = None
encoders = {}
needs_sequence = False
BEST_MODEL = '1D-CNN'
STRATEGY = 'SMOTE'

def _make_interpreter(path):
    # Prefer the lightweight LiteRT runtime; fall back to tflite-runtime, then
    # to full TensorFlow's bundled interpreter for local dev.
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter
    interp = Interpreter(model_path=path)
    interp.allocate_tensors()
    return interp

def load_artifacts():
    global model, scaler, label_le, encoders, needs_sequence, in_detail, out_detail
    model = _make_interpreter(os.path.join(MODELS_DIR, 'best_model.tflite'))
    in_detail = model.get_input_details()[0]
    out_detail = model.get_output_details()[0]
    scaler = joblib.load(os.path.join(MODELS_DIR, 'dl_scaler.pkl'))
    label_le = joblib.load(os.path.join(MODELS_DIR, 'label_encoder.pkl'))
    for col in TEXT_COLS:
        encoders[col] = joblib.load(os.path.join(MODELS_DIR, f'{col}_encoder.pkl'))
    # CNN/LSTM need 3-D input (samples, features, 1); MLP needs 2-D.
    input_shape = tuple(int(d) for d in in_detail['shape'])
    needs_sequence = len(input_shape) == 3
    print(f"Model loaded: {BEST_MODEL} | input_shape={input_shape} | sequence={needs_sequence}")

def model_predict_proba(x):
    """Run one inference through the LiteRT interpreter; returns P(anomaly)."""
    x = np.asarray(x, dtype=in_detail['dtype'])
    model.set_tensor(in_detail['index'], x)
    model.invoke()
    return float(model.get_tensor(out_detail['index']).ravel()[0])

try:
    load_artifacts()
except Exception as e:
    print(f"WARNING: could not load model artifacts: {e}")

# ── SQLite (same schema style as the original, fields adapted) ────
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            is_attack INTEGER NOT NULL,
            severity TEXT NOT NULL,
            proto TEXT,
            service TEXT,
            state TEXT
        )
    ''')
    conn.commit(); conn.close()

def log_detection(pred_name, confidence, is_attack, severity, proto, service, flag):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        'INSERT INTO detections (timestamp, prediction, confidence, is_attack, severity, proto, service, state) '
        'VALUES (?,?,?,?,?,?,?,?)',
        (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), pred_name, confidence,
         int(is_attack), severity, proto, service, flag))
    conn.commit(); conn.close()

init_db()

# ── Cache-busting for static assets ───────────────────────────────
@app.context_processor
def inject_static_version():
    def static_version(filename):
        path = os.path.join(BASE_DIR, 'static', filename)
        try:
            return int(os.path.getmtime(path))
        except OSError:
            return 0
    return dict(static_version=static_version)

def common_ctx(active):
    return dict(model_name=BEST_MODEL, strategy=STRATEGY,
                classes=CLASS_NAMES, features=FEATURE_COLS,
                text_cols=TEXT_COLS, active=active)

# Dropdown options pulled from the saved encoders.
def category_options():
    opts = {}
    for col in TEXT_COLS:
        opts[col] = list(encoders[col].classes_) if col in encoders else []
    return opts

# ── Pages ─────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('home.html', **common_ctx('home'))

@app.route('/detect')
def detect():
    return render_template('detect.html', **common_ctx('detect'),
                           options=category_options())

@app.route('/results')
def results():
    charts = []
    chart_defs = [
        ('01_class_distribution.png',   'Class Distribution (Normal vs Anomaly)'),
        ('02_correlation_heatmap.png',  'Feature Correlation Heatmap'),
        ('03_model_comparison.png',     'Deep Learning Model Comparison'),
        ('04_cnn_confusion.png',        'Confusion Matrix — 1D-CNN'),
        ('05_cnn_roc.png',              'ROC Curve — 1D-CNN'),
        ('06_training_curves.png',      'Training & Validation Curves'),
    ]
    img_dir = os.path.join(BASE_DIR, 'static', 'images')
    for fname, label in chart_defs:
        charts.append({'file': fname, 'label': label,
                       'exists': os.path.exists(os.path.join(img_dir, fname))})

    # Results from your notebook run.
    results_table = [
        {'strategy':'SMOTE', 'model':'1D-CNN',    'accuracy':'0.9819', 'f1_macro':'0.9805', 'f1_weighted':'0.9819', 'mcc':'0.9636', 'is_best':True},
        {'strategy':'SMOTE', 'model':'MLP (DNN)', 'accuracy':'0.9796', 'f1_macro':'0.9779', 'f1_weighted':'0.9796', 'mcc':'0.9588', 'is_best':False},
        {'strategy':'SMOTE', 'model':'LSTM',      'accuracy':'0.9744', 'f1_macro':'0.9724', 'f1_weighted':'0.9744', 'mcc':'0.9484', 'is_best':False},
    ]
    class_report = [
        {'cls':'normal',  'precision':'0.98', 'recall':'0.99', 'f1':'0.98', 'support':'2690', 'note':'Excellent detection'},
        {'cls':'anomaly', 'precision':'0.99', 'recall':'0.98', 'f1':'0.98', 'support':'2349', 'note':'Excellent detection'},
    ]
    return render_template('results.html', **common_ctx('results'),
                           charts=charts, results_table=results_table,
                           class_report=class_report,
                           best_f1_macro='0.9805', best_f1_weighted='0.9819',
                           best_accuracy='98.19%')

@app.route('/history')
def history():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row
    rows = conn.execute('SELECT * FROM detections ORDER BY id DESC').fetchall()
    conn.close()
    records, attack_count, normal_count = [], 0, 0
    for r in rows:
        is_attack = bool(r['is_attack'])
        attack_count += is_attack; normal_count += (not is_attack)
        records.append({'id': r['id'], 'timestamp': r['timestamp'],
                        'prediction': r['prediction'],
                        'confidence': round(r['confidence'], 1),
                        'is_attack': is_attack, 'severity': r['severity'],
                        'color': CLASS_COLORS.get(r['prediction'], '#888'),
                        'proto': r['proto'], 'service': r['service'], 'state': r['state']})
    return render_template('history.html', **common_ctx('history'),
                           records=records, total=len(records),
                           attack_count=attack_count, normal_count=normal_count)

@app.route('/about')
def about():
    return render_template('about.html', **common_ctx('about'))

# ── Predict ───────────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Copy your .keras model and .pkl files into the models/ folder.'}), 500
    data = request.get_json()
    try:
        row = {}
        for feat in FEATURE_COLS:
            val = data.get(feat, 0)
            if feat in encoders:
                sval = str(val)
                le = encoders[feat]
                if sval in le.classes_:
                    row[feat] = int(le.transform([sval])[0])
                else:
                    row[feat] = 0  # unseen category -> default
            else:
                row[feat] = float(val)

        x = scaler.transform(pd.DataFrame([row])[FEATURE_COLS])
        if needs_sequence:
            x = x.reshape(-1, len(FEATURE_COLS), 1)

        prob_anomaly = model_predict_proba(x)  # P(anomaly)
        pred_idx = int(prob_anomaly >= 0.5)
        pred_name = CLASS_NAMES[pred_idx]
        is_attack = pred_idx == 1
        confidence = (prob_anomaly if is_attack else 1 - prob_anomaly) * 100
        severity = 'critical' if is_attack else 'safe'

        all_probs = [
            {'class': 'anomaly', 'prob': prob_anomaly * 100, 'color': CLASS_COLORS['anomaly']},
            {'class': 'normal',  'prob': (1 - prob_anomaly) * 100, 'color': CLASS_COLORS['normal']},
        ]
        all_probs.sort(key=lambda p: p['prob'], reverse=True)

        log_detection(pred_name, round(confidence, 1), is_attack, severity,
                      str(data.get('protocol_type', '')), str(data.get('service', '')),
                      str(data.get('flag', '')))

        return jsonify({'prediction': pred_name, 'confidence': round(confidence, 1),
                        'is_attack': is_attack, 'severity': severity,
                        'description': CLASS_DESCRIPTIONS[pred_name],
                        'color': CLASS_COLORS[pred_name], 'all_probs': all_probs})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/clear_history', methods=['POST'])
def clear_history():
    conn = sqlite3.connect(DB_PATH)
    conn.execute('DELETE FROM detections'); conn.commit(); conn.close()
    return jsonify({'status': 'ok'})

# ── Quick-test example connections (15 features each) ──────────────
@app.route('/quick_test/<test_name>')
def quick_test(test_name):
    tests = {
        'normal': {
            'protocol_type':'tcp','service':'http','flag':'SF','src_bytes':232,'dst_bytes':8153,
            'logged_in':1,'count':5,'srv_count':5,'serror_rate':0.0,'rerror_rate':0.0,
            'srv_rerror_rate':0.0,'same_srv_rate':1.0,'diff_srv_rate':0.0,
            'dst_host_srv_count':255,'dst_host_serror_rate':0.0,
        },
        'normal2': {
            'protocol_type':'udp','service':'domain_u','flag':'SF','src_bytes':45,'dst_bytes':76,
            'logged_in':0,'count':2,'srv_count':2,'serror_rate':0.0,'rerror_rate':0.0,
            'srv_rerror_rate':0.0,'same_srv_rate':1.0,'diff_srv_rate':0.0,
            'dst_host_srv_count':120,'dst_host_serror_rate':0.0,
        },
        'dos': {
            'protocol_type':'icmp','service':'ecr_i','flag':'SF','src_bytes':1032,'dst_bytes':0,
            'logged_in':0,'count':511,'srv_count':511,'serror_rate':0.0,'rerror_rate':0.0,
            'srv_rerror_rate':0.0,'same_srv_rate':1.0,'diff_srv_rate':0.0,
            'dst_host_srv_count':255,'dst_host_serror_rate':0.0,
        },
        'probe': {
            'protocol_type':'tcp','service':'private','flag':'S0','src_bytes':0,'dst_bytes':0,
            'logged_in':0,'count':123,'srv_count':6,'serror_rate':1.0,'rerror_rate':0.0,
            'srv_rerror_rate':0.0,'same_srv_rate':0.05,'diff_srv_rate':0.07,
            'dst_host_srv_count':10,'dst_host_serror_rate':1.0,
        },
        'r2l': {
            'protocol_type':'tcp','service':'ftp','flag':'SF','src_bytes':18,'dst_bytes':38,
            'logged_in':1,'count':1,'srv_count':1,'serror_rate':0.0,'rerror_rate':0.0,
            'srv_rerror_rate':0.0,'same_srv_rate':1.0,'diff_srv_rate':0.0,
            'dst_host_srv_count':86,'dst_host_serror_rate':0.0,
        },
        'attack': {
            'protocol_type':'icmp','service':'eco_i','flag':'S0','src_bytes':0,'dst_bytes':0,
            'logged_in':0,'count':5,'srv_count':2,'serror_rate':1.0,'rerror_rate':0.8,
            'srv_rerror_rate':0.8,'same_srv_rate':0.0,'diff_srv_rate':0.9,
            'dst_host_srv_count':1,'dst_host_serror_rate':1.0,
        },
    }
    return jsonify(tests.get(test_name, {}))

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=True, host='0.0.0.0', port=port)
