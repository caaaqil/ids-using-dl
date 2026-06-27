"""One-time conversion of the trained Keras 1D-CNN to TFLite (LiteRT).

Loads models/best_model.keras, converts it to models/best_model.tflite, then
verifies the TFLite output matches the Keras output on the quick-test samples
using the SAME preprocessing the app uses (encoders -> scaler -> reshape).

Run once locally with the full-TensorFlow venv:
    myenv/bin/python convert_to_tflite.py
"""
import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

FEATURE_COLS = [
    'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'logged_in',
    'count', 'srv_count', 'serror_rate', 'rerror_rate', 'srv_rerror_rate',
    'same_srv_rate', 'diff_srv_rate', 'dst_host_srv_count', 'dst_host_serror_rate'
]
TEXT_COLS = ['protocol_type', 'service', 'flag']

# Same samples the app exposes via /quick_test.
SAMPLES = {
    'normal': {'protocol_type':'tcp','service':'http','flag':'SF','src_bytes':232,'dst_bytes':8153,
               'logged_in':1,'count':5,'srv_count':5,'serror_rate':0.0,'rerror_rate':0.0,
               'srv_rerror_rate':0.0,'same_srv_rate':1.0,'diff_srv_rate':0.0,
               'dst_host_srv_count':255,'dst_host_serror_rate':0.0},
    'attack': {'protocol_type':'icmp','service':'eco_i','flag':'S0','src_bytes':0,'dst_bytes':0,
               'logged_in':0,'count':5,'srv_count':2,'serror_rate':1.0,'rerror_rate':0.8,
               'srv_rerror_rate':0.8,'same_srv_rate':0.0,'diff_srv_rate':0.9,
               'dst_host_srv_count':1,'dst_host_serror_rate':1.0},
    'probe': {'protocol_type':'tcp','service':'private','flag':'S0','src_bytes':0,'dst_bytes':0,
              'logged_in':0,'count':123,'srv_count':6,'serror_rate':1.0,'rerror_rate':0.0,
              'srv_rerror_rate':0.0,'same_srv_rate':0.05,'diff_srv_rate':0.07,
              'dst_host_srv_count':10,'dst_host_serror_rate':1.0},
}

scaler = joblib.load(os.path.join(MODELS_DIR, 'dl_scaler.pkl'))
encoders = {c: joblib.load(os.path.join(MODELS_DIR, f'{c}_encoder.pkl')) for c in TEXT_COLS}


def preprocess(sample):
    row = {}
    for feat in FEATURE_COLS:
        val = sample.get(feat, 0)
        if feat in encoders:
            sval = str(val)
            le = encoders[feat]
            row[feat] = int(le.transform([sval])[0]) if sval in le.classes_ else 0
        else:
            row[feat] = float(val)
    x = scaler.transform(pd.DataFrame([row])[FEATURE_COLS]).astype(np.float32)
    return x.reshape(-1, len(FEATURE_COLS), 1)


# 1) Load Keras model and convert.
keras_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, 'best_model.keras'))
print(f"Keras input_shape={keras_model.input_shape}")

converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
tflite_bytes = converter.convert()
out_path = os.path.join(MODELS_DIR, 'best_model.tflite')
with open(out_path, 'wb') as f:
    f.write(tflite_bytes)
print(f"Wrote {out_path} ({len(tflite_bytes)} bytes)")

# 2) Verify TFLite output matches Keras output.
interp = tf.lite.Interpreter(model_path=out_path)
interp.allocate_tensors()
in_det = interp.get_input_details()[0]
out_det = interp.get_output_details()[0]
print(f"TFLite input shape={in_det['shape']} dtype={in_det['dtype']}")

max_diff = 0.0
for name, sample in SAMPLES.items():
    x = preprocess(sample)
    keras_p = float(keras_model.predict(x, verbose=0).ravel()[0])
    interp.set_tensor(in_det['index'], x)
    interp.invoke()
    tflite_p = float(interp.get_tensor(out_det['index']).ravel()[0])
    diff = abs(keras_p - tflite_p)
    max_diff = max(max_diff, diff)
    verdict = 'anomaly' if tflite_p >= 0.5 else 'normal'
    print(f"  {name:7s} keras={keras_p:.6f}  tflite={tflite_p:.6f}  diff={diff:.2e}  -> {verdict}")

print(f"\nMax abs diff across samples: {max_diff:.2e}")
print("OK — TFLite matches Keras." if max_diff < 1e-4 else "WARNING — outputs diverge!")
