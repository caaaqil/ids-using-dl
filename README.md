# Network IDS — Deep Learning Web App (multi-page)

The polished multi-page interface (Home · Detect · Results · History · About),
adapted to your **deep-learning** model: NSL-KDD, 15 features, binary
**normal / anomaly** output, loading a Keras `.keras` model.

## 1. Layout
```
ids_app_dl/
├── app.py                  # Flask backend (loads .keras model, serves pages + /predict)
├── requirements.txt
├── render.yaml
├── templates/
│   ├── base.html           # shared shell, nav, theme toggle
│   ├── home.html
│   ├── detect.html         # the 15-feature detection page
│   ├── results.html
│   ├── history.html
│   └── about.html
├── static/
│   ├── style.css
│   └── images/             # save your notebook charts here (optional)
└── models/                 # <-- PUT YOUR TRAINED FILES HERE
    ├── best_model.keras     # rename your winner (ids_cnn.keras -> best_model.keras)
    ├── dl_scaler.pkl
    ├── label_encoder.pkl
    ├── protocol_type_encoder.pkl
    ├── service_encoder.pkl
    └── flag_encoder.pkl
```

## 2. Copy your trained files into `models/`
Your notebook saved: `ids_cnn.keras`, `ids_mlp.keras`, `ids_lstm.keras`,
`dl_scaler.pkl`, `label_encoder.pkl`, `protocol_type_encoder.pkl`,
`service_encoder.pkl`, `flag_encoder.pkl`.

Your best model was the **1D-CNN**:
```bash
cp ids_cnn.keras              ids_app_dl/models/best_model.keras
cp dl_scaler.pkl              ids_app_dl/models/
cp label_encoder.pkl         ids_app_dl/models/
cp protocol_type_encoder.pkl ids_app_dl/models/
cp service_encoder.pkl       ids_app_dl/models/
cp flag_encoder.pkl          ids_app_dl/models/
```
The app auto-detects 2-D (MLP) vs 3-D (CNN/LSTM) input, so you can swap in
`ids_mlp.keras` or `ids_lstm.keras` as `best_model.keras` with no code change.

## 3. (Optional) Add your charts to the Results page
Save these PNGs from your notebook into `static/images/`:
`01_class_distribution.png`, `02_correlation_heatmap.png`,
`03_model_comparison.png`, `04_cnn_confusion.png`, `05_cnn_roc.png`,
`06_training_curves.png`. Missing ones just show a placeholder.

## 4. Run locally
```bash
cd ids_app_dl
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## 5. Deploy to Render
Push to GitHub, then New → Web Service → connect repo. `render.yaml` is read
automatically (build `pip install -r requirements.txt`, start `gunicorn app:app`).

**Memory note:** TensorFlow is heavy for Render's free tier. If the build runs
out of memory, use the MLP (smallest model) as `best_model.keras`, or export to
TFLite. The app code does not need to change.
