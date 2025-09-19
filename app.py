import os
import numpy as np
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from joblib import load as joblib_load
import traceback
from flask import make_response

app = Flask(__name__)

app.config['PROPAGATE_EXCEPTIONS'] = True   # biar error handler kepanggil

MODEL_PATH = os.environ.get("MODEL_PATH", "models/lstm_model_lb_2.h5")
SCALER_PATH = os.environ.get("SCALER_PATH", "models/scaler_lb_2.pkl")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "lstm_v1.1")
LOOK_BACK_DEFAULT = int(os.environ.get("LOOK_BACK", "2"))
API_KEY = os.environ.get("API_KEY", "")  # optional
API_KEY_FP = os.environ.get("API_KEY_FP", "")  # optional

# ---- Load model sekali (Wajib: compile=False biar aman di Keras 3) ----
model = load_model(MODEL_PATH, compile=False)

# ---- Coba load scaler (opsional) ----
scaler = None
if os.path.exists(SCALER_PATH):
    try:
        scaler = joblib_load(SCALER_PATH)
        print("[INFO] scaler loaded:", SCALER_PATH)
    except Exception as e:
        print("[WARN] skip scaler, reason:", e)

def scale_values(values, provided_norm=None):
    """Balikin (scaled_arr, used_min, used_max)"""
    arr = np.array(values, dtype=float).reshape(-1, 1)
    if scaler is not None:
        scaled = scaler.transform(arr)
        # best-effort informasi min/max
        try:
            used_min = float(getattr(scaler, "data_min_", [arr.min()])[0])
            used_max = float(getattr(scaler, "data_max_", [arr.max()])[0])
        except Exception:
            used_min, used_max = float(arr.min()), float(arr.max())
        return scaled, used_min, used_max

    # kalau client kirim norm {min,max} pakai itu
    if provided_norm and "min" in provided_norm and "max" in provided_norm:
        min_val = float(provided_norm["min"])
        max_val = float(provided_norm["max"])
        if max_val == min_val: max_val = min_val + 1.0
    else:
        # fallback dari window (akurasi bisa beda dikit dibanding scaler training)
        min_val = float(arr.min())
        max_val = float(arr.max() if arr.max() != arr.min() else arr.min() + 1.0)
    scaled = (arr - min_val) / (max_val - min_val)
    return scaled, min_val, max_val

def inverse_scale(y_scaled, min_val, max_val):
    return float(y_scaled * (max_val - min_val) + min_val)

def make_X(scaled_window, look_back):
    """
    Auto-reshape sesuai model.input_shape:
    - (None, look_back, 1) -> (1, look_back, 1)
    - (None, look_back)    -> (1, look_back)
    """
    ishape = getattr(model, "input_shape", None)
    # kalau multi-input, ambil input pertama
    if isinstance(ishape, (list, tuple)) and isinstance(ishape[0], (list, tuple)):
        ishape = ishape[0]
    dims = len(ishape) if isinstance(ishape, (list, tuple)) else 3  # default 3D
    if dims == 3:   # batch, timesteps, features
        X = scaled_window.reshape(1, look_back, 1)
    elif dims == 2: # batch, features
        X = scaled_window.reshape(1, look_back)
    else:
        raise ValueError(f"Unsupported model input_shape: {ishape}")
    print(f"[DEBUG] X.shape={X.shape} for input_shape={ishape}")
    return X

@app.errorhandler(Exception)
def handle_exception(e):
    tb = traceback.format_exc().splitlines()[-15:]
    payload = {"ok": False, "error": str(e), "type": e.__class__.__name__, "trace": tb}
    return make_response(jsonify(payload), 500)

@app.get("/health")
def health():
    return jsonify({"ok": True, "model_version": MODEL_VERSION})

@app.get("/selftest")
def selftest():
    lb = LOOK_BACK_DEFAULT
    payload = {"series": list(range(1, lb+1)), "look_back": lb}
    return jsonify({"payload": payload})

@app.post("/predict")
def predict():
    try:
        if API_KEY:
            token = request.headers.get("X-PRED-TOKEN", "")
            if token != API_KEY:
                return jsonify({"error": "Unauthorized"}), 401

        data = request.get_json(silent=True) or {}
        series = data.get("series", [])
        look_back = int(data.get("look_back", LOOK_BACK_DEFAULT))
        provided_norm = data.get("norm")

        if not isinstance(series, list) or len(series) < look_back:
            raise ValueError(f"Need at least {look_back} values in 'series'. Got {len(series)}.")
        
        # Pastikan series adalah ANGKA murni
        if any(isinstance(x, (dict, list)) for x in series):
            raise ValueError("Series harus array angka (contoh: [12000, 13000, ...]), bukan objek {date,value}.")

        window = series[-look_back:]

        scaled_window, used_min, used_max = scale_values(window, provided_norm)

        X = scaled_window.reshape(1, look_back)
        print(f"[DEBUG] X.shape={X.shape}, look_back={look_back}")  # <— penting

        y_scaled = model.predict(X, verbose=0)
        y_scaled_val = float(np.squeeze(y_scaled))
        y_pred = inverse_scale(y_scaled_val, used_min, used_max)

        return jsonify({
            "predicted_profit": round(y_pred, 2),
            "scaled_prediction": y_scaled_val,
            "used_min": used_min,
            "used_max": used_max,
            "model_version": MODEL_VERSION,
            "look_back": look_back
        }), 200
    except Exception as e:
        import traceback
        print("[ERROR] /predict exception:\n", traceback.format_exc())
        # biar juga kena @app.errorhandler(Exception)
        raise


# ============ ROUTES: FP-GROWTH (LAZY IMPORT) ============
@app.post("/fp/rules")
def fp_rules():
    # Auth khusus FP
    if API_KEY_FP and request.headers.get("X-API-KEY", "") != API_KEY_FP:
        return jsonify({"error": "Unauthorized"}), 401

    body = request.get_json(silent=True) or {}
    tx_map = body.get("transactions", {})
    if not isinstance(tx_map, dict) or not tx_map:
        raise ValueError("Field 'transactions' wajib berupa object {invoice_id: [product_ids,...]}.")

    min_support = float(body.get("min_support", 0.06))
    min_lift    = float(body.get("min_lift", 2))
    top_k       = int(body.get("top_k", 50))
    metric      = str(body.get("metric", "lift"))

    # Konversi ke list of lists
    tx_list = []
    for k, v in tx_map.items():
        if not isinstance(v, list):
            raise ValueError(f"Transaksi {k} harus list of product_ids.")
        tx_list.append([int(x) for x in v if x is not None])

    # Lazy import mlxtend (biar LSTM init tetap ngebut)
    from mlxtend.frequent_patterns import fpgrowth, association_rules
    from mlxtend.preprocessing import TransactionEncoder

    te = TransactionEncoder()
    te_ary = te.fit(tx_list).transform(tx_list)  # dense boolean
    import pandas as pd  # (sudah import global, tapi aman)
    df = pd.DataFrame(te_ary, columns=te.columns_)

    freq = fpgrowth(df, min_support=min_support, use_colnames=True)
    if freq.empty:
        return jsonify({"count": 0, "rules": [], "meta": {"note": "no frequent itemsets"}}), 200

    rules = association_rules(freq, metric=metric, min_threshold=min_lift)
    if rules.empty:
        return jsonify({"count": 0, "rules": [], "meta": {"note": "no rules"}}), 200

    # sort: metric utama lalu confidence
    
    sort_cols = [metric] + ([] if metric == "lift" else ["confidence"])
    rules = rules.sort_values(sort_cols, ascending=False).reset_index(drop=True)

    out = []
    for _, row in rules.iterrows():
        ants = list(row["antecedents"])
        cons = list(row["consequents"])
        out.append({
            "antecedent_ids": [int(x) for x in ants],
            "consequent_ids": [int(x) for x in cons],
            "support": float(round(row["support"], 6)),
            "confidence": float(round(row["confidence"], 6)),
            "lift": float(round(row["lift"], 6)),
        })
        if len(out) >= top_k:
            break

    meta = {
        "min_support": min_support,
        "min_confidence": min_conf,
        "metric": metric,
        "top_k": top_k,
        "tx_count": len(tx_list),
        "unique_items": len(te.columns_),
    }
    return jsonify({"count": len(out), "rules": out, "meta": meta}), 200

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    threads = int(os.environ.get("THREADS", "4"))  # pisahkan thread untuk FP vs LSTM
    from waitress import serve
    print("[INFO] starting Waitress on 127.0.0.1:5000")
    serve(app, host=host, port=port)
