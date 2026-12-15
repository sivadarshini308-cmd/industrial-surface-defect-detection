# app.py
# Flask web app: single image (10B), batch CSV (10C), conveyor simulation (10D)

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # must come BEFORE TensorFlow loads

import io
import sys
import uuid

import cv2
import pandas as pd
from flask import Flask, render_template, request, send_file

sys.path.append("src")
from inference import predict_path, warm_up                 # noqa: E402
from simulation import run_simulation, build_report_text    # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # reject files over 10 MB

UPLOAD_DIR = os.path.join("static", "uploads")
GRADCAM_DIR = os.path.join("static", "gradcam")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(GRADCAM_DIR, exist_ok=True)

ALLOWED = {".bmp", ".png", ".jpg", ".jpeg"}
BATCH_MAX = 1000                  # safety limit on rows per CSV
_last_batch = {"df": None}        # latest batch results (for download)
_last_sim = {"stats": None, "df": None}   # latest simulation results


# ---------------------------------------------------------------
# Page 1: single image
# ---------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", result=None, error=None)


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return render_template("index.html", result=None,
                               error="Please choose an image first.")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED:
        return render_template(
            "index.html", result=None,
            error=f"Unsupported file type. Use: {', '.join(sorted(ALLOWED))}")

    unique = uuid.uuid4().hex
    upload_name = unique + ext
    upload_path = os.path.join(UPLOAD_DIR, upload_name)
    file.save(upload_path)

    try:
        r = predict_path(upload_path, with_gradcam=True)
    except ValueError:
        os.remove(upload_path)
        return render_template("index.html", result=None,
                               error="That file could not be read as an image.")

    heat_name = unique + "_gradcam.png"
    cv2.imwrite(os.path.join(GRADCAM_DIR, heat_name),
                cv2.cvtColor(r["overlay"], cv2.COLOR_RGB2BGR))

    probs = sorted(r["all_probs"].items(), key=lambda kv: kv[1], reverse=True)

    result = {
        "class_name": r["class_name"],
        "confidence": f"{r['confidence'] * 100:.2f}",
        "decision": r["decision"],
        "time_ms": r["time_ms"],
        "probs": [(n, f"{p * 100:.2f}") for n, p in probs],
        "upload_url": f"uploads/{upload_name}",
        "gradcam_url": f"gradcam/{heat_name}",
    }
    return render_template("index.html", result=result, error=None)


# ---------------------------------------------------------------
# Page 2: batch CSV
# ---------------------------------------------------------------
def batch_page(error=None, rows=None, summary=None):
    return render_template("batch.html", rows=rows, summary=summary,
                           error=error)


@app.route("/batch", methods=["GET", "POST"])
def batch():
    if request.method == "GET":
        return batch_page()

    file = request.files.get("csv_file")
    if file is None or file.filename == "":
        return batch_page(error="Please choose a CSV file.")
    if not file.filename.lower().endswith(".csv"):
        return batch_page(error="The file must be a .csv file.")

    try:
        df = pd.read_csv(file)
    except Exception:
        return batch_page(error="Could not read the CSV file.")

    if "image_path" not in df.columns:
        return batch_page(error="The CSV must have a column named 'image_path'.")
    if len(df) > BATCH_MAX:
        return batch_page(error=f"Too many rows. Maximum is {BATCH_MAX}.")

    project_root = os.path.abspath(os.getcwd()) + os.sep
    records = []
    for p in df["image_path"].astype(str):
        full = os.path.abspath(p)
        # Only image files INSIDE the project folder are allowed (safety)
        inside = (full + os.sep).startswith(project_root)
        ext_ok = os.path.splitext(full)[1].lower() in ALLOWED
        if not (inside and ext_ok and os.path.isfile(full)):
            records.append({"image_path": p, "predicted_class": "-",
                            "confidence_%": "-",
                            "decision": "ERROR (not found / not allowed)"})
            continue
        try:
            r = predict_path(full)
            records.append({"image_path": p,
                            "predicted_class": r["class_name"],
                            "confidence_%": round(r["confidence"] * 100, 2),
                            "decision": r["decision"]})
        except ValueError:
            records.append({"image_path": p, "predicted_class": "-",
                            "confidence_%": "-",
                            "decision": "ERROR (unreadable image)"})

    out = pd.DataFrame(records)
    _last_batch["df"] = out

    ok = out[~out["decision"].str.startswith("ERROR")]
    summary = {
        "total": len(out),
        "classified": len(ok),
        "errors": len(out) - len(ok),
        "counts": ok["predicted_class"].value_counts().to_dict(),
    }
    return batch_page(rows=records, summary=summary)


@app.route("/batch/download")
def batch_download():
    df = _last_batch["df"]
    if df is None:
        return "No batch results yet. Run a batch first.", 404
    buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    return send_file(buf, mimetype="text/csv", as_attachment=True,
                     download_name="batch_predictions.csv")


# ---------------------------------------------------------------
# Page 3: conveyor simulation + QC report
# ---------------------------------------------------------------
@app.route("/simulate", methods=["GET", "POST"])
def simulate():
    if request.method == "GET":
        return render_template("simulate.html", stats=None)
    df, stats = run_simulation()
    _last_sim["stats"] = stats
    _last_sim["df"] = df
    return render_template("simulate.html", stats=stats)


@app.route("/report/download")
def report_download():
    if _last_sim["stats"] is None:
        return "Run the conveyor simulation first.", 404
    text = build_report_text(_last_sim["stats"])
    buf = io.BytesIO(text.encode("utf-8"))
    return send_file(buf, mimetype="text/plain", as_attachment=True,
                     download_name="quality_control_report.txt")


@app.route("/simulate/download")
def simulate_download():
    if _last_sim["df"] is None:
        return "Run the conveyor simulation first.", 404
    buf = io.BytesIO(_last_sim["df"].to_csv(index=False).encode("utf-8"))
    return send_file(buf, mimetype="text/csv", as_attachment=True,
                     download_name="simulation_results.csv")


# ---------------------------------------------------------------
# Start the server (this block must stay at the END of the file)
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("Loading model and warming up...")
    warm_up()
    print("Ready. Open http://127.0.0.1:5000 in your browser.")
    # use_reloader=False: otherwise Flask loads TensorFlow twice
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)