import os
import tempfile
import numpy as np
import librosa
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS
import base64

MODEL_DIR = "model_files"

app = Flask(__name__)
CORS(app)

# Load trained assets
model = joblib.load(os.path.join(MODEL_DIR, "genre_model.pkl"))
le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))


def extract_features(path, sr=22050, duration=30):
    y, sr = librosa.load(path, sr=sr, duration=duration, mono=True)

    if len(y) < 22050:
        y = np.pad(y, (0, max(0, 22050 - len(y))), mode="constant")

    # MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_mean = np.mean(mfcc, axis=1)

    # Spectral features
    centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
    rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
    contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr), axis=1)

    # Tempo / beats
    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    except:
        tempo = 0.0

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    try:
        _, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
        beats_mean = np.mean(beats) if len(beats) > 0 else 0
    except:
        beats_mean = 0.0

    features = np.hstack([
        mfcc_mean,
        centroid,
        bandwidth,
        rolloff,
        contrast,
        zcr,
        chroma,
        tempo,
        beats_mean
    ])

    return features


# === EXISTING MULTIPART FORM UPLOAD ROUTE ===
@app.route("/predict", methods=["POST"])
def predict():
    print("🔥 /predict HIT")

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    print("📁 File received:", f.filename)

    tmp = tempfile.NamedTemporaryFile(delete=False)
    f.save(tmp.name)

    try:
        feats = extract_features(tmp.name).reshape(1, -1)
        print("✅ Feature shape:", feats.shape)

        feats_scaled = scaler.transform(feats)
        probs = model.predict_proba(feats_scaled)[0]

        top_idx = int(np.argmax(probs))
        genre = le.inverse_transform([top_idx])[0]
        confidence = float(probs[top_idx])

        breakdown = { le.inverse_transform([i])[0]: float(p) for i, p in enumerate(probs) }

        return jsonify({
            "genre": genre,
            "confidence": round(confidence * 100, 2),
            "breakdown": breakdown
        })

    except Exception as e:
        print("❌ ERROR:", e)
        return jsonify({"error": str(e)}), 500

    finally:
        tmp.close()
        os.unlink(tmp.name)


# === NEW BASE64 ROUTE FOR MOBILE/WEB REACT NATIVE ===
@app.route("/predict_base64", methods=["POST"])
def predict_base64():
    print("🔥 /predict_base64 HIT")

    data = request.json
    if not data or "filename" not in data or "data" not in data:
        return jsonify({"error": "Missing filename or data"}), 400

    filename = data["filename"]
    b64data = data["data"]

    tmp_path = os.path.join(tempfile.gettempdir(), filename)
    with open(tmp_path, "wb") as f:
        f.write(base64.b64decode(b64data))

    try:
        feats = extract_features(tmp_path).reshape(1, -1)
        feats_scaled = scaler.transform(feats)
        probs = model.predict_proba(feats_scaled)[0]

        top_idx = int(np.argmax(probs))
        genre = le.inverse_transform([top_idx])[0]
        confidence = float(probs[top_idx])

        breakdown = { le.inverse_transform([i])[0]: float(p) for i, p in enumerate(probs) }

        return jsonify({
            "genre": genre,
            "confidence": round(confidence * 100, 2),
            "breakdown": breakdown
        })

    except Exception as e:
        print("❌ ERROR:", e)
        return jsonify({"error": str(e)}), 500

    finally:
        os.remove(tmp_path)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
