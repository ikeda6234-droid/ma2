# app.py
import os
from flask import Flask, request, render_template, send_from_directory, jsonify
import librosa
import numpy as np
import matplotlib.pyplot as plt
import librosa.display
import uuid
from werkzeug.utils import secure_filename

# 設定
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
ALLOWED_EXT = {"wav", "mp3", "ogg", "flac", "m4a"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB 制限

def allowed_file(filename):
    ext = filename.rsplit(".", 1)[-1].lower()
    return "." in filename and ext in ALLOWED_EXT

def analyze_audio(path):
    # librosa で読み込み（ステレオ→モノラル）
    y, sr = librosa.load(path, sr=None, mono=True)
    duration = librosa.get_duration(y=y, sr=sr)

    # 基本特徴
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(tempo)

    # MFCC とその統計量
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1).tolist()
    mfcc_std = np.std(mfcc, axis=1).tolist()

    # スペクトル重心（center, bright/dark 指標）
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    cent_mean = float(np.mean(spectral_centroid))

    # ゼロ交差率（無音/パーカッションの指標）
    zcr = librosa.feature.zero_crossing_rate(y)
    zcr_mean = float(np.mean(zcr))

    # スペクトルフラットネス（テクスチャ、雑音寄りか）
    flatness = librosa.feature.spectral_flatness(y)
    flat_mean = float(np.mean(flatness))

    # クロマ（調性のヒント）
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1).tolist()

    # スペクトログラム画像を作る
    S = np.abs(librosa.stft(y))
    S_db = librosa.amplitude_to_db(S, ref=np.max)

    img_name = f"{uuid.uuid4().hex}.png"
    img_path = os.path.join(app.config["OUTPUT_FOLDER"], img_name)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="hz")
    plt.colorbar(format="%+2.0f dB")
    plt.title("Spectrogram")
    plt.tight_layout()
    plt.savefig(img_path)
    plt.close()

    # シンプルなルールベース推定ジャンル（粗いけど説明つき）
    # これは改良できるので「参考値」として使ってください
    genre_scores = {}
    # BPMベースの簡易判定
    if bpm < 70:
        genre_scores["ballad"] = genre_scores.get("ballad",0) + 1
        tempo_label = "遅め（バラード寄り）"
    elif bpm < 110:
        genre_scores["pop"] = genre_scores.get("pop",0)+1
        tempo_label = "普通〜やや遅め（ポップ〜R&B寄り）"
    elif bpm < 140:
        genre_scores["rock"] = genre_scores.get("rock",0)+1
        tempo_label = "やや速め（ロック〜ダンス寄り）"
    else:
        genre_scores["edm"] = genre_scores.get("edm",0)+1
        tempo_label = "速め（EDM/ダンス寄り）"

    # スペクトル重心で明るさ（高い→明るい/ギラついた音）
    if cent_mean < 2000:
        brightness = "暗め / 低域寄り"
        genre_scores["acoustic"] = genre_scores.get("acoustic",0)+1
    else:
        brightness = "明るめ / 高域寄り"
        genre_scores["electronic"] = genre_scores.get("electronic",0)+1

    # フラットネスが高い→雑音/シンセテクスチャ
    if flat_mean > 0.02:
        genre_scores["experimental"] = genre_scores.get("experimental",0)+1

    # ZCRが高い→パーカッション/アタック強め
    if zcr_mean > 0.05:
        genre_scores["percussive"] = genre_scores.get("percussive",0)+1

    # MFCCの第1係数（概ね音色指標）でギターよりシンセ等の粗判断
    mfcc0 = mfcc_mean[0]
    if mfcc0 < -200:
        genre_scores["ambient"] = genre_scores.get("ambient",0)+1

    # 簡易スコアからトップ候補を出す
    sorted_genres = sorted(genre_scores.items(), key=lambda x: x[1], reverse=True)
    guessed = [g for g,_ in sorted_genres]
    guessed_top = guessed[0] if guessed else "unknown"

    result = {
        "duration_sec": float(duration),
        "bpm": round(bpm,1),
        "tempo_label": tempo_label,
        "spectral_centroid_mean": cent_mean,
        "zcr_mean": zcr_mean,
        "spectral_flatness_mean": flat_mean,
        "mfcc_mean": mfcc_mean,
        "chroma_mean": chroma_mean,
        "spectrogram_image": img_name,
        "guessed_genres": guessed,
        "guessed_top": guessed_top
    }
    return result

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

@app.route("/outputs/<path:filename>")
def output_file(filename):
    return send_from_directory(app.config["OUTPUT_FOLDER"], filename)

@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error":"no file part"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error":"no selected file"}), 400
    if not allowed_file(f.filename):
        return jsonify({"error":"file type not allowed"}), 400

    filename = secure_filename(f.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    f.save(save_path)

    try:
        res = analyze_audio(save_path)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    # 追加情報：元ファイルのURL と 画像URL を返す
    res["file_url"] = f"/uploads/{filename}"
    res["spectrogram_url"] = f"/outputs/{res['spectrogram_image']}"
    return jsonify(res)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
