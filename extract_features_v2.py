"""
extract_features_v2.py — Hey Pakize Wake Word Sistemi
Geliştirilmiş MFCC çıkarımı:
  - MFCC mean + std (2x daha zengin özellik)
  - Delta + Delta-delta
  - ZCR (Zero Crossing Rate) — sesli/sessiz ayrımı için
  - RMS energy — güç bilgisi
  - Spectral centroid mean — frekans merkezi

"""

import numpy as np
import pandas as pd
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.manifold import TSNE

# ─────────────────────────────────────────────
TARGET_SR    = 16000
N_MFCC       = 13
HOP_LENGTH   = 512
N_FFT        = 2048

PROCESSED_DIR = Path("processed")
OUTPUT_CSV    = Path("features.csv")
TSNE_PLOT     = Path("tsne_plot.png")
# ─────────────────────────────────────────────


def extract_features(file_path: Path) -> np.ndarray | None:
    try:
        y, sr = librosa.load(file_path, sr=TARGET_SR, mono=True)
    except Exception as e:
        print(f"  [HATA] {file_path.name}: {e}")
        return None

    TARGET_SAMPLES = int(TARGET_SR * 2.0)
    if len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode="constant")
    else:
        y = y[:TARGET_SAMPLES]

    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))

    features = []

    # 1. MFCC mean + std (13x2 = 26)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC,
                                  hop_length=HOP_LENGTH, n_fft=N_FFT)
    features.extend(mfcc.mean(axis=1))
    features.extend(mfcc.std(axis=1))

    # 2. Delta MFCC mean + std (13x2 = 26)
    delta = librosa.feature.delta(mfcc)
    features.extend(delta.mean(axis=1))
    features.extend(delta.std(axis=1))

    # 3. Delta-delta MFCC mean + std (13x2 = 26)
    delta2 = librosa.feature.delta(mfcc, order=2)
    features.extend(delta2.mean(axis=1))
    features.extend(delta2.std(axis=1))

    # 4. ZCR mean + std (2)
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)
    features.append(float(zcr.mean()))
    features.append(float(zcr.std()))

    # 5. RMS energy mean + std (2)
    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)
    features.append(float(rms.mean()))
    features.append(float(rms.std()))

    # 6. Spectral centroid mean + std (2)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr,
                                                   hop_length=HOP_LENGTH)
    features.append(float(centroid.mean()))
    features.append(float(centroid.std()))

    # 7. Spectral rolloff mean (1)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr,
                                                hop_length=HOP_LENGTH)
    features.append(float(rolloff.mean()))

    # Toplam: 26+26+26+2+2+2+1 = 85 özellik
    return np.array(features, dtype=np.float32)


def build_column_names() -> list[str]:
    cols = []
    for stat in ("mean", "std"):
        cols += [f"mfcc_{i+1}_{stat}" for i in range(N_MFCC)]
    for stat in ("mean", "std"):
        cols += [f"delta_{i+1}_{stat}" for i in range(N_MFCC)]
    for stat in ("mean", "std"):
        cols += [f"delta2_{i+1}_{stat}" for i in range(N_MFCC)]
    cols += ["zcr_mean", "zcr_std", "rms_mean", "rms_std",
             "centroid_mean", "centroid_std", "rolloff_mean"]
    return cols


def main():
    print("=" * 55)
    print("  Hey Pakize — MFCC v2 Feature Extraction")
    print("=" * 55)

    label_map = {"positive": 1, "negative": 0}
    rows = []
    column_names = build_column_names()
    print(f"Özellik boyutu: {len(column_names)}")

    for label_name, label_val in label_map.items():
        label_dir = PROCESSED_DIR / label_name
        if not label_dir.exists():
            print(f"[UYARI] {label_dir} bulunamadı — atlanıyor.")
            continue

        wav_files = list(label_dir.glob("*.wav")) + list(label_dir.glob("*.WAV"))
        print(f"\n[{label_name.upper()}] {len(wav_files)} dosya işleniyor...")

        for wav in wav_files:
            feats = extract_features(wav)
            if feats is not None:
                row = {"dosya_adi": wav.name,
                       **dict(zip(column_names, feats)),
                       "label": label_val}
                rows.append(row)

        print(f"  {len([r for r in rows if r['label']==label_val])} başarılı")

    if not rows:
        print("\n[HATA] Hiç özellik çıkarılamadı.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    pos_count = (df["label"] == 1).sum()
    neg_count = (df["label"] == 0).sum()
    print(f"\nCSV kaydedildi: {OUTPUT_CSV}")
    print(f"  Pozitif: {pos_count} | Negatif: {neg_count}")
    print(f"  Özellik sayısı: {len(column_names)}")

    # t-SNE
    if len(df) >= 10:
        print("\nt-SNE görselleştirmesi...")
        X = df[column_names].values
        y_labels = df["label"].values
        perplexity = min(30, len(df) - 1)
        from sklearn.preprocessing import StandardScaler
        X_s = StandardScaler().fit_transform(X)
        tsne = TSNE(n_components=2, perplexity=perplexity,
                    random_state=42, n_iter=1000)
        X_2d = tsne.fit_transform(X_s)

        plt.figure(figsize=(9, 6))
        plt.scatter(X_2d[y_labels==1, 0], X_2d[y_labels==1, 1],
                    c="green", alpha=0.6, label="Hey Pakize (Pozitif)", s=40)
        plt.scatter(X_2d[y_labels==0, 0], X_2d[y_labels==0, 1],
                    c="red", alpha=0.6, label="Negatif", s=40)
        plt.title("t-SNE — MFCC v2 Özellik Uzayı", fontsize=13)
        plt.xlabel("t-SNE 1"); plt.ylabel("t-SNE 2")
        plt.legend(); plt.tight_layout()
        plt.savefig(TSNE_PLOT, dpi=150)
        print(f"t-SNE kaydedildi: {TSNE_PLOT}")


if __name__ == "__main__":
    main()
