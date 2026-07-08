

import numpy as np
import librosa
import joblib
import sounddevice as sd
import threading
import queue
import time
import collections
import tkinter as tk
from tkinter import font as tkfont, ttk
from pathlib import Path

# ─────────────────────────────────────────────
MODEL_PATH      = Path("wake_word_model.pkl")
SCALER_PATH     = Path("scaler.pkl")

TARGET_SR       = 16000
TARGET_DURATION = 2.0
TARGET_SAMPLES  = int(TARGET_SR * TARGET_DURATION)

N_MFCC      = 13
HOP_LENGTH  = 512
N_FFT       = 2048
USE_DELTA   = True
USE_DELTA2  = True

CHUNK_DURATION = 1.0          # Her kaç saniyede bir pencere kayar
CHUNK_SAMPLES  = int(TARGET_SR * CHUNK_DURATION)

DEFAULT_THRESHOLD = 0.70      # Güven eşiği
VOTE_WINDOW       = 3         # Kaç pencere oylanır
VOTE_NEEDED       = 2         # Kaç pozitif oy tetikler
COOLDOWN_SEC      = 2.5       # Tetiklemeler arası minimum süre

# VAD eşiği: RMS bu değerin altındaysa sessizlik, tahmin yapma
VAD_RMS_THRESHOLD = 0.005
# ─────────────────────────────────────────────


def extract_features(y: np.ndarray) -> np.ndarray:
    if len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode="constant")
    else:
        y = y[:TARGET_SAMPLES]

    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))

    features = []

    # 1. MFCC mean + std (13x2 = 26)
    mfcc = librosa.feature.mfcc(y=y, sr=TARGET_SR, n_mfcc=N_MFCC,
                                  hop_length=HOP_LENGTH, n_fft=N_FFT)
    features.extend(mfcc.mean(axis=1))
    features.extend(mfcc.std(axis=1))

    # 2. Delta mean + std (26)
    delta = librosa.feature.delta(mfcc)
    features.extend(delta.mean(axis=1))
    features.extend(delta.std(axis=1))

    # 3. Delta-delta mean + std (26)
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
    centroid = librosa.feature.spectral_centroid(y=y, sr=TARGET_SR,
                                                   hop_length=HOP_LENGTH)
    features.append(float(centroid.mean()))
    features.append(float(centroid.std()))

    # 7. Spectral rolloff mean (1)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=TARGET_SR,
                                                hop_length=HOP_LENGTH)
    features.append(float(rolloff.mean()))

    # Toplam: 85 özellik
    return np.array(features, dtype=np.float32)


def compute_rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(y ** 2)))


class WakeWordAppV2:
    def __init__(self, model, scaler, threshold=DEFAULT_THRESHOLD):
        self.model   = model
        self.scaler  = scaler
        self.audio_q = queue.Queue()
        self.running = True
        self.last_trigger_time = 0
        self.buffer  = np.zeros(TARGET_SAMPLES, dtype=np.float32)

        # Oylama penceresi
        self.vote_buffer = collections.deque(maxlen=VOTE_WINDOW)
        # Güven geçmişi (UI için)
        self.conf_history = collections.deque(maxlen=40)

        self.threshold = threshold

        self._build_ui()

    # ── UI ───────────────────────────────────────────────────────────────
    def _build_ui(self):
        self.root = tk.Tk()
        self.root.title("Hey Pakize v2 — Wake Word Sistemi")
        self.root.geometry("560x480")
        self.root.configure(bg="#1e1e2e")
        self.root.resizable(False, False)

        title_font  = tkfont.Font(family="Helvetica", size=16, weight="bold")
        label_font  = tkfont.Font(family="Helvetica", size=11)
        big_font    = tkfont.Font(family="Helvetica", size=13)

        # Başlık
        tk.Label(self.root, text="🎙 Hey Pakize — Wake Word v2",
                 bg="#1e1e2e", fg="#cdd6f4", font=title_font).pack(pady=(20, 2))

        # Durum
        self.status_label = tk.Label(
            self.root, text="Dinleniyor...",
            bg="#1e1e2e", fg="#a6e3a1", font=big_font, pady=4)
        self.status_label.pack()

        # Gösterge dairesi
        self.indicator = tk.Canvas(
            self.root, width=100, height=100,
            bg="#1e1e2e", highlightthickness=0)
        self.indicator.pack()
        self.circle = self.indicator.create_oval(
            5, 5, 95, 95, fill="#313244", outline="#89dceb", width=3)

        # Güven bar
        bar_frame = tk.Frame(self.root, bg="#1e1e2e")
        bar_frame.pack(pady=6)
        tk.Label(bar_frame, text="Güven:", bg="#1e1e2e",
                 fg="#cdd6f4", font=label_font).pack(side="left", padx=5)
        self.conf_bar = ttk.Progressbar(bar_frame, length=280,
                                         mode="determinate", maximum=100)
        self.conf_bar.pack(side="left")
        self.conf_pct_label = tk.Label(bar_frame, text="0%",
                                        bg="#1e1e2e", fg="#cdd6f4",
                                        font=label_font, width=5)
        self.conf_pct_label.pack(side="left")

        # VAD durumu
        vad_frame = tk.Frame(self.root, bg="#1e1e2e")
        vad_frame.pack(pady=2)
        tk.Label(vad_frame, text="VAD:", bg="#1e1e2e",
                 fg="#7f849c", font=label_font).pack(side="left", padx=5)
        self.vad_label = tk.Label(vad_frame, text="Sessiz",
                                   bg="#1e1e2e", fg="#f38ba8", font=label_font)
        self.vad_label.pack(side="left")

        # Oylama durumu
        vote_frame = tk.Frame(self.root, bg="#1e1e2e")
        vote_frame.pack(pady=2)
        tk.Label(vote_frame, text="Oylama:", bg="#1e1e2e",
                 fg="#7f849c", font=label_font).pack(side="left", padx=5)
        self.vote_label = tk.Label(vote_frame, text="[0/3]",
                                    bg="#1e1e2e", fg="#89dceb", font=label_font)
        self.vote_label.pack(side="left")

        # Threshold slider
        thr_frame = tk.Frame(self.root, bg="#1e1e2e")
        thr_frame.pack(pady=10)
        tk.Label(thr_frame, text="Eşik (Threshold):",
                 bg="#1e1e2e", fg="#cdd6f4", font=label_font).pack(side="left", padx=5)
        self.thr_var = tk.DoubleVar(value=self.threshold)
        self.thr_slider = tk.Scale(
            thr_frame, from_=0.40, to=0.95, resolution=0.05,
            orient="horizontal", variable=self.thr_var,
            bg="#313244", fg="#cdd6f4", troughcolor="#45475a",
            highlightthickness=0, length=200,
            command=self._on_threshold_change)
        self.thr_slider.pack(side="left")
        self.thr_val_label = tk.Label(
            thr_frame, text=f"{self.threshold:.0%}",
            bg="#1e1e2e", fg="#f9e2af", font=label_font, width=5)
        self.thr_val_label.pack(side="left")

        # Tetiklenme sayacı
        self.trigger_count = 0
        self.trigger_label = tk.Label(
            self.root, text="Toplam algılama: 0",
            bg="#1e1e2e", fg="#7f849c", font=label_font)
        self.trigger_label.pack(pady=2)

        # Durdur
        tk.Button(self.root, text="⏹ Durdur", command=self.stop,
                  bg="#f38ba8", fg="white", font=big_font,
                  bd=0, padx=20, pady=6,
                  activebackground="#eb6f92").pack(pady=12)

    def _on_threshold_change(self, val):
        self.threshold = float(val)
        self.thr_val_label.config(text=f"{self.threshold:.0%}")

    # ── Ses callback ──────────────────────────────────────────────────────
    def audio_callback(self, indata, frames, time_info, status):
        self.audio_q.put(indata[:, 0].copy())

    # ── Arka plan tahmin döngüsü ──────────────────────────────────────────
    def inference_loop(self):
        while self.running:
            try:
                chunk = self.audio_q.get(timeout=0.5)
            except queue.Empty:
                continue

            # Sliding buffer güncelle
            self.buffer = np.roll(self.buffer, -len(chunk))
            self.buffer[-len(chunk):] = chunk

            # ── VAD: Sessizse atla ────────────────────────────────────────
            rms = compute_rms(self.buffer)
            is_speech = rms > VAD_RMS_THRESHOLD

            if not is_speech:
                self.vote_buffer.append(0)
                self.root.after(0, self._update_ui_vad, False, 0.0,
                                sum(self.vote_buffer))
                continue

            # ── MFCC + tahmin ─────────────────────────────────────────────
            feats  = extract_features(self.buffer.copy())
            X      = self.scaler.transform(feats.reshape(1, -1))
            proba  = float(self.model.predict_proba(X)[0][1])

            # Oylama
            vote = 1 if proba >= self.threshold else 0
            self.vote_buffer.append(vote)
            positive_votes = sum(self.vote_buffer)

            now = time.time()
            triggered = (positive_votes >= VOTE_NEEDED and
                         now - self.last_trigger_time > COOLDOWN_SEC)

            if triggered:
                self.last_trigger_time = now
                self.vote_buffer.clear()
                print(f"🔔 HEY PAKİZE ALGILANDI! güven={proba:.2f} oy={positive_votes}/{VOTE_WINDOW}")

            self.root.after(0, self._update_ui_vad, True, proba,
                            positive_votes, triggered)

    # ── UI güncelleme ─────────────────────────────────────────────────────
    def _update_ui_vad(self, is_speech: bool, proba: float,
                        votes: int, triggered: bool = False):
        # VAD etiketi
        if is_speech:
            self.vad_label.config(text="Ses var ✓", fg="#a6e3a1")
        else:
            self.vad_label.config(text="Sessiz", fg="#f38ba8")

        # Güven bar
        pct = int(proba * 100)
        self.conf_bar["value"] = pct
        self.conf_pct_label.config(text=f"{pct}%")

        # Oylama
        self.vote_label.config(text=f"[{votes}/{VOTE_WINDOW}]")

        # Tetiklenme
        if triggered:
            self.trigger_count += 1
            self.indicator.itemconfig(self.circle, fill="#a6e3a1")
            self.status_label.config(text="✅ Hey Pakize Algılandı!", fg="#a6e3a1")
            self.trigger_label.config(text=f"Toplam algılama: {self.trigger_count}")
            self.root.after(2500, self._reset_ui)
        else:
            if proba > 0.5:
                self.indicator.itemconfig(self.circle, fill="#f9e2af")
            elif is_speech:
                self.indicator.itemconfig(self.circle, fill="#45475a")
            else:
                self.indicator.itemconfig(self.circle, fill="#313244")

    def _reset_ui(self):
        self.status_label.config(text="Dinleniyor...", fg="#a6e3a1")
        self.indicator.itemconfig(self.circle, fill="#313244")

    # ── Başlat / durdur ───────────────────────────────────────────────────
    def stop(self):
        self.running = False
        self.root.destroy()

    def run(self):
        stream = sd.InputStream(
            samplerate=TARGET_SR, channels=1,
            dtype="float32", blocksize=CHUNK_SAMPLES,
            callback=self.audio_callback)

        t = threading.Thread(target=self.inference_loop, daemon=True)

        with stream:
            t.start()
            print("=" * 55)
            print("  Hey Pakize v2 — Canlı Ses Tanıma Başladı")
            print(f"  Eşik: {DEFAULT_THRESHOLD:.0%} | "
                  f"Oylama: {VOTE_NEEDED}/{VOTE_WINDOW} | "
                  f"VAD: {VAD_RMS_THRESHOLD}")
            print("=" * 55)
            self.root.mainloop()

        self.running = False


def main():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        print("[HATA] Model veya scaler bulunamadı!")
        print("  Önce train_model_v2.py'yi çalıştırın.")
        return

    raw = joblib.load(MODEL_PATH)
    # train_model_v2.py metadata dict kaydeder; eski format düz model kaydeder
    if isinstance(raw, dict):
        model = raw["model"]
        auto_threshold = raw.get("threshold", DEFAULT_THRESHOLD)
        print(f"Model: {raw.get('model_name','?')} | Önerilen threshold: {auto_threshold:.2f}")
    else:
        model = raw
        auto_threshold = DEFAULT_THRESHOLD

    scaler = joblib.load(SCALER_PATH)
    app = WakeWordAppV2(model, scaler, threshold=auto_threshold)
    app.run()


if __name__ == "__main__":
    main()
