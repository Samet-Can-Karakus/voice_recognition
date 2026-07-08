"""
 Ham WAV dosyalarını normalize eder.
  - Tüm dosyaları TARGET_SR sample rate'e çevirir (16000 Hz)
  - Tüm dosyaları TARGET_DURATION saniyeye sabitler (padding/cropping)
  - processed/positive/ ve processed/negative/ klasörlerine kaydeder


"""

import os
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path

# ─────────────────────────────────────────────
# AYARLAR — ihtiyaca göre değiştirin
TARGET_SR       = 16000   # Hedef sample rate (Hz)
TARGET_DURATION = 2.0     # Hedef süre (saniye)  ← ortalama "Hey Pakize" süresi
TARGET_SAMPLES  = int(TARGET_SR * TARGET_DURATION)

INPUT_DIRS = {
    "positive": Path("data/positive"),
    "negative": Path("data/negative"),
}
OUTPUT_BASE = Path("processed")
# ─────────────────────────────────────────────


def normalize_audio(file_path: Path, out_path: Path):
    """
    Bir WAV dosyasını yükler, TARGET_SR'a çevirir,
    TARGET_SAMPLES uzunluğuna pad/crop eder ve kaydeder.
    """
    # Yükle — librosa otomatik olarak mono'ya çevirir ve float32 döner
    try:
        y, sr = librosa.load(file_path, sr=TARGET_SR, mono=True)
    except Exception as e:
        print(f"  [HATA] {file_path.name} yüklenemedi: {e}")
        return False

    # Normalize et (amplitude -1 ile 1 arasına çek)
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))

    # Pad veya Crop
    if len(y) < TARGET_SAMPLES:
        # Kısa → sona sıfır ekle (zero-padding)
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode="constant")
    else:
        # Uzun → başından kes (cropping)
        y = y[:TARGET_SAMPLES]

    # Kaydet
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), y, TARGET_SR)
    return True


def main():
    print("=" * 55)
    print("  Hey Pakize — Veri Ön İşleme (preprocess.py)")
    print("=" * 55)
    print(f"  Hedef Sample Rate : {TARGET_SR} Hz")
    print(f"  Hedef Süre        : {TARGET_DURATION} sn ({TARGET_SAMPLES} örnek)")
    print()

    total_ok = 0
    total_fail = 0

    for label, input_dir in INPUT_DIRS.items():
        if not input_dir.exists():
            print(f"[UYARI] Klasör bulunamadı: {input_dir}  — atlanıyor.")
            continue

        wav_files = list(input_dir.glob("**/*.wav")) + list(input_dir.glob("**/*.WAV"))
        print(f"[{label.upper()}] {len(wav_files)} dosya bulundu → {input_dir}")

        out_dir = OUTPUT_BASE / label

        for wav in wav_files:
            out_path = out_dir / wav.name
            ok = normalize_audio(wav, out_path)
            if ok:
                total_ok += 1
                print(f"  ✓ {wav.name}")
            else:
                total_fail += 1

    print()
    print(f"Tamamlandı. Başarılı: {total_ok} | Başarısız: {total_fail}")
    print(f"Normalize edilmiş dosyalar: {OUTPUT_BASE}/")


if __name__ == "__main__":
    main()
