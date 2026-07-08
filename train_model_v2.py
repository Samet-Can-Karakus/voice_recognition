

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                              ConfusionMatrixDisplay, roc_curve, auc, f1_score)
from sklearn.pipeline import Pipeline

# ─────────────────────────────────────────────
CSV_PATH    = Path("features.csv")
MODEL_PATH  = Path("wake_word_model.pkl")
SCALER_PATH = Path("scaler.pkl")
RANDOM_STATE = 42
TEST_SIZE    = 0.20
# ─────────────────────────────────────────────

MODELS = {
    "SVM (RBF)": SVC(
        kernel="rbf", C=10, gamma="scale",
        class_weight="balanced",
        probability=True, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=None,
        class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05,
        max_depth=4, random_state=RANDOM_STATE
    ),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(128, 64),
        max_iter=500, random_state=RANDOM_STATE,
        early_stopping=True, validation_fraction=0.1
    ),
}


def find_best_threshold(model, scaler, X_val, y_val):
    """F1 skorunu maksimize eden threshold'u bulur."""
    X_val_s = scaler.transform(X_val)
    probas   = model.predict_proba(X_val_s)[:, 1]
    best_thr, best_f1 = 0.5, 0.0
    for thr in np.arange(0.30, 0.91, 0.05):
        preds = (probas >= thr).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return round(float(best_thr), 2), round(float(best_f1), 4)


def main():
    print("=" * 60)
    print("  Hey Pakize — Model Karşılaştırma & Eğitim v2")
    print("=" * 60)

    # ── Veri yükle ────────────────────────────────────────────────
    df = pd.read_csv(CSV_PATH)
    feature_cols = [c for c in df.columns if c not in ("dosya_adi", "label")]
    X = df[feature_cols].values
    y = df["label"].values

    pos, neg = (y==1).sum(), (y==0).sum()
    print(f"\nVeri seti: {len(X)} örnek | {len(feature_cols)} özellik")
    print(f"  Pozitif: {pos}  |  Negatif: {neg}  |  Oran: 1:{neg/pos:.1f}")

    # ── Bölme ─────────────────────────────────────────────────────
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.15,
        random_state=RANDOM_STATE, stratify=y_trainval)

    print(f"\nTrain: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # ── Scaler ────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    # ── Model karşılaştırması ─────────────────────────────────────
    print("\n" + "─" * 60)
    print(f"{'Model':<22} {'CV F1':>8} {'Val F1':>8} {'AUC':>8} {'Threshold':>10}")
    print("─" * 60)

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for name, model in MODELS.items():
        # CV F1
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", model)])
        cv_scores = cross_val_score(pipe, X_train, y_train,
                                     cv=cv, scoring="f1", n_jobs=-1)
        cv_f1 = cv_scores.mean()

        # Validation F1 + AUC
        model.fit(X_train_s, y_train)
        val_probas = model.predict_proba(X_val_s)[:, 1]
        best_thr, val_f1 = find_best_threshold(model, scaler, X_val, y_val)
        fpr, tpr, _ = roc_curve(y_val, val_probas)
        val_auc = auc(fpr, tpr)

        results[name] = {
            "model": model, "cv_f1": cv_f1,
            "val_f1": val_f1, "auc": val_auc, "threshold": best_thr
        }
        print(f"{name:<22} {cv_f1:>8.4f} {val_f1:>8.4f} {val_auc:>8.4f} {best_thr:>10.2f}")

    print("─" * 60)

    # ── En iyi modeli seç ─────────────────────────────────────────
    best_name = max(results, key=lambda k: results[k]["val_f1"])
    best      = results[best_name]
    best_model = best["model"]
    best_thr   = best["threshold"]

    print(f"\n🏆 En iyi model: {best_name}  (Val F1={best['val_f1']:.4f})")
    print(f"   Önerilen threshold: {best_thr:.2f}")

    # ── Test değerlendirmesi ──────────────────────────────────────
    print("\n── Test Seti Sonuçları ──────────────────────────────────")
    test_probas = best_model.predict_proba(X_test_s)[:, 1]
    y_test_pred = (test_probas >= best_thr).astype(int)
    print(classification_report(y_test, y_test_pred,
                                  target_names=["Negatif", "Hey Pakize"]))

    # ── Grafikler ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Model karşılaştırma
    model_names = list(results.keys())
    val_f1s = [results[n]["val_f1"] for n in model_names]
    colors = ["#a6e3a1" if n == best_name else "#89dceb" for n in model_names]
    axes[0].barh(model_names, val_f1s, color=colors)
    axes[0].set_xlabel("Validation F1")
    axes[0].set_title("Model Karşılaştırması")
    axes[0].set_xlim(0, 1)
    for i, v in enumerate(val_f1s):
        axes[0].text(v + 0.01, i, f"{v:.3f}", va="center")

    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_test_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Negatif", "Hey Pakize"])
    disp.plot(ax=axes[1], colorbar=False, cmap="Blues")
    axes[1].set_title(f"Confusion Matrix ({best_name})")

    # 3. ROC
    fpr, tpr, thresholds = roc_curve(y_test, test_probas)
    test_auc = auc(fpr, tpr)
    axes[2].plot(fpr, tpr, color="darkorange", lw=2,
                  label=f"AUC = {test_auc:.3f}")
    axes[2].plot([0,1],[0,1], "gray", linestyle="--")
    # Seçilen threshold noktasını işaretle
    idx = np.argmin(np.abs(thresholds - best_thr))
    axes[2].scatter(fpr[idx], tpr[idx], s=100, color="red",
                     zorder=5, label=f"Thr={best_thr:.2f}")
    axes[2].set_xlabel("False Positive Rate")
    axes[2].set_ylabel("True Positive Rate")
    axes[2].set_title("ROC Eğrisi (Test)")
    axes[2].legend()

    plt.suptitle(f"Hey Pakize Wake Word — {best_name}", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig("evaluation_plots.png", dpi=150, bbox_inches="tight")
    print("\nGrafikler kaydedildi: evaluation_plots.png")

    # ── Threshold bilgisini modele göm ───────────────────────────
    # realtime_inference_v2.py otomatik okuyabilsin diye
    metadata = {
        "model": best_model,
        "threshold": best_thr,
        "model_name": best_name,
        "feature_cols": feature_cols,
    }
    joblib.dump(metadata, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print(f"\nModel kaydedildi : {MODEL_PATH}")
    print(f"Scaler kaydedildi: {SCALER_PATH}")
    print(f"\n✅ Eğitim tamamlandı!")
    print(f"   realtime_inference_v2.py'yi çalıştırmaya hazırsın.")
    print(f"   Önerilen threshold: {best_thr:.2f}  (arayüzden de ayarlayabilirsin)")


if __name__ == "__main__":
    main()
