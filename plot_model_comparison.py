
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── Veriler (train_model_v2.py çıktısından) ──
models     = ["MLP", "Random Forest", "Gradient Boosting", "SVM (RBF)"]
cv_f1      = [0.6090, 0.8263, 0.8713, 0.8220]
val_f1     = [0.8000, 0.8286, 0.8525, 0.8889]
auc_scores = [0.8220, 0.9571, 0.9638, 0.9288]

x = np.arange(len(models))
bar_w = 0.26

fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor("#F7F9FC")
ax.set_facecolor("#F7F9FC")

# ── Barlar ──
b1 = ax.barh(x - bar_w, cv_f1,  height=bar_w, color="#4A90D9", label="CV F1",       zorder=3)
b2 = ax.barh(x,          val_f1, height=bar_w, color="#2ECC71", label="Val F1",      zorder=3)
b3 = ax.barh(x + bar_w, auc_scores, height=bar_w, color="#E67E22", label="AUC",     zorder=3)

# ── Değer etiketleri ──
for bars in [b1, b2, b3]:
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{w:.3f}", va="center", ha="left", fontsize=9.5,
                fontweight="bold", color="#333333")

# ── En iyi modeli vurgula ──
best_idx = models.index("SVM (RBF)")
ax.axhspan(best_idx - bar_w * 1.8, best_idx + bar_w * 1.8,
           color="#D5EAF5", alpha=0.5, zorder=1, label="En iyi model")
ax.annotate("★ En İyi", xy=(0.895, best_idx),
            fontsize=10, color="#1A5276", fontweight="bold",
            va="center")

# ── Izgara & eksenler ──
ax.set_xlim(0, 1.08)
ax.set_xlabel("Skor", fontsize=12)
ax.set_title("Model Karşılaştırması — CV F1 / Validation F1 / AUC",
             fontsize=13, fontweight="bold", pad=14)
ax.set_yticks(x)
ax.set_yticklabels(models, fontsize=11)
ax.xaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
ax.set_axisbelow(True)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

# Referans çizgisi 0.90
ax.axvline(0.90, color="#C0392B", linewidth=1.2,
           linestyle=":", alpha=0.7, label="0.90 referansı")

ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=180, bbox_inches="tight")
print("Kaydedildi: model_comparison.png")
