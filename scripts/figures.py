#!/usr/bin/env python3
"""
Figures 1-3 of the report, from the outputs of scripts/report.py.

    python3 scripts/figures.py           # run from the repository root after report.py; writes out/fig1-3.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
R = json.load(open(os.path.join(OUT, "results.json")))
F = pd.read_csv(os.path.join(OUT, "facilities.csv"))
top = pd.read_csv(os.path.join(OUT, "top10.csv"))
g = np.load(os.path.join(OUT, "score_grid.npy"))
ex = np.load(os.path.join(OUT, "excluded.npy"))
tr = lambda d: FuncFormatter(lambda v, _: f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", "."))

# ---------------------------------------------------------------- Figure 1: model stages
plt.rcParams.update({"font.family": "DejaVu Sans"})
steps = [("1. Izgara", "Türkiye ~1 km\nhücrelere bölünür"),
         ("2. Ölçütler", "6 açık veri\nkatmanı aynı\nızgaraya taşınır"),
         ("3. Kesin eleme", "Eğim >15° veya\nkorunan alan\nelenir"),
         ("4. Puanlama", "Min-maks\nölçekleme,\nağırlıklı toplam"),
         ("5. Karar", "Türkiye içi\nyüzdelik ve\n50 km komşu farkı"),
         ("6. Uygulama", "Mevcut veri\nmerkezleri ve\nen iyi adaylar")]
fig, ax = plt.subplots(figsize=(17, 4), dpi=100)
ax.set_xlim(0, 17); ax.set_ylim(0, 4); ax.axis("off")
for i, (t, b) in enumerate(steps):
    x = 0.2 + i * 2.84
    ax.add_patch(FancyBboxPatch((x, 0.5), 2.5, 3.0, boxstyle="round,pad=0,rounding_size=0.2",
                                fc="#edf2f7" if i % 2 == 0 else "#f4f4f4", ec="#2f4a66", lw=2))
    ax.text(x + 1.25, 2.95, t, ha="center", va="center", fontsize=14, weight="bold", color="#1b2733")
    ax.text(x + 1.25, 1.65, b, ha="center", va="center", fontsize=12.5, color="#1b2733")
    if i < 5:
        ax.annotate("", xy=(x + 2.8, 2.0), xytext=(x + 2.52, 2.0),
                    arrowprops=dict(arrowstyle="-|>", color="#2f4a66", lw=2, mutation_scale=20))
fig.savefig(os.path.join(OUT, "fig1.png"), bbox_inches="tight", dpi=100)
plt.close(fig)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"]})

# ---------------------------------------------------------------- Figure 2: score distribution and thresholds
p60, p90 = R["national"]["score_p60"], R["national"]["score_p90"]
fig, ax = plt.subplots(figsize=(8, 3.2), dpi=200)
ax.hist(g[~np.isnan(g)], bins=np.arange(40, 82.5, 0.5), color="#85b8f2")
sc = F.score.dropna()
ax.vlines(sc, -4500, -500, color="#f07b30", lw=1.5, label="Mevcut veri merkezlerinin puanları")
top_y = ax.get_ylim()[1]
for v, lab, y in [(p60, "60. yüzdelik", 0.95), (p90, "90. yüzdelik", 0.78)]:
    ax.axvline(v, color="#666", ls="--", lw=1.5)
    ax.text(v + 0.3, top_y * y, f"{lab}: " + f"{v:.1f}".replace(".", ","), fontsize=10, va="top")
ax.set_ylim(-4500, top_y)
ax.set_xlim(39, 84)
ax.set_xlabel("Uygunluk puanı"); ax.set_ylabel("Hücre sayısı")
ax.yaxis.set_major_formatter(tr(0)); ax.set_yticks([0, 10000, 20000, 30000])
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", frameon=False, fontsize=10)
fig.savefig(os.path.join(OUT, "fig2.png"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3: suitability map
ext = (25.5, 45.0, 35.5, 42.5)
fig, ax = plt.subplots(figsize=(10, 4.4), dpi=200)
im = ax.imshow(g, extent=ext, cmap="Blues", interpolation="nearest")
ax.imshow(np.where(ex, 1, np.nan), extent=ext, cmap=ListedColormap(["#cccccc"]), interpolation="nearest")
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("Uygunluk puanı (0-100)")
style = [("SUBOPTIMAL", "v", "#f07b30", "white", "zayıf"), ("ACCEPTABLE", "o", "#f0a000", "white", "kabul edilebilir"),
         ("OPTIMAL", "D", "#1a8a1a", "white", "optimal"), ("NO DATA", "s", "white", "black", "veri yok")]
for v, mk, fc, ec, lab in style:
    x = F[F.verdict == v]
    ax.scatter(x.lon, x.lat, marker=mk, s=40, c=fc, edgecolors=ec, linewidths=0.8, zorder=3,
               label=f"Veri merkezi: {lab} ({len(x)})")
ax.scatter(top.lon, top.lat, marker="*", s=170, c="#e84a4a", edgecolors="white", linewidths=0.8, zorder=4,
           label="En iyi 10 aday (Tablo 6 sırasıyla)")
for r in top.itertuples():
    ax.annotate(str(r.Sıra), (r.lon, r.lat), xytext=(5, 6), textcoords="offset points", fontsize=11,
                weight="bold", zorder=5, path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
ax.scatter([], [], marker="s", s=60, c="#cccccc", label="Kesin eleme (eğim >15° veya korunan alan)")
ax.set_xlim(25.6, 45); ax.set_ylim(35.7, 42.5)
ax.set_xlabel("Boylam (°D)"); ax.set_ylabel("Enlem (°K)")
ax.xaxis.set_major_formatter(tr(1)); ax.set_xticks(np.arange(27.5, 45.1, 2.5))
handles, labels = ax.get_legend_handles_labels()
order = [0, 1, 2, 3, 4, 5]  # zayıf, kabul, optimal, veri yok, aday, eleme
ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
          bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=10)
fig.savefig(os.path.join(OUT, "fig3.png"), bbox_inches="tight")
plt.close(fig)
print("figures written to", OUT)
