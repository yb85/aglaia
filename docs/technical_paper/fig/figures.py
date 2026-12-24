"""All figures of the paper, from data/*.pkl (see record.py) and closed forms.

    uv run python docs/technical_paper/fig/figures.py
"""
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from aglaia.processors.lm_solver import _rodrigues
from aglaia.processors.PageDewarper import PageDewarper
from aglaia.processors.sheet_models import arclength_x, cylindrical_z

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6,
                     "mathtext.fontset": "cm", "legend.frameon": False,
                     "legend.fontsize": 8, "savefig.dpi": 200})
BLUE, RED, GOLD, GREEN, GREY = "#0b4f8a", "#c92a2a", "#c98a00", "#2b8a3e", "#868e96"


def load(name):
    with open(HERE / "data" / f"{name}.pkl", "rb") as fh:
        return pickle.load(fh)


def save(f, name):
    f.savefig(HERE / name, bbox_inches="tight", pad_inches=0.03)
    plt.close(f)


def grid(ax):
    ax.grid(True, lw=0.3, color="#ccc")


P, C = load("curl_default"), load("centred_layout")
H, W = P["small"].shape[:2]
HALF = max(H, W) / 2
to_px = lambda u: np.asarray(u) * HALF + [W / 2, H / 2]
G = P["n_glob"]
S = len(P["span_counts"])


def params(d, x):
    """(r, t, alpha, beta, c, f) of a stage-1 vector: the focal is last."""
    return x[:3], x[3:6], x[6], x[7], x[8:10], np.exp(x[d["n_glob"] - 1])


# ── 1. input and output ────────────────────────────────────────────────────
f, ax = plt.subplots(1, 2, figsize=(6.4, 4.5))
for a, im, t in zip(ax, (P["image"], P["output"]), ("input: the page crop", "output: the flat page")):
    a.imshow(im[::2, ::2], cmap="gray", vmin=0, vmax=255)
    a.set_title(t, fontsize=9)
    a.set_xticks([])
    a.set_yticks([])
save(f, "pages.png")

# ── 2. the fitted camera and sheet, seen from above ────────────────────────
r, t, al, be, c0, foc = params(P, P["x"])
R = _rodrigues(r)
xs = np.linspace(0, P["x"][G - 2] + 0.12, 200)
ym = 0.9
Q = (R @ np.stack([xs, np.full_like(xs, ym), cylindrical_z(xs, al, be, soft_clip=True)])).T + t
f, ax = plt.subplots(figsize=(6.2, 2.9))
ax.plot(Q[:, 2], Q[:, 0], color=RED, lw=2, label="the sheet, cut at one page height")
flat = (R @ np.stack([xs, np.full_like(xs, ym), 0 * xs])).T + t
ax.plot(flat[:, 2], flat[:, 0], color=GREY, lw=0.8, ls="--", label="the page plane $z=0$")
fi = foc * 0.35
ax.plot([fi, fi], [-0.12, 0.52], color=BLUE, lw=1.4, label="image plane (drawn closer than $f$)")
for k in np.linspace(5, 190, 7).astype(int):
    ax.plot([0, Q[k, 2]], [0, Q[k, 0]], color=GOLD, lw=0.6)
    ax.plot(fi, Q[k, 0] * fi / Q[k, 2], "o", color=BLUE, ms=3)
    ax.plot(Q[k, 2], Q[k, 0], "o", color=RED, ms=3)
ax.axhline(0, color="k", lw=0.5, ls=":")
ax.text(0.03, -0.08, "camera centre", fontsize=8)
ax.text(2.3, -0.05, "optical axis", fontsize=8)
ax.plot(0, 0, "ks", ms=4)
ax.set_xlabel("depth $p_3$ (page units)")
ax.set_ylabel("$p_1$ (page units)")
ax.set_aspect("equal")
ax.set_xlim(-0.1, 4.6)
ax.set_ylim(1.5, -0.3)
ax.legend(loc="lower left", fontsize=7.5)
save(f, "camera.svg")

# ── 3. the height profile ──────────────────────────────────────────────────
x = np.linspace(0, 1.3, 300)
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
ax[0].plot(x, x**3 - 2 * x**2 + x, color=BLUE, label=r"$\varphi_0(x)=x(1-x)^2$, slope 1 at $x=0$")
ax[0].plot(x, x**3 - x**2, color=RED, ls="--", label=r"$\varphi_1(x)=x^2(x-1)$, slope 1 at $x=1$")
ax[0].axhline(0, color="k", lw=0.4)
ax[0].axvline(1, color="k", lw=0.4, ls=":")
ax[0].legend(fontsize=7.5, loc="upper left")
ax[0].set_ylim(-0.2, 0.85)
ax[0].set_title("the two cubic shapes", fontsize=9)
for d, ls in ((0.10, "-"), (0.20, "--"), (0.40, ":")):
    ax[1].plot(x, np.exp(-x / d), color=GREEN, ls=ls, label=f"$d={d:.2f}$")
ax[1].legend()
ax[1].set_title(r"the binding shape $e^{-|x-x_0|/d}$, $x_0=0$", fontsize=9)
for a in ax:
    a.set_xlabel("page abscissa $x$")
    grid(a)
f.tight_layout()
save(f, "sheet.svg")

# ── 4. the evidence on the crop ────────────────────────────────────────────
f, ax = plt.subplots(1, 2, figsize=(6.4, 4.6))
for a in ax:
    a.imshow(P["small"], cmap="gray", vmin=-350, vmax=255)
    a.set_xticks([])
    a.set_yticks([])
u = to_px(P["dst"][1:])
ax[0].plot(u[:, 0], u[:, 1], ".", ms=1.6, color=BLUE)
an = P["anchors"]
q = to_px(an["dst"])
for m, mk, col in ((0, "s", RED), (1, "D", GOLD)):
    k = an["margin"] == m
    ax[0].plot(q[k, 0], q[k, 1], mk, ms=3.2, mfc="none", mew=0.9, color=col)
ax[0].set_title("keypoints of the lines, and margin ends", fontsize=9)
gl = P["glyphs"]
g = to_px(gl["pts"])
sc = ax[1].scatter(g[:, 0], g[:, 1], c=100 * (np.exp(gl["width"] - gl["width"].max()) - 1),
                   s=70, cmap="viridis", edgecolor="k", lw=0.4)
cb = f.colorbar(sc, ax=ax[1], fraction=0.05, pad=0.02)
cb.set_label("letter width, % from the largest", fontsize=8)
ax[1].set_title("letter widths on the grid of cells", fontsize=9)
save(f, "evidence.png")

# ── 5. what fixes the focal ────────────────────────────────────────────────
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
STYLE = {"lines": ("text lines alone", GREY, ":"), "letters": ("lines + letter sizes", GREEN, "--"),
         "margins": ("lines + margins", GOLD, "-."), "all": ("lines + margins + letters", BLUE, "-")}
for a, d, title in zip(ax, (P, C), ("justified page", "centred page (no margin)")):
    for key, (lab, col, ls) in STYLE.items():
        if key in d["profile"]:
            cost = d["profile"][key][0]
            a.plot(d["fs"] / d["f_true"], (cost - cost.min()) / d["unit"] + 0.1, color=col, ls=ls, label=lab)
    a.axvline(1, color="k", lw=0.6)
    a.set_yscale("log")
    a.set_xlabel("focal held at $f$, divided by the true focal")
    a.set_title(title, fontsize=9)
    grid(a)
ax[0].set_ylabel("cost above its minimum, in $\\nu$, plus 0.1")
ax[0].set_ylim(0.08, 5e4)
handles, labels = ax[0].get_legend_handles_labels()
ax[1].legend(handles, labels, fontsize=7.5, loc="upper left")
f.tight_layout()
save(f, "focal.svg")

# ── 6. the robust loss ─────────────────────────────────────────────────────
e = np.linspace(-6, 6, 400)
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
ax[0].plot(e, e**2, color=GREY, ls="--", label="square $e^2$")
ax[0].plot(e, 2 * (np.sqrt(1 + e**2) - 1), color=BLUE, label=r"$\rho(e^2)$")
ax[0].set_ylim(0, 14)
ax[0].set_ylabel(r"loss, in $\delta^2$")
ax[1].plot(e, 1 / np.sqrt(1 + e**2), color=BLUE, label=r"weight $\rho'(e^2)$")
ax[1].set_ylim(0, 1.1)
for a in ax:
    a.set_xlabel(r"error $e/\delta$")
    a.legend()
    grid(a)
f.tight_layout()
save(f, "loss.svg")

# ── 7. the worked example ──────────────────────────────────────────────────
X = np.array([1.0, 2.0, 4.0])
OBS = X / (1 + 0.5 * X)


def cost(a, b):
    return ((a * X / (1 + b * X) - OBS) ** 2).sum()


def walk(p, lam, n):
    p, path, tried = np.array(p, float), [np.array(p, float)], []
    for _ in range(n):
        d = 1 + p[1] * X
        res = p[0] * X / d - OBS
        J = np.stack([X / d, -p[0] * X**2 / d**2], 1)
        A = J.T @ J
        step = -np.linalg.solve(A + (lam or 0) * np.diag(np.diag(A)), J.T @ res)
        if lam is None or cost(*(p + step)) < cost(*p):
            p = p + step
            path.append(p)
            lam = lam and lam / 3
        else:
            tried.append(p + step)
            lam *= 2.5
    return np.array(path), np.array(tried)


f, ax = plt.subplots(1, 2, figsize=(6.4, 3.0))
aa, bb = np.meshgrid(np.linspace(0, 3.6, 400), np.linspace(-0.1, 4.6, 400))
Z = sum((aa * v / (1 + bb * v) - o) ** 2 for v, o in zip(X, OBS))
ax[0].contour(aa, bb, Z, levels=np.geomspace(1e-3, 8, 10), colors=GREY, linewidths=0.6)
gn, _ = walk((1, 0), None, 7)
lm, no = walk((3, 3), 1e-3, 12)
ax[0].plot(*gn.T, "-o", color=GREEN, ms=3.5, lw=1, label="Gauss–Newton from $(1,0)$")
ax[0].plot(*lm.T, "-s", color=BLUE, ms=3.5, lw=1, label="LM from $(3,3)$")
ax[0].plot(1, 0.5, "*", color=RED, ms=11, zorder=5)
ax[0].set_xlabel("$a$")
ax[0].set_ylabel("$b$")
ax[0].set_ylim(-0.1, 4.6)
ax[0].legend(fontsize=7.5, loc="upper left")
bad, _ = walk((3, 3), None, 4)
ax[1].semilogy([max(cost(*p), 1e-16) for p in gn], "-o", color=GREEN, ms=3.5, lw=1, label="Gauss–Newton from $(1,0)$")
ax[1].semilogy([cost(*p) for p in bad], "--^", color=RED, ms=3.5, lw=1, label="Gauss–Newton from $(3,3)$")
lam, seq, p = 1e-3, [cost(3, 3)], np.array([3.0, 3.0])
for _ in range(9):
    d = 1 + p[1] * X
    res = p[0] * X / d - OBS
    J = np.stack([X / d, -p[0] * X**2 / d**2], 1)
    A = J.T @ J
    new = p - np.linalg.solve(A + lam * np.diag(np.diag(A)), J.T @ res)
    p, lam = (new, lam / 3) if cost(*new) < cost(*p) else (p, lam * 2.5)
    seq.append(cost(*p))
ax[1].semilogy(seq, "-s", color=BLUE, ms=3.5, lw=1, label="LM from $(3,3)$")
ax[1].set_ylim(1e-17, 1e7)
ax[1].set_xlabel("iteration")
ax[1].set_ylabel("cost $E$")
ax[1].legend(fontsize=7.5, loc="upper right")
grid(ax[1])
f.tight_layout()
save(f, "toy.svg")

# ── 8. the pattern of the normal matrix ────────────────────────────────────
g_, s_, n_ = 5, 4, 5
D = g_ + s_ + s_ * n_
A = np.zeros((D, D))
A[:g_] = A[:, :g_] = 1
line = np.repeat(np.arange(s_), n_)
A[range(g_, D), range(g_, D)] = 2
A[g_ + line, g_ + s_ + np.arange(s_ * n_)] = A[g_ + s_ + np.arange(s_ * n_), g_ + line] = 2
order = list(range(g_)) + [j for i in range(s_) for j in [g_ + i] + list(g_ + s_ + i * n_ + np.arange(n_))]
f, ax = plt.subplots(1, 2, figsize=(6.2, 3.1))
cm = matplotlib.colors.ListedColormap(["white", "#a9c4dd", RED])
for a, M, title in ((ax[0], A, "order of the code: globals, $y_i$, $x_{ij}$"),
                    (ax[1], A[np.ix_(order, order)], "the same, sorted line by line")):
    a.imshow(M, cmap=cm)
    a.set_xticks(np.arange(-0.5, D), [])
    a.set_yticks(np.arange(-0.5, D), [])
    a.tick_params(length=0)
    a.grid(True, lw=0.25, color="#ddd")
    a.set_title(title, fontsize=9)
f.tight_layout()
save(f, "pattern.svg")

# ── 9. one real solve ──────────────────────────────────────────────────────
f, ax = plt.subplots(1, 3, figsize=(6.6, 2.4))
tr = P["traces"][0]
best, lam, bests, lams, ok = tr[0], 1e-3, [tr[0]], [1e-3], [True]
for v in tr[1:]:
    good = v < best
    best, lam = (v, max(lam / 3, 1e-12)) if good else (best, lam * 2.5)
    bests.append(best)
    lams.append(lam)
    ok.append(good)
n, ok, tr = np.arange(len(tr)), np.array(ok), np.array(tr)
ax[0].semilogy(n, bests, color=BLUE, lw=1.2, label="cost kept")
ax[0].plot(n[~ok], tr[~ok], "x", color=RED, ms=4, label="rejected step")
ax[0].set_ylabel("cost $E$")
ax[0].set_ylim(2e-3, 1)
ax[0].legend(fontsize=7)
ax[1].semilogy(n, lams, color=BLUE, lw=1.2, drawstyle="steps-post")
ax[1].set_ylabel(r"damping $\lambda$")
kept = P["path"][np.array([np.flatnonzero(ok[:i + 1])[-1] for i in n])]
ax[2].plot(n, kept[:, 5], color=BLUE, lw=1.2)
ax[2].set_ylabel("camera depth $t_3$")
for a in ax:
    a.set_xlabel("iteration")
    grid(a)
f.tight_layout()
save(f, "solve.svg")
print("solve: accepted", int(ok[1:].sum()), "rejected", int((~ok).sum()),
      "cost at 10, 20, 60:", bests[10], bests[20], bests[-1], "lambda max/min", max(lams), min(lams))

# ── 10. residuals before and after ─────────────────────────────────────────
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
xp = to_px(P["dst"][1:])[:, 0]
for a, key, title in ((ax[0], "start", "start"), (ax[1], "end", "after the first stage")):
    ey = P[key]["lines"][1][1:] * HALF
    a.plot(xp, ey, ".", ms=2, color=BLUE)
    a.axhline(0, color="k", lw=0.5)
    a.set_title(f"{title}: RMS {np.sqrt(np.mean(ey ** 2)):.2f} px", fontsize=9)
    a.set_xlabel("position across the page (analysis px)")
    grid(a)
ax[0].set_ylabel("vertical error of a keypoint (px)")
f.tight_layout()
save(f, "residuals.svg")

# ── 11. letter sizes, measured and predicted ───────────────────────────────
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
for a, key, title in ((ax[0], "start", "start: a flat page"), (ax[1], "end", "after the first stage")):
    z = P[key]["glyph_geo"]
    pred = np.log(z[8] / (z[9] * np.sqrt(1 + z[7] ** 2)))
    d = gl["width"] - pred
    a.plot(z[4], 100 * (gl["width"] - np.median(d) - np.median(pred)), "o", ms=3.5, mfc="none", color=BLUE, label="measured")
    a.plot(z[4], 100 * (pred - np.median(pred)), "x", ms=4, color=RED, label="predicted")
    a.set_title(title, fontsize=9)
    a.set_xlabel("page abscissa $x$ of the cell")
    grid(a)
ax[0].set_ylabel("ln(letter width), × 100, centred")
ax[1].legend()
f.tight_layout()
save(f, "letters.svg")

# ── 12. the output grid ────────────────────────────────────────────────────
rp = P["stamp"]
src_h, src_w = rp["src_shape"]
pad = rp["pad_px"]
mx, my, *_ = PageDewarper._replay_sample_map((src_h - 2 * pad, src_w - 2 * pad), rp, coarse=True)
k = W / src_w                       # padded input px -> analysis px
f, ax = plt.subplots(1, 2, figsize=(6.6, 3.9), width_ratios=(1, 1.2), layout="constrained")
ax[0].imshow(P["small"], cmap="gray", vmin=-350, vmax=255)
for i in np.linspace(0, mx.shape[0] - 1, 24).astype(int):
    ax[0].plot(k * mx[i], k * my[i], color=BLUE, lw=0.6)
for j in np.linspace(0, mx.shape[1] - 1, 17).astype(int):
    ax[0].plot(k * mx[:, j], k * my[:, j], color=RED, lw=0.6)
ax[0].set_xlim(0, W)
ax[0].set_ylim(H, 0)
ax[0].set_xticks([])
ax[0].set_yticks([])
ax[0].set_title("a square grid of the output,\nseen on the padded input", fontsize=9)
pw = rp["page_dims"][0]
arcx, arcs = arclength_x(np.array(rp["params"]), pw, x_support=rp["x_support"], soft_clip=rp["soft_clip"])
ax[1].plot(arcx, arcs - arcx, color=BLUE)
ax[1].set_xlabel("page abscissa $x$")
ax[1].set_ylabel("arc length minus abscissa, $s(x)-x$")
ax[1].set_box_aspect(0.85)
grid(ax[1])
save(f, "map.png")
print("arc length", arcs[-1], "page dims", rp["page_dims"], "support", rp["x_support"], "output", P["output"].shape)
