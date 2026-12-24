"""Run the real PageRectifier on synthetic pages and record its solves.

    uv run python docs/technical_paper/fig/record.py SCENE     # data/SCENE.pkl + checks
    uv run python docs/technical_paper/fig/record.py --table SCENE   # data/SCENE.json

The scenes are those of scripts/geometry_harness.py: rendered text, known
camera, known surface. No real page is used. The checks compare one step of
the structured solver with a dense solve, and its gradient with finite
differences.
"""
import dataclasses
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import geometry_harness as gh
from aglaia.processors import lm_solver as lm
from aglaia.processors.PageRectifier import PageRectifier

DATA = HERE / "data"


def scene(name):
    return next(s for s in gh.default_scenes() if s.name == name)


def table(name):
    """Accuracy of the joint fit and of the two-step method on one scene."""
    sc, row = scene(name), {"scene": name}
    rend = gh.render(sc)
    for key, pipeline in (("joint", "book_curved_joint"), ("pair", "book_curved_x2")):
        buf, recs = gh.run_steps(rend.image, rend.dpi, sc.page_side,
                                 gh.pipeline_steps(pipeline), pp=rend.pp)
        err = gh.score_geometry(rend, recs, buf.buffer.shape[:2])["all"]
        row[key] = {"rms": err["rms"], "max": err["max"]}
        meta = recs[-1].meta
        if key == "joint":
            row["mode"] = meta.get("rectify_mode")
            rp = meta["replay_params"]
            if row["mode"] == "joint":
                row["f_ratio"] = (rp["focal_length"] * max(rp["src_shape"]) / 2
                                  / (sc.dpi / 25.4 * sc.distance_mm))
                row["spine"] = rp["spine"] is not None
    (DATA / f"{name}.json").write_text(json.dumps(row))
    print(row)


def dense_system(ob, p, pinned=(8, 9)):
    """The full normal matrix and gradient, assembled from the blocks."""
    G, S, N = ob.n_glob, len(ob.span_counts), sum(ob.span_counts)
    U, gg, a, gy, WY, b, c, gx, WX = ob.linearise(ob.evaluate(p))
    H = np.zeros((G + S + N,) * 2)
    line = np.repeat(np.arange(S), ob.span_counts)
    H[:G, :G] = U
    H[G:G + S, G:G + S] = np.diag(a)
    H[G + S:, G + S:] = np.diag(c)
    H[:G, G:G + S], H[G:G + S, :G] = WY, WY.T
    H[:G, G + S:], H[G + S:, :G] = WX, WX.T
    k = G + S + np.arange(N)
    H[G + line, k] = H[k, G + line] = b
    g = np.r_[gg, gy, gx]
    for i in pinned:
        H[i] = H[:, i] = 0.0
        H[i, i], g[i] = 1.0, 0.0
    return H, g


def record(name):
    sc = scene(name)
    rend = gh.render(sc)
    log, contexts, current = [], [], []
    minimize, evaluate = lm.minimize, lm.Objective.evaluate
    build = PageRectifier._build_dewarp_problem

    def spy_evaluate(self, p, near=None):
        v = evaluate(self, p, near)
        current.append((v.cost, np.array(p)))
        return v

    def spy_minimize(obj, x0, **kw):
        current.clear()
        t = time.perf_counter()
        fit = minimize(obj, x0, **kw)
        log.append({"obj": obj, "x0": np.array(x0), "fit": fit,
                    "trace": list(current), "ms": 1e3 * (time.perf_counter() - t)})
        return fit

    def spy_build(self, img_buf):
        out = build(self, img_buf)
        contexts.append(out[0])
        return out

    lm.Objective.evaluate, lm.minimize = spy_evaluate, spy_minimize
    PageRectifier._build_dewarp_problem = spy_build
    buf, recs = gh.run_steps(rend.image, rend.dpi, sc.page_side,
                             gh.pipeline_steps("book_curved_joint"), pp=rend.pp)
    lm.Objective.evaluate, lm.minimize = evaluate, minimize
    PageRectifier._build_dewarp_problem = build
    c, meta = contexts[-1], recs[-1].meta
    first = log[0]
    ob, x0, x = first["obj"], first["x0"], first["fit"].x
    unit = PageRectifier._cost_unit(c)
    f_true = 2 * sc.dpi / 25.4 * sc.distance_mm / max(c.img.shape[:2])
    print("mode", meta["rectify_mode"], "f/f_true", meta["rectify_focal"] / f_true)
    for d in log:
        cost = [t[0] for t in d["trace"]]
        accepted = int(np.sum(np.diff(np.minimum.accumulate(cost)) < 0))
        print(f"  solve: {d['obj'].n_glob} globals, {d['fit'].iterations} iterations, "
              f"{accepted} accepted, cost {cost[0]:.3e} -> {d['fit'].fun:.3e}, {d['ms']:.0f} ms")

    # -- checks of the text's formulas on the code --------------------------
    H, g = dense_system(ob, x0)
    damped = H + 1e-3 * np.diag(np.where(np.isin(np.arange(len(g)), (8, 9)), 0, np.diag(H)))
    t = time.perf_counter()
    step = -np.linalg.solve(damped, g)
    t_dense = 1e3 * (time.perf_counter() - t)
    got = first["trace"][1][1] - x0
    print(f"  dense step vs solver: {np.linalg.norm(step - got) / np.linalg.norm(step):.1e} "
          f"relative, size {len(g)}, dense {t_dense:.1f} ms, one LM iteration "
          f"{first['ms'] / first['fit'].iterations:.2f} ms")
    q = np.random.default_rng(0).normal(size=len(g))
    q[8:10] = 0
    q /= np.linalg.norm(q)
    fd = (ob(x0 + 1e-6 * q) - ob(x0 - 1e-6 * q)) / 2e-6
    print(f"  gradient: finite differences {fd:.8g}, formula {2 * g @ q:.8g}")

    # Reduced system at the solution: the direction the data does not see.
    H1, _ = dense_system(ob, x)
    G = ob.n_glob
    keep = [i for i in range(G) if i not in (8, 9)]
    Sc = H1[:G, :G] - H1[:G, G:] @ np.linalg.solve(H1[G:, G:], H1[G:, :G])
    val, vec = np.linalg.eigh(Sc[np.ix_(keep, keep)])
    print("  eigenvalues of the reduced matrix", np.array2string(val, precision=2))
    print("  weakest direction", np.round(vec[:, 0], 3))
    print("  solution         ", np.round(x[keep], 3))

    # -- cost against a fixed focal, for each set of evidence ----------------
    nm = c.anchors.n_margin if c.anchors is not None else 0
    plain = np.r_[x[:10], x[10 + nm + 1:]]
    with_m = np.r_[x[:10 + nm], x[10 + nm + 1:]]
    sets = [("lines", None, None, plain), ("letters", None, c.glyphs, plain)]
    if nm:
        sets += [("margins", c.anchors, None, with_m), ("all", c.anchors, c.glyphs, with_m)]
    fs, f1, profile = f_true * np.exp(np.linspace(-0.55, 0.45, 21)), ob.focal_of(x), {}
    mid = int(np.argmin(abs(fs - f1)))
    for key, anchors, glyphs, start in sets:
        cost, pitch = np.zeros(len(fs)), np.zeros(len(fs))
        for order in (range(mid, len(fs)), range(mid - 1, -1, -1)):
            p, f = start, f1
            for i in order:
                p = p.copy()
                p[5] *= fs[i] / f
                f = fs[i]
                o = lm.Objective(ob.span_counts, c.dstpoints, focal=f, anchors=anchors,
                                 glyphs=glyphs, huber_delta=0.005, weights=c.weights,
                                 n_cam=10, fixed_pp=True, soft_clip=c.soft_clip)
                r = minimize(o, p, max_iterations=600, cost_tolerance=1e-9)
                p, cost[i], pitch[i] = r.x, r.fun, np.degrees(r.x[0])
        profile[key] = (cost, pitch)
        print(f"  {key:8s}", np.round((cost - cost.min()) / unit, 1))

    def view(p):
        v = ob.evaluate(p)
        return {"lines": [np.array(a) for a in v.lines[:2]],
                "glyph_geo": v.glyphs[1] if ob.glyphs else None}

    as_dict = lambda o: None if o is None else dataclasses.asdict(o)
    DATA.mkdir(exist_ok=True)
    with open(DATA / f"{name}.pkl", "wb") as fh:
        pickle.dump({
            "f_true": f_true, "fs": fs, "profile": profile, "unit": unit,
            "span_counts": ob.span_counts, "x0": x0, "x": x, "n_glob": G,
            "traces": [[t[0] for t in d["trace"]] for d in log],
            "path": np.array([t[1][:G] for t in first["trace"]]),
            "dst": np.asarray(c.dstpoints).reshape(-1, 2), "small": c.small,
            "anchors": as_dict(c.anchors), "glyphs": as_dict(c.glyphs),
            "start": view(x0), "end": view(x), "stamp": meta["replay_params"],
            "image": rend.image, "output": buf.buffer, "pp": rend.pp}, fh)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    if sys.argv[1] == "--table":
        table(sys.argv[2])
    else:
        record(sys.argv[1])
