"""Fit window vs shown window: could a fading dot get a real position? (one-off, 2026-12-06)

Follow-up to fade_motion.py. A person has an AlignedUMAP position only in the windows whose fit they are in, so a
real position on both sides of every step means fitting each window one bin wider, on each side, than it shows:

  3 of 5   keep stage 08's 5-bin fits and show only the middle 3 bins (Steven's idea): no new layout
  7 bins   refit with 7-bin windows and keep showing 5: a scratch fit, cached in data/scoping/fit7_windows.npz
           (7.8 min; delete it to refit; nothing the pipeline reads is touched)

Either way some fitted people are hidden while the slider rests on a window. Per window:

  hidden             share of the fit that is not shown
  nb hidden          hidden share of a shown person's 15 nearest neighbours in the fit (= hidden if well mixed)
  clumped            hidden people with at least 60% hidden neighbours: territory of their own
  empty              cells of a 30 x 30 grid over the fit, with 3+ people, where at least 80% are hidden: map
                     area in use that would be empty at rest
  fidelity           7 bins only: share of a shown person's 15 nearest shown neighbours in 2-d that are among
                     their 15 nearest in the embedding. Not stage 08's logged number (0.357): its kneighbors()
                     call already leaves the person out and the code then drops the nearest neighbour too.

Then, for the 7-bin fit: motion of the shown people, and -- since its faders have a fitted position on both
sides -- how close stage 12's borrowed move comes to their fitted one. For 3 of 5: what happens to stage 09's
labels, which were found on all 5 bins.

Units: each window centred and scaled to RMS radius 1 over the people it shows.
Output: scoping/results/window_width.txt (stdout)
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import config  # noqa: E402
from util import save_npz_atomic  # noqa: E402

FIT7 = config.DATA_DIR / "scoping" / "fit7_windows.npz"
K = 15
NW, WB = config.N_WINDOWS, config.WINDOW_BINS
MIN_SIZE = {0: 39, 1: 76, 2: 158}  # stage 09's minimum cluster sizes for config.LABEL_TARGETS (its log)
EARLY = 15  # windows 0-14 hold the centuries-wide bins


def norm_shown(xy: np.ndarray, shown: np.ndarray) -> np.ndarray:
    c = xy[shown].mean(axis=0)
    return (xy - c) / np.sqrt(((xy[shown] - c) ** 2).sum(axis=1).mean())


def pct(parts: list[np.ndarray]) -> str:
    return "  ".join(f"{v:.3f}" for v in np.percentile(np.concatenate(parts), [50, 75, 90, 99]))


def hidden_stats(xy: np.ndarray, shown: np.ndarray) -> tuple[float, float, float, float]:
    """hidden, nb hidden, clumped, empty (see the docstring)."""
    nb = (~shown)[cKDTree(xy).query(xy, k=K + 1)[1][:, 1:]].mean(axis=1)
    g = np.floor((xy - xy.min(0)) / (np.ptp(xy, axis=0) + 1e-9) * 30).astype(int).clip(0, 29)
    cell = g[:, 0] * 30 + g[:, 1]
    n_all, n_hid = np.bincount(cell, minlength=900), np.bincount(cell[~shown], minlength=900)
    used = n_all >= 3
    clumped = (nb[~shown] >= 0.6).mean() if (~shown).any() else 0.0
    return (~shown).mean(), nb[shown].mean(), clumped, (n_hid[used] >= 0.8 * n_all[used]).mean()


def print_hidden(rows: list[tuple]) -> None:
    f = pd.DataFrame(rows, columns=["w", "hidden", "nb hidden", "clumped", "empty"])
    print(f.round(3).to_string(index=False))
    for name, m in ((f"windows 0-{EARLY - 1}", f.w < EARLY), (f"windows {EARLY}-{NW - 1}", f.w >= EARLY)):
        print(f"  {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in f[m].drop(columns="w").mean().items())
              + f"; empty at most {f[m]['empty'].max():.3f}")  # fmt: skip


def fit7(emb: np.ndarray, bins: np.ndarray) -> None:
    """Stage 08's call on windows of 7 bins (the 5 shown plus one on each side, clipped at the ends)."""
    import umap

    members = [np.flatnonzero((bins >= w - 1) & (bins < w + WB + 1)) for w in range(NW)]
    rel = []
    for a, b in zip(members, members[1:]):
        _, ia, ib = np.intersect1d(a, b, assume_unique=True, return_indices=True)
        rel.append({int(i): int(j) for i, j in zip(ia, ib)})
    t0 = time.monotonic()
    al = umap.AlignedUMAP(
        **config.UMAP_KW,
        alignment_regularisation=config.ALIGNMENT_REGULARISATION,
        alignment_window_size=config.ALIGNMENT_WINDOW_SIZE,
    ).fit([emb[m] for m in members], relations=rel)
    print(f"7-bin fit: {sum(map(len, members)):,} points, {(time.monotonic() - t0) / 60:.1f} min", file=sys.stderr)
    save_npz_atomic(FIT7, **{f"m{w}": m for w, m in enumerate(members)},
                    **{f"xy{w}": np.asarray(e, dtype=np.float32) for w, e in enumerate(al.embeddings_)})  # fmt: skip


def main() -> None:
    people = pd.read_parquet(config.MAP_PEOPLE_PARQUET, columns=["qid", "bin", "birth_year_est"])
    bins, year = people["bin"].to_numpy(), people["birth_year_est"].to_numpy()
    row = pd.Series(np.arange(len(people)), index=people["qid"])
    tracks = pd.read_parquet(config.tracks_parquet())
    lay = pd.read_parquet(config.layout_parquet()).merge(tracks, on=["window", "qid"], validate="1:1")
    lay["row"] = row.loc[lay["qid"]].to_numpy()
    lay = lay.sort_values(["window", "row"])
    live = {w: d for w, d in lay.groupby("window")}

    print("LIVE LAYOUT: a window's bins among each other (share of 15 nearest neighbours from a person's own bin)")
    print("position in window (0 oldest .. 4 newest): chance, same bin, share of people with 60%+ from their bin")
    mix = []
    for w, d in live.items():
        xy, b = d[["x", "y"]].to_numpy(), bins[d["row"].to_numpy()]
        same = (b[cKDTree(xy).query(xy, k=K + 1)[1][:, 1:]] == b[:, None]).mean(axis=1)
        mix += [(w, pos, (b == w + pos).mean(), same[b == w + pos].mean(), (same[b == w + pos] >= 0.6).mean())
                for pos in range(WB)]  # fmt: skip
    mix = pd.DataFrame(mix, columns=["w", "pos", "chance", "same", "clumped"])
    print(mix.groupby("pos")[["chance", "same", "clumped"]].mean().round(3).to_string())
    edge = mix[mix.pos.isin([0, WB - 1])].groupby("w")["same"].mean()
    print("edge bins by window:", " ".join(f"{v:.2f}" for v in edge))

    print("\n3 OF 5: the live fits, showing bins w+1..w+3 (window 0 keeps bin 0, the last window the last bin)")
    rows, labels, spans = [], [], []
    for w, d in live.items():
        b = bins[d["row"].to_numpy()]
        shown = (b >= (0 if w == 0 else w + 1)) & (b <= (config.N_BINS - 1 if w == NW - 1 else w + 3))
        rows.append((w, *hidden_stats(d[["x", "y"]].to_numpy(), shown)))
        y = year[d["row"].to_numpy()]
        spans.append((w, shown.sum(), int(y.min()), int(y.max()), int(y[shown].min()), int(y[shown].max())))
        for layer in range(3):
            t = d[f"track_{layer}"].to_numpy()
            labels += [(w, layer, (t == k).sum(), ((t == k) & shown).sum()) for k in np.unique(t[t >= 0])]
    print_hidden(rows)
    sp = pd.DataFrame(spans, columns=["w", "shown", "from5", "to5", "from3", "to3"])
    all5 = np.median([len(d) for d in live.values()])
    print(f"people shown per window: median {sp['shown'].median():.0f} (all 5 bins: {all5:.0f})")
    narrower = (f"w{r.w} {r.from5}..{r.to5} -> {r.from3}..{r.to3}" for r in sp.iloc[::4].itertuples())
    print("born, 5 bins -> 3 bins: " + "; ".join(narrower))
    lab = pd.DataFrame(labels, columns=["w", "layer", "n", "shown"])
    lab["share"] = lab["shown"] / lab["n"]
    print("stage 09's labels (window x region), layer 0 fine .. 2 coarse: count, median share of members shown,")
    print("  share of labels with under 40% / under 20% shown, share with fewer shown than the layer's minimum size")
    for layer, g in lab.groupby("layer"):
        e = g[g.w < EARLY]
        print(f"  {layer}  {len(g):5d}  {g['share'].median():.3f}  {(g['share'] < 0.4).mean():.3f} / "
              f"{(g['share'] < 0.2).mean():.3f}  {(g['shown'] < MIN_SIZE[layer]).mean():.3f}   windows 0-{EARLY - 1}: "
              f"{(e['share'] < 0.4).mean():.3f} / {(e['share'] < 0.2).mean():.3f}")  # fmt: skip

    z = np.load(config.embeddings_npz(config.MAP_EMBEDDING))
    assert (z["qid"] == people["qid"].to_numpy(dtype=str)).all()
    emb = z["vectors"].astype(np.float32)
    if not FIT7.exists():
        fit7(emb, bins)
    f7 = np.load(FIT7)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    print("\n7 BINS: scratch fit of bins w-1..w+5, showing w..w+4; fidelity of the shown people, live fit vs this one")
    rows, fid, P5, P7 = [], [], {}, {}
    for w in range(NW):
        r5, xy5 = live[w]["row"].to_numpy(), live[w][["x", "y"]].to_numpy()
        r7, xy7 = f7[f"m{w}"], f7[f"xy{w}"]
        shown = (bins[r7] >= w) & (bins[r7] < w + WB)
        assert (r7[shown] == r5).all()
        rows.append((w, *hidden_stats(xy7, shown)))
        every = np.ones(len(r5), bool)
        P5[w], P7[w] = (r5, norm_shown(xy5, every), every), (r7, norm_shown(xy7, shown), shown)
        sim = emb[r5] @ emb[r5].T
        np.fill_diagonal(sim, -2)
        hi = np.argpartition(-sim, K, axis=1)[:, :K]
        fid.append([np.mean([len(set(a) & set(b)) / K for a, b in zip(hi, cKDTree(xy).query(xy, k=K + 1)[1][:, 1:])])
                    for xy in (xy5, xy7[shown])])  # fmt: skip
    print_hidden(rows)
    fid = np.array(fid)
    print(f"fidelity: live {fid[:, 0].mean():.3f}, 7 bins {fid[:, 1].mean():.3f}; every 4th window, live "
          f"{fid[::4, 0].mean():.3f} (stage 08 logs 0.357 for these, see the docstring)")  # fmt: skip

    moves, real, err = {5: [], 7: []}, [], []
    for w in range(NW - 1):
        for tag, P in ((5, P5), (7, P7)):
            (ra, xa, va), (rb, xb, vb) = P[w], P[w + 1]
            _, ia, ib = np.intersect1d(ra[va], rb[vb], assume_unique=True, return_indices=True)
            moves[tag].append(np.hypot(*(xb[vb][ib] - xa[va][ia]).T))
        (ra, xa, va), (rb, xb, vb) = P7[w], P7[w + 1]
        _, ia, ib = np.intersect1d(ra, rb, assume_unique=True, return_indices=True)
        pa, pb, sa, sb = xa[ia], xb[ib], va[ia], vb[ib]
        both, d = sa & sb, pb - pa
        for fade, src, sign in ((sa & ~sb, pa, 1), (~sa & sb, pb, -1)):  # leavers shown in w; enterers in w + 1
            near = cKDTree(src[both]).query(src[fade], k=config.FADE_NEIGHBOURS)[1]
            real.append(np.hypot(*d[fade].T))
            err.append(np.hypot(*(sign * d[fade] - (sign * d[both])[near].mean(axis=1)).T))
    print("move per step of the shown people in both windows (p50 p75 p90 p99)")
    print(f"  live 5-bin fit  {pct(moves[5])}")
    print(f"  7-bin fit       {pct(moves[7])}")
    r, e = np.concatenate(real), np.concatenate(err)
    print(f"the 7-bin fit's faders (n = {len(r):,}), who have a fitted position on both sides")
    print(f"  their fitted move (error of standing still)             {pct(real)}")
    print(f"  error of stage 12's borrowed move ({config.FADE_NEIGHBOURS} neighbours' mean)   {pct(err)}")
    print(f"  borrowing closer than standing still: {(e < r).mean():.3f}; rmse {np.sqrt((e**2).mean()):.4f} vs "
          f"{np.sqrt((r**2).mean()):.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
