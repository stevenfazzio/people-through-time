"""Fading in motion: where should a dot go while it fades in or out? (one-off, 2026-12-06)

A person in only one of two neighbouring windows used to fade in place while everyone around them glided (Steven
noticed the still dots). AlignedUMAP gives them no position in the other window, so one has to be made up.

  who fades     per step: people in both windows, leaving, entering; the share of dots on screen that stood still
  neighbours    leave-one-out on the people in both: is a person's move predicted by the mean move of the k
                nearest people on screen who are in both?
  held-out bin  the fader's situation with the answer known. A window's edge bin (the people who leave next, or
                who entered last) is withheld and put back from the rest of the window, by
                  still    staying where they were in the neighbouring window
                  borrow   their position there + the neighbours' mean move (what stage 12 exports)
                  rules    the same with distance weights exp(-(r / h)^2) and a prior weight w0 on "no move"
                  UMAP     UMAP.transform by hand (AlignedUMAP 0.5.12 has fit and update, no transform): 15
                           cosine neighbours among the window's other people, membership strengths, weighted-mean
                           init, 100 epochs with the window fixed; also started from the borrowed spot
                Flatters every method: the rest of the window was laid out with the withheld people in it.
  real faders   the same placements for the people who really leave or enter: how far they would travel

Units: stage 12's, each window centred and scaled to RMS radius 1.
Output: scoping/results/fade_motion.txt (stdout)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import config  # noqa: E402

K_UMAP, EPOCHS = config.UMAP_KW["n_neighbors"], 100  # UMAP.transform runs 100 epochs on data this small
RULES = [(10, np.inf, 0), (5, np.inf, 0), (20, np.inf, 0), (10, 0.05, 0), (10, 0.1, 0), (10, 0.2, 0),
         (10, np.inf, 1), (10, 0.1, 1), (10, 0.2, 1), (10, 0.1, 0.5), (10, 0.1, 2), (20, 0.1, 1)]  # fmt: skip


def pct(parts: list[np.ndarray]) -> str:
    a = np.concatenate(parts)
    return "  ".join(f"{v:.3f}" for v in np.percentile(a, [50, 75, 90, 99]))


def borrow(q: np.ndarray, pos: np.ndarray, move: np.ndarray, k: int = 10, h: float = np.inf, w0: float = 0):
    """Weighted mean move of the k people nearest each query point; w0 is the weight of a prior "no move"."""
    r, i = cKDTree(pos).query(q, k=k)
    w = np.ones_like(r) if not np.isfinite(h) else np.exp(-((r / h) ** 2))
    return (w[:, :, None] * move[i]).sum(axis=1) / (w0 + w.sum(axis=1))[:, None]


class Layout:
    """Stage 08's windows: member rows (ascending), raw and normalized positions, and the vectors behind them."""

    def __init__(self) -> None:
        people = pd.read_parquet(config.MAP_PEOPLE_PARQUET, columns=["qid", "bin"])
        z = np.load(config.embeddings_npz(config.MAP_EMBEDDING))
        assert (z["qid"] == people["qid"].to_numpy(dtype=str)).all()
        v = z["vectors"].astype(np.float32)
        self.vectors = v / np.linalg.norm(v, axis=1, keepdims=True)
        row = pd.Series(np.arange(len(people)), index=people["qid"])
        lay = pd.read_parquet(config.layout_parquet())
        self.rows, self.raw, self.centre, self.rms = [], [], [], []
        for _, d in lay.groupby("window"):
            r = row.loc[d["qid"]].to_numpy()
            o = np.argsort(r)
            xy = d[["x", "y"]].to_numpy(np.float64)[o]
            c = xy.mean(axis=0)
            self.rows.append(r[o])
            self.raw.append(xy)
            self.centre.append(c)
            self.rms.append(np.sqrt(((xy - c) ** 2).sum(axis=1).mean()))
        self.n = len(self.rows)

    def norm(self, w: int, xy: np.ndarray) -> np.ndarray:
        return (xy - self.centre[w]) / self.rms[w]

    def at(self, w: int, rows: np.ndarray) -> np.ndarray:
        """Normalized positions in window w of people (rows) who are all in it."""
        return self.norm(w, self.raw[w][np.searchsorted(self.rows[w], rows)])

    def umap_place(self, new: np.ndarray, fit: np.ndarray, w: int, start: np.ndarray | None = None):
        """UMAP.transform by hand: put people `new` into window w's layout of people `fit`. Normalized (init, final)."""
        from umap.layouts import optimize_layout_euclidean
        from umap.umap_ import compute_membership_strengths, find_ab_params, make_epochs_per_sample, smooth_knn_dist

        emb = self.raw[w][np.searchsorted(self.rows[w], fit)].astype(np.float32)
        d = 1.0 - self.vectors[new] @ self.vectors[fit].T
        idx = np.argsort(d, axis=1)[:, :K_UMAP]
        dist = np.maximum(np.take_along_axis(d, idx, axis=1), 0).astype(np.float32)
        sig, rho = smooth_knn_dist(dist, float(K_UMAP), local_connectivity=0.0)
        r, c, vals, _ = compute_membership_strengths(idx.astype(np.int32), dist, sig, rho, bipartite=True)
        g = sp.coo_matrix((vals, (r, c)), shape=(len(new), len(fit)))
        csr = g.tocsr()
        init = np.asarray(csr @ emb) / np.asarray(csr.sum(axis=1))
        first = init if start is None else start * self.rms[w] + self.centre[w]
        g.data[g.data < g.data.max() / EPOCHS] = 0.0
        g.eliminate_zeros()
        a, b = find_ab_params(1.0, config.UMAP_KW["min_dist"])
        seed = np.random.RandomState(42).randint(np.iinfo(np.int32).min + 1, np.iinfo(np.int32).max - 1, 3)
        out = optimize_layout_euclidean(
            first.astype(np.float32).copy(), emb.copy(), g.row, g.col, EPOCHS, g.shape[1],
            make_epochs_per_sample(g.data, EPOCHS), a, b, seed.astype(np.int64), gamma=1.0, initial_alpha=0.25,
            negative_sample_rate=5, parallel=False, verbose=False, move_other=False,
        )  # fmt: skip
        return self.norm(w, init), self.norm(w, out)


def main() -> None:
    L = Layout()
    dist = lambda a, b: np.hypot(*(a - b).T)  # noqa: E731

    print("WHO FADES, per step w -> w + 1 (median move of the people in both; leave-one-out error, k = 10)")
    print("  w  both  leave  enter  move  error")
    moves, loo, counts = [], {5: [], 10: [], 20: []}, []
    for w in range(L.n - 1):
        both = np.intersect1d(L.rows[w], L.rows[w + 1])
        pa, pb = L.at(w, both), L.at(w + 1, both)
        d = pb - pa
        moves.append(np.hypot(*d.T))
        _, i = cKDTree(pa).query(pa, k=21)
        for k in loo:
            loo[k].append(dist(d[i[:, 1 : k + 1]].mean(axis=1), d))
        counts.append((len(both), len(L.rows[w]) - len(both), len(L.rows[w + 1]) - len(both)))
        print(f" {w:2d}  {counts[-1][0]}  {counts[-1][1]:5d}  {counts[-1][2]:5d}  {np.median(moves[-1]):.3f}  "
              f"{np.median(loo[10][-1]):.3f}")  # fmt: skip
    c = np.array(counts).sum(axis=0)
    print(f"people fading as a share of the dots on screen mid-step: {(c[1] + c[2]) / c.sum():.3f}")

    print("\nNEIGHBOURS: people in both windows, their move predicted from the k nearest others (p50 p75 p90 p99)")
    m = np.concatenate(moves)
    print(f"  move (error of standing still)  {pct(moves)}")
    for k, e in loo.items():
        e_ = np.concatenate(e)
        print(f"  error, k = {k:<2}                   {pct(e)}   1 - SSres/SStot {1 - (e_**2).sum() / (m**2).sum():.3f}"
              f"   closer than standing still {(e_ < m).mean():.3f}")  # fmt: skip

    print("\nHELD-OUT EDGE BIN: error against where AlignedUMAP really put them (p50 p75 p90 p99)")
    err = {k: [] for k in ("still", "borrow", "umap_init", "umap", "umap_from_borrow")}
    rules = {r: [] for r in RULES}
    for v in range(L.n):
        for other, src in ((v + 1, v - 1), (v - 1, v + 1)):  # the edge bin is in v and src, not in other
            if not (0 <= other < L.n and 0 <= src < L.n):
                continue
            held = np.intersect1d(np.setdiff1d(L.rows[v], L.rows[other]), L.rows[src])
            rest = np.setdiff1d(L.rows[v], held)
            truth, was = L.at(v, held), L.at(src, held)
            ev = np.setdiff1d(np.intersect1d(L.rows[src], L.rows[v]), held)
            ev_pos, ev_move = L.at(src, ev), L.at(v, ev) - L.at(src, ev)
            b = was + borrow(was, ev_pos, ev_move)
            init, fin = L.umap_place(held, rest, v)
            err["still"].append(dist(was, truth))
            err["borrow"].append(dist(b, truth))
            err["umap_init"].append(dist(init, truth))
            err["umap"].append(dist(fin, truth))
            err["umap_from_borrow"].append(dist(L.umap_place(held, rest, v, start=b)[1], truth))
            for r in RULES:
                rules[r].append(dist(was + borrow(was, ev_pos, ev_move, *r), truth))
    print(f"  n = {sum(map(len, err['still'])):,}")
    names = {"still": "stand still", "borrow": "borrow 10 neighbours' mean move", "umap_init": "UMAP, init only",
             "umap": "UMAP, 100 epochs", "umap_from_borrow": "UMAP epochs from the borrowed spot"}  # fmt: skip
    for k, name in names.items():
        print(f"  {name:36s} {pct(err[k])}")
    u, b, s = (np.concatenate(err[k]) for k in ("umap", "borrow", "still"))
    print(f"  UMAP closer than borrow {(u < b).mean():.3f}; closer than standing still: UMAP {(u < s).mean():.3f}, "
          f"borrow {(b < s).mean():.3f}")  # fmt: skip
    print("  rules (k, h, w0): p50 p75 p90 p99, rmse, share worse than standing still")
    for r, e in rules.items():
        e_ = np.concatenate(e)
        print(f"  {r[0]:>4} {r[1]:>5} {r[2]:>4}   {pct(e)}   {np.sqrt((e_**2).mean()):.4f}   {(e_ > s).mean():.3f}")
    print(f"  rmse of standing still {np.sqrt((s**2).mean()):.4f}")

    print("\nREAL FADERS, placed in the window they are not in: how far they travel (p50 p75 p90 p99)")
    use = {k: [] for k in ("borrow", "umap", "apart")}
    for v in range(L.n):
        for src in (v - 1, v + 1):
            if not 0 <= src < L.n:
                continue
            fad = np.setdiff1d(L.rows[src], L.rows[v])
            both = np.intersect1d(L.rows[src], L.rows[v])
            was = L.at(src, fad)
            b = was + borrow(was, L.at(src, both), L.at(v, both) - L.at(src, both))
            u = L.umap_place(fad, L.rows[v], v)[1]
            use["borrow"].append(dist(b, was))
            use["umap"].append(dist(u, was))
            use["apart"].append(dist(u, b))
    print(f"  n = {sum(map(len, use['borrow'])):,}")
    print(f"  borrowed move                        {pct(use['borrow'])}")
    print(f"  UMAP placement                       {pct(use['umap'])}")
    print(f"  UMAP placement vs the borrowed spot  {pct(use['apart'])}")
    t = np.concatenate(use["umap"])
    print(f"  UMAP travel > 0.5: {(t > 0.5).mean():.3f}   > 1.0: {(t > 1.0).mean():.3f}")


if __name__ == "__main__":
    main()
