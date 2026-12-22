"""Apply five curation rules to the Kuro Siwo test set and score the same flood maps: the numbers of Sections III-IV.

Input : data/tile_counts.csv  (one row per 224 x 224 px tile of the Kuro Siwo test set; see README)
Output: results/*.csv and results/numbers.md

Two detectors, both with fixed maps:
  unet : U-Net (Kuro Siwo reference recipe, ResNet-50), 3 seeds; the confusion counts of the three
         seeds are summed. Mapped flood = argmax class is flood or permanent water.
  otsu : Otsu threshold on the post-event VV backscatter, one threshold per event.

Curation rules (each changes one thing relative to the uncurated test set R0, all on the same tiles):
  R0  uncurated test set: every tile with a scored pixel; permanent water not scored
  C1  permanent water counted as flood
  C2  crop each area to its flood bounding box (+10 % per side); pixels outside are not scored
  C3  drop flood-free tiles
  C4  drop tiles under 1 % flood
  C5  drop tiles under 2 % flood

Every change in a score from R0 to a rule is split into a prevalence part and a difficulty part with the
symmetric two-factor (Kitagawa / Shapley) decomposition, writing the score as f(recall, specificity, pi).

Usage: python analysis.py [--counts data/tile_counts.csv] [--out results] [--B 2000] [--draws 200]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DETECTORS = {"unet": ["unet_s0", "unet_s1", "unet_s2"], "otsu": ["otsu"]}
SEEDS = DETECTORS["unet"]
RULES = {  # name: (tiling, positive classes, tile filter)
    "R0": ("full", ("flood",), None),
    "C1": ("full", ("flood", "pw"), None),
    "C2": ("crop", ("flood",), None),
    "C3": ("full", ("flood",), "any_flood"),
    "C4": ("full", ("flood",), 0.01),
    "C5": ("full", ("flood",), 0.02),
}
RULE_NAMES = {"R0": "uncurated", "C1": "permanent water as flood", "C2": "crop to flood box",
              "C3": "drop flood-free tiles", "C4": "drop tiles under 1 % flood",
              "C5": "drop tiles under 2 % flood"}
SCORES = ["Precision", "Recall", "Specificity", "F1", "IoU", "OA", "Kappa", "MCC", "BA", "J"]


# ---------------------------------------------------------------- scores as f(recall, specificity, pi)
def scores(tpr, tnr, pi):
    """All scores from recall (TPR), specificity (TNR) and prevalence pi; arrays broadcast."""
    tp, fn = pi * tpr, pi * (1 - tpr)
    fp, tn = (1 - pi) * (1 - tnr), (1 - pi) * tnr
    with np.errstate(divide="ignore", invalid="ignore"):
        oa = tp + tn
        pe = (tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)          # chance agreement
        return dict(
            Precision=tp / (tp + fp), Recall=tpr + 0 * pi, Specificity=tnr + 0 * pi,
            F1=2 * tp / (2 * tp + fp + fn), IoU=tp / (tp + fp + fn), OA=oa,
            Kappa=(oa - pe) / (1 - pe),
            MCC=(tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)),
            BA=(tpr + tnr) / 2 + 0 * pi, J=tpr + tnr - 1 + 0 * pi)


def rates(c):
    """Recall, specificity, prevalence from counts (..., 4) = TP, FP, FN, TN."""
    tp, fp, fn, tn = (c[..., i].astype(float) for i in range(4))
    with np.errstate(divide="ignore", invalid="ignore"):
        return tp / (tp + fn), tn / (tn + fp), (tp + fn) / (tp + fp + fn + tn)


def split(score, a, b):
    """Kitagawa split of score from state a to b (each (tpr, tnr, pi)): change, prevalence part, difficulty part."""
    (t1, n1, p1), (t2, n2, p2) = a, b
    f = lambda t, n, p: scores(t, n, p)[score]
    prev = 0.5 * ((f(t1, n1, p2) - f(t1, n1, p1)) + (f(t2, n2, p2) - f(t2, n2, p1)))
    diff = 0.5 * ((f(t2, n2, p1) - f(t1, n1, p1)) + (f(t2, n2, p2) - f(t1, n1, p2)))
    return f(t1, n1, p1), f(t2, n2, p2), prev, diff


# ---------------------------------------------------------------- tiles -> confusion counts
def kept_tiles(t: pd.DataFrame, pos, filt) -> np.ndarray:
    """Tiles a rule keeps: at least one scored pixel, then the rule's flood filter."""
    scored = t.n_dry + sum(t[f"n_{k}"] for k in pos)
    keep = scored > 0
    if filt == "any_flood":
        keep &= t.n_flood > 0
    elif filt is not None:
        keep &= t.n_flood / scored.where(scored > 0, 1) >= filt
    return keep.to_numpy()


def member_counts(t: pd.DataFrame, member: str, pos) -> np.ndarray:
    """Per-tile TP, FP, FN, TN (T, 4) of one map; classes outside pos and dry are not scored."""
    tp = sum(t[f"{member}_on_{k}"] for k in pos)
    fn = sum(t[f"n_{k}"] for k in pos) - tp
    fp = t[f"{member}_on_dry"]
    tn = t.n_dry - fp
    return np.stack([tp, fp, fn, tn], 1).astype(float)


def rule_counts(tiles: pd.DataFrame, rule: str):
    """Kept tiles of a rule and their per-member counts {member: (T, 4)}."""
    tiling, pos, filt = RULES[rule]
    t = tiles[tiles.tiling == tiling]
    t = t[kept_tiles(t, pos, filt)]
    members = [m for ms in DETECTORS.values() for m in ms]
    return t, {m: member_counts(t, m, pos) for m in members}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default="data/tile_counts.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--B", type=int, default=2000, help="event-and-seed bootstrap resamples")
    ap.add_argument("--draws", type=int, default=200, help="random-drop draws per rule")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tiles = pd.read_csv(a.counts)
    events = sorted(tiles.event.unique())
    rng = np.random.default_rng(a.seed)

    # per rule: kept tiles and per-event, per-member counts (E, M, 4)
    R = {}
    for r in RULES:
        t, mc = rule_counts(tiles, r)
        ev = t.event.to_numpy()
        per_event = {m: np.stack([c[ev == e].sum(0) for e in events]) for m, c in mc.items()}
        R[r] = dict(tiles=t, counts=mc, per_event=per_event)

    def pooled(r, det, seed_w=None, event_w=None):
        """Pooled counts of a detector under a rule; optional seed and event weights (resampling)."""
        ms = DETECTORS[det]
        sw = np.ones(len(ms)) if (seed_w is None or det != "unet") else seed_w
        ew = np.ones(len(events)) if event_w is None else event_w
        return sum(w * (ew[:, None] * R[r]["per_event"][m]).sum(0) for w, m in zip(sw, ms))

    # 1. pooled scores per rule
    rows = []
    for r in RULES:
        for det in DETECTORS:
            c = pooled(r, det)
            tpr, tnr, pi = rates(c)
            rows.append(dict(detector=det, rule=r, rule_name=RULE_NAMES[r], tiles=len(R[r]["tiles"]),
                             pi=pi, **scores(tpr, tnr, pi), LR_plus=tpr / (1 - tnr),
                             FP_per_1000_dry=1000 * (1 - tnr)))
    met = pd.DataFrame(rows)
    met.to_csv(out / "scores_pooled.csv", index=False, float_format="%.10g")
    st = {(d.detector, d.rule): (d.Recall, d.Specificity, d.pi) for d in met.itertuples()}

    # 2. event-mean (macro) scores: per event, seeds pooled; mean over events
    mrows = []
    for r in RULES:
        for det in DETECTORS:
            ce = sum(R[r]["per_event"][m] for m in DETECTORS[det])
            tpr, tnr, pi = rates(ce)
            s = scores(tpr, tnr, pi)
            mrows.append(dict(detector=det, rule=r, pi=np.nanmean(pi), **{k: np.nanmean(v) for k, v in s.items()}))
    pd.DataFrame(mrows).to_csv(out / "scores_event_mean.csv", index=False, float_format="%.10g")

    # 3. split of every score change from R0
    srows = []
    for r in list(RULES)[1:]:
        for det in DETECTORS:
            for k in SCORES:
                v0, v1, prev, diff = split(k, st[(det, "R0")], st[(det, r)])
                srows.append(dict(detector=det, rule=r, score=k, pi_from=st[(det, "R0")][2], pi_to=st[(det, r)][2],
                                  value_from=v0, value_to=v1, change=v1 - v0, prevalence_part=prev, difficulty_part=diff))
    sp = pd.DataFrame(srows)
    sp.to_csv(out / "score_split.csv", index=False, float_format="%.10g")

    # 4. bootstrap: resample the 10 events and the 3 U-Net seeds with replacement; share of resamples
    #    in which the U-Net keeps its lead over Otsu
    E = len(events)
    ew = np.zeros((a.B, E)); np.add.at(ew, (np.arange(a.B)[:, None], rng.integers(0, E, (a.B, E))), 1)
    sw = np.zeros((a.B, 3)); np.add.at(sw, (np.arange(a.B)[:, None], rng.integers(0, 3, (a.B, 3))), 1)
    brows = []
    for r in RULES:
        s = {}
        for det in DETECTORS:
            c = np.stack([pooled(r, det, sw[b], ew[b]) for b in range(a.B)])
            s[det] = scores(*rates(c))
        for k in ["F1", "IoU", "J", "Precision"]:
            lead = s["unet"][k] - s["otsu"][k]
            full = met.set_index(["detector", "rule"])
            sign = np.sign(full.loc[("unet", r), k] - full.loc[("otsu", r), k])
            brows.append(dict(rule=r, score=k, unet_minus_otsu=full.loc[("unet", r), k] - full.loc[("otsu", r), k],
                              lo=np.percentile(lead, 2.5), hi=np.percentile(lead, 97.5),
                              share_same_sign=np.mean(np.sign(lead) == sign)))
    pd.DataFrame(brows).to_csv(out / "bootstrap_unet_vs_otsu.csv", index=False, float_format="%.4f")

    # 5. random-drop control: keep as many randomly chosen tiles as the rule keeps (from the tiles
    #    with a scored pixel); seeds redrawn per draw. Is the rule's specificity below the 95 % range?
    base, base_c = R["R0"]["tiles"], R["R0"]["counts"]
    drows = []
    for r in ["C3", "C4", "C5"]:
        K = len(R[r]["tiles"])
        sel = np.stack([rng.permutation(len(base)) < K for _ in range(a.draws)]).astype(float)
        sd = np.zeros((a.draws, 3)); np.add.at(sd, (np.arange(a.draws)[:, None], rng.integers(0, 3, (a.draws, 3))), 1)
        for det, ms in DETECTORS.items():
            w = sd if det == "unet" else np.ones((a.draws, 1))
            c = sum(w[:, [i]] * (sel @ base_c[m]) for i, m in enumerate(ms))
            tnr = rates(c)[1]
            real = st[(det, r)][1]
            lo, hi = np.percentile(tnr, [2.5, 97.5])
            drows.append(dict(rule=r, detector=det, kept_tiles=K, TNR_rule=real, TNR_random_lo=lo,
                              TNR_random_hi=hi, TNR_uncurated=st[(det, "R0")][1], below_random_range=real < lo))
    pd.DataFrame(drows).to_csv(out / "random_drop.csv", index=False, float_format="%.4f")

    # 6. weighting: F1 at a target prevalence pi*, crossing of U-Net and Otsu; marginal weights
    grid = np.linspace(0.001, 0.999, 9981)
    (tu, nu, pu), (to, no, _) = st[("unet", "R0")], st[("otsu", "R0")]
    diff = scores(tu, nu, grid)["F1"] - scores(to, no, grid)["F1"]
    cross = grid[np.flatnonzero(np.diff(np.sign(diff)))]
    h = 1e-6
    wts = {}
    for det in DETECTORS:
        t, n, p = st[(det, "R0")]
        dt = (scores(t + h, n, p)["F1"] - scores(t - h, n, p)["F1"]) / (2 * h)
        dn = (scores(t, n + h, p)["F1"] - scores(t, n - h, p)["F1"]) / (2 * h)
        wts[det] = dn / dt

    # 7. numbers quoted in the paper
    m = met.set_index(["detector", "rule"])
    g = lambda det, k, r="R0": m.loc[(det, r), k]
    sp_i = sp.set_index(["detector", "rule", "score"])
    L = ["# Numbers quoted in the paper (pooled over pixels unless stated)", ""]
    L.append(f"Uncurated test set: {len(R['R0']['tiles'])} tiles, prevalence {100 * g('unet', 'pi'):.1f} %")
    for r in list(RULES)[1:]:
        L.append(f"{r} ({RULE_NAMES[r]}): {len(R[r]['tiles'])} tiles, prevalence {100 * g('unet', 'pi', r):.1f} %")
    L.append("")
    for det in DETECTORS:
        L.append(f"{det}: recall {g(det, 'Recall'):.3f}, specificity {g(det, 'Specificity'):.3f} -> "
                 f"{g(det, 'Specificity', 'C5'):.3f} under C5, precision {g(det, 'Precision'):.3f} -> "
                 f"{g(det, 'Precision', 'C5'):.3f} (prevalence part {sp_i.loc[(det, 'C5', 'Precision'), 'prevalence_part']:+.3f}, "
                 f"difficulty part {sp_i.loc[(det, 'C5', 'Precision'), 'difficulty_part']:+.3f}), "
                 f"FP per 1000 dry px {g(det, 'FP_per_1000_dry'):.0f} -> {g(det, 'FP_per_1000_dry', 'C5'):.0f}, "
                 f"LR+ {g(det, 'LR_plus'):.1f}, F1 weight of 1 pt specificity = {wts[det]:.1f} pt recall")
    mm = pd.DataFrame(mrows).set_index(["detector", "rule"])
    L += ["", f"U-Net lead over Otsu in F1: {g('unet', 'F1') - g('otsu', 'F1'):.3f} (R0), "
              f"{g('unet', 'F1', 'C5') - g('otsu', 'F1', 'C5'):.3f} (C5); event mean "
              f"{mm.loc[('unet', 'R0'), 'F1'] - mm.loc[('otsu', 'R0'), 'F1']:.3f} / "
              f"{mm.loc[('unet', 'C5'), 'F1'] - mm.loc[('otsu', 'C5'), 'F1']:.3f}",
          f"U-Net lead over Otsu in J: {g('unet', 'J') - g('otsu', 'J'):.3f} (R0); event mean "
          f"{mm.loc[('unet', 'R0'), 'J'] - mm.loc[('otsu', 'R0'), 'J']:.3f}",
          f"F1 at pi* ranks the U-Net first below pi* = {100 * cross[0]:.1f} %" if len(cross) else "F1 curves do not cross"]
    (out / "numbers.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
