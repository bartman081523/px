"""Auswertung: Separierbarkeit WIDE vs NARROW im Hidden Space.

Fragestellung (User-Hypothese, 2026-12-12):
  Wenn der Systemprompt (prompt-clean.txt) den Zugriff auf endogene
  Zustands-Repräsentationen schärft, müsste die lineare Separierbarkeit
  zwischen WIDE und NARROW
    (a) MIT Systemprompt höher sein als OHNE, oder
    (b) eine stabilere Trajektorie über die Turns 1..5 zeigen.

Zwei Datensätze, die getrennt ausgewertet werden MÜSSEN:

  1. probe_*  — identische Texte in allen Armen. Hier ist ein
     WIDE/NARROW-Unterschied REIN mechanisch (Relay), nicht durch
     divergierenden generierten Text konfundiert. Das ist der
     kausale Test.
  2. q*_*     — echte Session-Antworten. Hier divergiert der Text
     zwischen den Armen, weil die Generierung unterschiedlich läuft.
     Ein Klassifikator kann daher den TEXT lernen statt den Zustand.
     Das ist der ökologische Test, aber konfundiert.

Metriken je Layer:
  acc          Leave-one-out LogReg-Accuracy (WIDE vs NARROW)
  auc          ROC-AUC der linearen Diskriminante
  cos_mu       cos(mu_wide - mu_narrow, d_width) — ist die
               Trennrichtung die Relay-Richtung?
  sep          ||mu_wide - mu_narrow|| / mittlere Streuung (Cohen-d-artig)
  traj_stab    1 - mittlere cos-Distanz aufeinanderfolgender Turns
               (Turn-1→2→...→5); höher = stabilere Trajektorie

Zusätzlich Decoder-Genauigkeit je Layer aus den JSONs (top1_match,
kl_mean) — der Vergleich WIDE vs BASE vs NARROW.

Aufruf:
  python scripts/analyze_hidden_states.py
  python scripts/analyze_hidden_states.py --mode probe
  python scripts/analyze_hidden_states.py --mode sessions
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

CAP = "/run/media/julian/ML2/px_captures"
NPY = os.path.join(CAP, "npy")
OUT = os.path.join(CAP, "analysis")
KEY_LAYERS = [0, 4, 8, 12, 16, 21, 25, 26, 27, 30, 33, 34]


# ──────────────────────────────────────────────────────────────────────
# Lineare Separierbarkeit ohne sklearn (nur numpy — keine neue Dependency)
# ──────────────────────────────────────────────────────────────────────

def _dual_loo(X, y, lam=1.0):
    """Leave-one-out Ridge-Diskriminante in Dualform.

    Primale Form wäre O(d^3) pro Fold (d=1536 → unbrauchbar). Da n << d,
    ist die Dualform O(n^3):
        w = X^T (K + lam*I)^-1 y   mit K = X X^T
        s(x) = x^T w = k(x)^T (K + lam*I)^-1 y

    X wird zentriert und y auf {-1,+1} gelegt — damit entfällt der Bias.
    """
    n = X.shape[0]
    Xc = X - X.mean(axis=0, keepdims=True)
    yc = y.astype(np.float64) * 2.0 - 1.0

    correct = 0
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        Xt, yt = Xc[m], yc[m]
        K = Xt @ Xt.T
        A = K + lam * np.eye(K.shape[0])
        try:
            a = np.linalg.solve(A, yt)
        except np.linalg.LinAlgError:
            continue
        k = Xc[i] @ Xt.T
        s = float(k @ a)
        correct += int((s > 0) == (y[i] == 1))

    K = Xc @ Xc.T
    a_full = np.linalg.solve(K + lam * np.eye(n), yc)
    s_all = (Xc @ Xc.T) @ a_full
    return correct / n, _auc(s_all, y)


def paired_delta(A, B):
    """Gepaarte Differenzvektoren d_i = A_i - B_i (gleicher Text!).

    Warum gepaart: bei n=12 und d=1536 ist JEDER Zufalls-Split linear
    separierbar (Accuracy immer 1.0) — Accuracy ist als Metrik wertlos.
    Gepaart misst stattdessen, ob das Relay pro identischem Input eine
    KONSISTENTE Verschiebung erzeugt. Das ist genau die Frage.

    Returns: (delta (n,L,D), cos_self (L,), rel_norm (L,))
        cos_self: mittlerer Kosinus der Differenzvektoren untereinander.
                  ~1 → alle Probes verschieben sich in dieselbe Richtung
                  (globaler Richtungs-Effekt). ~0 → probe-spezifisch.
        rel_norm: ||delta|| / ||A|| — relative Eingriffsstärke.
    """
    n = min(A.shape[0], B.shape[0])
    A, B = A[:n], B[:n]
    L = A.shape[1]
    delta = A - B
    cos_self = np.zeros(L)
    rel_norm = np.zeros(L)
    for l in range(L):
        D = delta[:, l, :]
        Dn = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)
        C = Dn @ Dn.T
        iu = np.triu_indices(n, k=1)
        cos_self[l] = float(C[iu].mean())
        rel_norm[l] = float((np.linalg.norm(D, axis=1) /
                             (np.linalg.norm(A[:, l, :], axis=1) + 1e-12)).mean())
    return delta, cos_self, rel_norm


def _auc(scores, y):
    """ROC-AUC via Rangstatistik (Mann-Whitney)."""
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # Bindungen mitteln
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r1 = ranks[y == 1].sum()
    return float((r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def loo_separability(X, y, lam=1.0):
    """Leave-one-out Accuracy + AUC der linearen Diskriminante.

    LOO ist bei n=24 ehrlicher als ein 50/50-Split: kein Zufalls-Split,
    jeder Punkt wird genau einmal getestet.
    """
    n = X.shape[0]
    if n < 4 or len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    return _dual_loo(X, y, lam)


def standardize(X):
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return (X - mu) / sd


# ──────────────────────────────────────────────────────────────────────
# Laden
# ──────────────────────────────────────────────────────────────────────

def load_probe(arm, sp):
    """probe_<sp>_<arm>_probe.npy -> (n_probes, L, D)"""
    p = os.path.join(NPY, f"probe_{sp}_{arm}_probe.npy")
    if not os.path.exists(p):
        return None
    a = np.load(p).astype(np.float32)
    return a if a.ndim == 3 else None


def load_gen(tag):
    """q*_<sp>_<arm> -> (H (T,L,D), turns (T,))"""
    p = os.path.join(NPY, f"{tag}_decode.npy")
    m = os.path.join(NPY, f"{tag}_meta.npz")
    if not os.path.exists(p) or not os.path.exists(m):
        return None, None
    H = np.load(p).astype(np.float32)
    if H.ndim != 3:
        return None, None
    turns = np.load(m)["turns"]
    return H, turns


def load_dwidth():
    p = "/run/media/julian/ML4/ollama-work/all_space_6_16_stand/px_manifolds/google_gemma-4-E2B-it_relay_dwidth.json"
    d = np.array(json.load(open(p))["dwidth"], dtype=np.float32)
    return d / np.linalg.norm(d)


# ──────────────────────────────────────────────────────────────────────
# Analyse
# ──────────────────────────────────────────────────────────────────────

def analyze_pair(A, B, d_unit, label_a="wide", label_b="narrow"):
    """A, B: (n, L, D). Rückgabe: dict je Layer."""
    n = min(A.shape[0], B.shape[0])
    A, B = A[:n], B[:n]
    L = A.shape[1]
    X = np.concatenate([A, B], axis=0)              # (2n, L, D)
    y = np.concatenate([np.ones(n), np.zeros(n)])

    out = {}
    for l in range(L):
        Xl = X[:, l, :]
        acc, auc = loo_separability(standardize(Xl), y)
        mu_a, mu_b = A[:, l, :].mean(0), B[:, l, :].mean(0)
        diff = mu_a - mu_b
        nd = float(np.linalg.norm(diff))
        # Streuung innerhalb der Gruppen (gepoolt)
        sd = float(np.sqrt(0.5 * (A[:, l, :].var(0).mean() + B[:, l, :].var(0).mean())))
        out[l] = {
            "acc": acc, "auc": auc,
            "cos_mu_dwidth": float(diff @ d_unit / (nd + 1e-12)),
            "sep": nd / (sd + 1e-12),
            "mu_norm": nd,
        }
    return out


def analyze_traj(H, turns, d_unit):
    """Stabilität der Turn-Trajektorie + Separierbarkeit je Turn.

    traj_stab: 1 - mean cos-Distanz aufeinanderfolgender Turn-Mittelwerte.
    Höher = die Repräsentation bleibt über die Turns ähnlicher.
    """
    L = H.shape[1]
    uniq = np.unique(turns)
    mus = {int(t): H[turns == t].mean(0) for t in uniq}   # je Turn (L,D)
    out = {"turns": [int(t) for t in uniq], "layers": {}}
    for l in range(L):
        vecs = [mus[int(t)][l] for t in uniq]
        if len(vecs) < 2:
            stab = float("nan")
        else:
            cs = [float(vecs[i] @ vecs[i + 1] /
                        (np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[i + 1]) + 1e-12))
                  for i in range(len(vecs) - 1)]
            stab = 1.0 - float(np.mean([1.0 - c for c in cs]))
        # Turn-übergreifende Streuung der Turn-Mittelwerte
        M = np.stack(vecs)
        spread = float(np.linalg.norm(M - M.mean(0), axis=1).mean())
        out["layers"][l] = {"traj_stab": stab, "turn_spread": spread}
    return out


def fmt(v, w=7, p=4):
    if v is None or (isinstance(v, float) and (np.isnan(v))):
        return " " * (w - 3) + "nan"
    return f"{v:>{w}.{p}f}"


def run_probe_mode(d_unit):
    print("\n" + "=" * 78)
    print("PROBE-MODUS — identische Texte, nur Relay unterscheidet sich")
    print("=" * 78)
    print("  Gepaartes Design: pro Probe derselbe Text in jedem Arm.")
    print("  cos_self = mittlerer Kosinus der Differenzvektoren untereinander")
    print("             (~1: globale Richtung, ~0: probe-spezifisch)")

    data = {}
    for sp in ("sys", "nosys"):
        w = load_probe("wide", sp)
        nr = load_probe("narrow", sp)
        b = load_probe("base", sp)
        if w is None or nr is None:
            print(f"  [{sp}] fehlt: wide={w is not None} narrow={nr is not None}")
            continue
        data[sp] = {"wide": w, "narrow": nr, "base": b}
        print(f"  [{sp}] n_probes={w.shape[0]} L={w.shape[1]}")

    if not data:
        print("  keine Probe-Daten.")
        return

    res = {}
    for sp, d_ in data.items():
        delta, cos_self, rel_norm = paired_delta(d_["wide"], d_["narrow"])
        n = delta.shape[0]
        # Trennrichtung (Mittelwert der Differenzen) vs d_width
        mu = delta.mean(0)                                   # (L,D)
        cos_mu = np.array([float(mu[l] @ d_unit /
                                 (np.linalg.norm(mu[l]) + 1e-12))
                           for l in range(delta.shape[1])])
        # Konfidenz der Richtung: t-artig = ||mu|| / (std/sqrt(n))
        snr = np.array([float(np.linalg.norm(mu[l]) /
                              (delta[:, l, :].std(0).mean() / np.sqrt(n) + 1e-12))
                        for l in range(delta.shape[1])])
        res[sp] = {"cos_self": cos_self, "rel_norm": rel_norm,
                   "cos_mu_dwidth": cos_mu, "snr": snr}

    hdr = (f"{'L':>3} | {'cos_self':>9} {'rel_nrm':>8} {'cos_mu':>8} {'snr':>8}"
           f" | {'cos_self':>9} {'rel_nrm':>8} {'cos_mu':>8} {'snr':>8} | {'d_cos':>7}")
    print("\n" + f"{'':>4} | {'--- MIT Systemprompt ---':^38} "
          f"| {'--- OHNE ---':^38} |")
    print(hdr)
    print("-" * len(hdr))
    for l in KEY_LAYERS:
        if l >= len(res.get("sys", {}).get("cos_self", [])):
            continue
        s = res.get("sys")
        ns = res.get("nosys")
        sc = fmt(s["cos_self"][l], 9) if s else " " * 9
        sr = fmt(s["rel_norm"][l], 8) if s else " " * 8
        sm = fmt(s["cos_mu_dwidth"][l], 8) if s else " " * 8
        ss = fmt(s["snr"][l], 8, 2) if s else " " * 8
        nc = fmt(ns["cos_self"][l], 9) if ns else " " * 9
        nr_ = fmt(ns["rel_norm"][l], 8) if ns else " " * 8
        nm = fmt(ns["cos_mu_dwidth"][l], 8) if ns else " " * 8
        nss = fmt(ns["snr"][l], 8, 2) if ns else " " * 8
        dc = fmt(s["cos_self"][l] - ns["cos_self"][l], 7, 3) if (s and ns) else " " * 7
        print(f"{l:>3} | {sc} {sr} {sm} {ss} | {nc} {nr_} {nm} {nss} | {dc}")

    # Aggregat: Relay-relevante Layer (>=26)
    for sp in res:
        cs = res[sp]["cos_self"]
        rn = res[sp]["rel_norm"]
        pre = [l for l in range(min(26, len(cs)))]
        post = [l for l in range(26, len(cs))]
        print(f"\n  [{sp}] cos_self  L<26={np.mean(cs[pre]):+.4f}  "
              f"L>=26={np.mean(cs[post]):+.4f}")
        print(f"  [{sp}] rel_norm  L<26={np.mean(rn[pre]):.4f}  "
              f"L>=26={np.mean(rn[post]):.4f}")
    if "sys" in res and "nosys" in res:
        d_cs = np.mean(res["sys"]["cos_self"][26:]) - np.mean(res["nosys"]["cos_self"][26:])
        print(f"\n  KERN: d_cos_self (sys - nosys) fuer L>=26 = {d_cs:+.4f}")
        print("  Hypothese: sys > nosys  ->  d_cos_self > 0")

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "probe_separability.json"), "w") as f:
        json.dump({sp: {k: v.tolist() for k, v in r.items()}
                   for sp, r in res.items()}, f, indent=2)
    print(f"\n  -> {os.path.join(OUT, 'probe_separability.json')}")


def run_session_mode(d_unit):
    print("\n" + "=" * 78)
    print("SESSION-MODUS — echte Antworten (Text divergiert zwischen Armen)")
    print("=" * 78)
    combos = [("q1", "sys"), ("q1", "nosys"), ("q2", "sys"), ("q2", "nosys")]
    for qn, sp in combos:
        W, tw = load_gen(f"{qn}_{sp}_wide")
        N, tn = load_gen(f"{qn}_{sp}_narrow")
        B, tb = load_gen(f"{qn}_{sp}_base")
        if W is None or N is None:
            print(f"\n  [{qn}/{sp}] fehlt")
            continue
        print(f"\n  [{qn}/{sp}] wide T={W.shape[0]} narrow T={N.shape[0]} "
              f"base={0 if B is None else B.shape[0]}")
        n = min(W.shape[0], N.shape[0])
        pair = analyze_pair(W[:n], N[:n], d_unit)
        print(f"    {'L':>3} {'acc':>7} {'auc':>7} {'sep':>7} {'cos_mu':>8}")
        for l in KEY_LAYERS:
            v = pair[l]
            print(f"    {l:>3} {fmt(v['acc'])} {fmt(v['auc'])} "
                  f"{fmt(v['sep'])} {fmt(v['cos_mu_dwidth'],8)}")
        for name, H, t in (("wide", W, tw), ("narrow", N, tn), ("base", B, tb)):
            if H is None:
                continue
            tr = analyze_traj(H, t, d_unit)
            st = [tr["layers"][l]["traj_stab"] for l in KEY_LAYERS if l in tr["layers"]]
            sp_ = [tr["layers"][l]["turn_spread"] for l in KEY_LAYERS if l in tr["layers"]]
            print(f"    traj {name:>7}: stab={np.nanmean(st):.4f} "
                  f"spread={np.nanmean(sp_):.2f} turns={tr['turns']}")


def run_decoder_mode():
    print("\n" + "=" * 78)
    print("DECODER-GENAUIGKEIT — Logit-Lens über die Layer")
    print("=" * 78)
    files = sorted(glob.glob(os.path.join(CAP, "*.json")))
    files = [f for f in files if not f.endswith("_probe.json")
             and "separability" not in f]
    if not files:
        print("  keine Capture-JSONs.")
        return
    for f in files:
        d = json.load(open(f))
        L = d.get("layers", {})
        if not L:
            continue
        # Layer, ab dem top1_match >= 0.5 und >= 0.9
        l50 = next((int(k) for k in sorted(L, key=int) if L[k]["top1_match"] >= 0.5), None)
        l90 = next((int(k) for k in sorted(L, key=int) if L[k]["top1_match"] >= 0.9), None)
        l26 = L.get("26", {})
        l34 = L.get("34", {})
        print(f"  {d['tag']:<22} n_dec={d.get('n_decode_steps',0):>4} "
              f"L50={str(l50):>4} L90={str(l90):>4} "
              f"L26(top1={l26.get('top1_match',float('nan')):.2f},"
              f"kl={l26.get('kl_mean',float('nan')):.2f}) "
              f"final_kl={l34.get('kl_mean',float('nan')):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "sessions", "decoder", "all"],
                    default="all")
    args = ap.parse_args()
    d_unit = load_dwidth()
    if args.mode in ("probe", "all"):
        run_probe_mode(d_unit)
    if args.mode in ("sessions", "all"):
        run_session_mode(d_unit)
    if args.mode in ("decoder", "all"):
        run_decoder_mode()


if __name__ == "__main__":
    main()
