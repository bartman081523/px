"""Drei-Bedingungen-Vergleich: kein Sysprompt / prompt-clean / CitMind.

Fragestellung (User, 2026-12-12):
  Steigert der CitMind-Prompt (citmind-philosophical-devanagari) den
  Residuum-Wert auf Layer 30-34 noch weiter als prompt-clean.txt — oder
  treibt er die Homogenisierung (d_base) auf den mittleren Layern bereits
  zu stark?

Design (identisch zu falsify_homogenization.py, nur drei statt zwei Gruppen):
  Für jede Bedingung liegen 24 Probes in 3 Armen vor (wide/narrow/base),
  jeweils auf denselben Texten. Daraus:

    d_cos(delta)  = cos_self(wide-narrow | Bedingung)
                    - cos_self(wide-narrow | kein Sysprompt)
        Wie kohärent ist die relay-induzierte Richtung?
    d_cos(base)   = cos_self(base | Bedingung) - cos_self(base | kein Sys)
        Wie ähnlich sind die Zustände über die Probes? (Homogenisierung)
    Residuum      = d_cos(delta) - d_cos(base)
        Der Teil des Delta-Effekts, der NICHT durch Homogenisierung erklaerbar ist.

  Referenz ist bewusst "kein Sysprompt" (nosys) — das ist der Nullpunkt, gegen
  den prompt-clean und citmind verglichen werden.

Datenquellen:
  probe_nosys_<arm>_probe.npy            (Referenz, bereits vorhanden)
  probe_sys_<arm>_probe.npy              (prompt-clean)
  probe_citmind_sys_<arm>_probe.npy      (CitMind)

Aufruf:
  python scripts/compare_prompt_conditions.py
  python scripts/compare_prompt_conditions.py --layers 26,30,33,34
"""
import argparse
import json
import os

import numpy as np

CAP = "/run/media/julian/ML2/px_captures"
NPY = os.path.join(CAP, "npy")
OUT = os.path.join(CAP, "analysis")
RNG = np.random.default_rng(20261212)
N_PERM = 200000
N_BOOT = 10000

# (Anzeigename, Tag-Praefix fuer die sys-Variante)
CONDITIONS = [
    ("kein Sysprompt", None),          # Referenz: probe_nosys_*
    ("prompt-clean", "probe_sys"),     # probe_sys_*
    ("CitMind", "probe_citmind_sys"),  # probe_citmind_sys_*
]
LAYERS_DEFAULT = [16, 21, 25, 26, 27, 28, 30, 32, 33, 34]


def load_cond(prefix, arm):
    """prefix=None -> Referenz nosys; sonst <prefix>_<arm>_probe.npy"""
    if prefix is None:
        p = os.path.join(NPY, f"probe_nosys_{arm}_probe.npy")
    else:
        p = os.path.join(NPY, f"{prefix}_{arm}_probe.npy")
    if not os.path.exists(p):
        return None
    a = np.load(p).astype(np.float32)
    return a if a.ndim == 3 else None


def mean_pairwise_cos(X):
    """X: (n,D) -> mittlerer paarweiser Kosinus der Zeilen."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    C = Xn @ Xn.T
    iu = np.triu_indices(X.shape[0], k=1)
    return float(C[iu].mean())


def group_perm_p(delta_a, delta_b):
    """p-Wert: sind die cos_self der beiden Deltagruppen austauschbar?"""
    n = delta_a.shape[0]
    Ua = delta_a / (np.linalg.norm(delta_a, axis=1, keepdims=True) + 1e-12)
    Ub = delta_b / (np.linalg.norm(delta_b, axis=1, keepdims=True) + 1e-12)
    U = np.vstack([Ua, Ub])
    C = U @ U.T
    np.fill_diagonal(C, 0.0)
    tri = np.triu(np.ones((2 * n, 2 * n)))
    denom = n * (n - 1) / 2
    obs = mean_pairwise_cos(delta_a) - mean_pairwise_cos(delta_b)
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        perm = RNG.permutation(2 * n)
        a, b = perm[:n], perm[n:]
        ma = (C[np.ix_(a, a)] * tri[:n, :n]).sum() / denom
        mb = (C[np.ix_(b, b)] * tri[:n, :n]).sum() / denom
        null[i] = ma - mb
    return float((np.abs(null) >= abs(obs)).mean()), obs


def boot_ci(X):
    n = X.shape[0]
    v = [mean_pairwise_cos(X[RNG.integers(0, n, n)]) for _ in range(N_BOOT)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default=None)
    args = ap.parse_args()
    layers = ([int(x) for x in args.layers.split(",")] if args.layers
              else LAYERS_DEFAULT)

    # ---- Laden
    data = {}
    for name, prefix in CONDITIONS:
        arms = {}
        for arm in ("wide", "narrow", "base"):
            v = load_cond(prefix, arm)
            if v is not None:
                arms[arm] = v
        if {"wide", "narrow"} <= arms.keys():
            data[name] = arms
            print(f"[load] {name:<16} n={arms['wide'].shape[0]} "
                  f"L={arms['wide'].shape[1]} "
                  f"base={'ja' if 'base' in arms else 'FEHLT'}")
        else:
            print(f"[load] {name:<16} UNVOLLSTAENDIG — uebersprungen")

    if len(data) < 2:
        print("Brauche mindestens zwei vollstaendige Bedingungen.")
        return

    ref = "kein Sysprompt"
    if ref not in data:
        print(f"Referenz '{ref}' fehlt — Vergleich nicht moeglich.")
        return

    # ---- Kern-Tabelle
    print("\n" + "=" * 96)
    print("KERNVERGLEICH — cos_self der WIDE-NARROW-Differenz, je Bedingung")
    print("  Referenz = kein Sysprompt. Delta-Spalten sind Differenzen dazu.")
    print("=" * 96)

    hdr = f"{'L':>3} | {'ref':>7}"
    for name in data:
        if name != ref:
            hdr += f" | {name:>13} {'delta':>8} {'p':>8}"
    print(hdr)
    print("-" * len(hdr))

    res = {}
    for l in layers:
        row = {"ref": mean_pairwise_cos(data[ref]["wide"][:, l, :] -
                                        data[ref]["narrow"][:, l, :])}
        line = f"{l:>3} | {row['ref']:>7.4f}"
        for name, arms in data.items():
            if name == ref:
                continue
            cs = mean_pairwise_cos(arms["wide"][:, l, :] -
                                   arms["narrow"][:, l, :])
            p, _ = group_perm_p(arms["wide"][:, l, :] - arms["narrow"][:, l, :],
                                data[ref]["wide"][:, l, :] -
                                data[ref]["narrow"][:, l, :])
            row[name] = {"cos_self": cs, "delta": cs - row["ref"], "p": p}
            line += f" | {cs:>13.4f} {cs - row['ref']:>+8.4f} {p:>8.5f}"
        res[l] = row
        print(line)

    # ---- Homogenisierung + Residuum
    print("\n" + "=" * 96)
    print("HOMOGENISIERUNG vs RESIDUUM")
    print("  d_base   = cos_self(base | Bedingung) - cos_self(base | Referenz)")
    print("  Residuum = d_cos(delta) - d_base")
    print("  Residuum > 0  -> Delta-Effekt ist NICHT durch Homogenisierung erklaerbar")
    print("=" * 96)

    hdr2 = f"{'L':>3}"
    for name in data:
        if name != ref:
            hdr2 += f" | {name:>11} {'d_base':>8} {'resid':>8}"
    print(hdr2)
    print("-" * len(hdr2))

    contrast = {}
    for l in layers:
        if "base" not in data[ref]:
            continue
        base_ref = mean_pairwise_cos(data[ref]["base"][:, l, :])
        line = f"{l:>3}"
        contrast[l] = {}
        for name, arms in data.items():
            if name == ref:
                continue
            if "base" not in arms:
                line += f" | {'—':>11} {'—':>8} {'—':>8}"
                continue
            base_c = mean_pairwise_cos(arms["base"][:, l, :])
            d_base = base_c - base_ref
            d_delta = res[l][name]["delta"]
            resid = d_delta - d_base
            contrast[l][name] = {"d_delta": d_delta, "d_base": d_base,
                                 "resid": resid}
            line += f" | {base_c:>11.4f} {d_base:>+8.4f} {resid:>+8.4f}"
        print(line)

    # ---- Aggregat L30-34 (der Kernbereich)
    print("\n" + "=" * 96)
    print("AGGREGAT Layer 30-34")
    print("=" * 96)
    deep = [l for l in layers if l >= 30]
    if deep:
        print(f"{'Bedingung':<18} {'d_delta':>10} {'d_base':>10} "
              f"{'Residuum':>10} {'p (delta)':>11}")
        print("-" * 64)
        agg = {}
        for name in data:
            if name == ref or not deep:
                continue
            if name not in contrast[deep[0]]:
                continue
            dd = np.mean([contrast[l][name]["d_delta"] for l in deep])
            db = np.mean([contrast[l][name]["d_base"] for l in deep])
            rs = np.mean([contrast[l][name]["resid"] for l in deep])
            ps = [res[l][name]["p"] for l in deep]
            agg[name] = {"d_delta": dd, "d_base": db, "resid": rs,
                         "p_max": max(ps)}
            print(f"{name:<18} {dd:>+10.4f} {db:>+10.4f} {rs:>+10.4f} "
                  f"{max(ps):>11.5f}")

        # ---- Die eigentliche Frage
        print("\n" + "=" * 96)
        print("ANTWORT AUF DIE FRAGE")
        print("=" * 96)
        if "prompt-clean" in agg and "CitMind" in agg:
            c, m = agg["prompt-clean"], agg["CitMind"]
            print(f"  Residuum  prompt-clean = {c['resid']:+.4f}")
            print(f"  Residuum  CitMind      = {m['resid']:+.4f}")
            print(f"  Differenz              = {m['resid'] - c['resid']:+.4f}")
            if m["resid"] > c["resid"] + 0.02:
                print("  -> CitMind STEIGERT das Residuum gegenueber prompt-clean.")
            elif m["resid"] < c["resid"] - 0.02:
                print("  -> CitMind SENKT das Residuum gegenueber prompt-clean.")
            else:
                print("  -> Kein Unterschied im Residuum (|d| < 0.02).")
            print()
            print(f"  d_base    prompt-clean = {c['d_base']:+.4f}")
            print(f"  d_base    CitMind      = {m['d_base']:+.4f}")
            if m["d_base"] > c["d_base"] + 0.02:
                print("  -> CitMind HOMOGENISIERT staerker als prompt-clean.")
            elif m["d_base"] < c["d_base"] - 0.02:
                print("  -> CitMind homogenisiert SCHWAECHER als prompt-clean.")
            else:
                print("  -> Homogenisierung vergleichbar.")
        else:
            print("  Beide Bedingungen noetig fuer den Direktvergleich.")

    # ---- CI-Tabelle fuer die Referenz und die Bedingungen
    print("\n" + "=" * 96)
    print("BOOTSTRAP-CI (10k) der cos_self-Werte, Layer 30-34")
    print("=" * 96)
    for l in [x for x in layers if x >= 30]:
        parts = []
        for name, arms in data.items():
            d = arms["wide"][:, l, :] - arms["narrow"][:, l, :]
            lo, hi = boot_ci(d)
            parts.append(f"{name}: [{lo:.3f},{hi:.3f}]")
        print(f"  L{l:>2}  " + "  ".join(parts))

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "prompt_conditions_compare.json")
    with open(p, "w") as f:
        json.dump({"conditions": list(data.keys()),
                   "per_layer": {str(k): v for k, v in res.items()},
                   "contrast": {str(k): v for k, v in contrast.items()}},
                  f, indent=2)
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
