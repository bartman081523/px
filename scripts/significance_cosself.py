"""Signifikanz des Kernbefunds: cos_self(sys) vs cos_self(nosys).

Warum Permutation und nicht t-Test:
  cos_self ist der Mittelwert über alle Paare der 24 Probe-Differenzvektoren
  — die Werte sind also nicht unabhängig. Ein t-Test auf Einzelwerten würde
  Unabhängigkeit unterstellen.

  Sauberer Test: Gruppen-Permutation. Unter H0 ("der Systemprompt ändert
  nichts an der Richtungskohärenz") sind die 48 Differenzvektoren (24 sys +
  24 nosys) austauschbar. Wir mischen sie zufällig in zwei Gruppen à 24 und
  vergleichen die cos_self-Differenz mit der beobachteten.

  Effizienz: die Kosinusmatrix aller 48 Vektoren wird EINMAL berechnet.
  Jede Permutation ist dann nur ein Summenzugriff auf vorberechnete
  Block-Summen — kein erneutes Skalarprodukt.

Aufruf:
  python scripts/significance_cosself.py
"""
import json
import os

import numpy as np

CAP = "/run/media/julian/ML2/px_captures"
NPY = os.path.join(CAP, "npy")
OUT = os.path.join(CAP, "analysis")
RNG = np.random.default_rng(20261212)
N_PERM = 200000
N_BOOT = 10000
LAYERS = [26, 27, 28, 30, 32, 33, 34]


def load(arm, sp):
    p = os.path.join(NPY, f"probe_{sp}_{arm}_probe.npy")
    return np.load(p).astype(np.float32) if os.path.exists(p) else None


def prep(D):
    """D: (n, d) -> (unit-norm rows, norm)"""
    nrm = np.linalg.norm(D, axis=1, keepdims=True)
    return D / (nrm + 1e-12), nrm.ravel()


def mean_upper(C, n):
    """Mittelwert der strikten oberen Dreiecksmatrix einer n×n-Matrix."""
    iu = np.triu_indices(n, k=1)
    return float(C[iu].mean())


def main():
    data = {}
    for sp in ("sys", "nosys"):
        w, n = load("wide", sp), load("narrow", sp)
        if w is None or n is None:
            print(f"fehlt: {sp}")
            return
        data[sp] = (w, n)

    print("=" * 80)
    print("KERNBEFUND — cos_self der WIDE-NARROW-Differenzvektoren")
    print("  cos_self ~1: alle Probes verschieben sich in DIESELBE Richtung")
    print("  cos_self ~0: jede Probe verschiebt sich anders")
    print("=" * 80)

    results = {}
    print(f"\n{'L':>3} {'sys':>8} {'nosys':>8} {'delta':>8} {'p_perm':>9} "
          f"{'CI95_sys':>17} {'CI95_nosys':>17}")
    print("-" * 84)

    for l in LAYERS:
        Ws, Ns = data["sys"]
        Wn, Nn = data["nosys"]
        n = Ws.shape[0]

        Ds = Ws[:, l, :] - Ns[:, l, :]          # (n,d)
        Dn = Wn[:, l, :] - Nn[:, l, :]
        Us, _ = prep(Ds)
        Un, _ = prep(Dn)
        s_obs = mean_upper(Us @ Us.T, n)
        n_obs = mean_upper(Un @ Un.T, n)

        # --- Gruppen-Permutation, vektorisiert über die Block-Struktur
        # Kombiniere: [sys(0..n-1), nosys(n..2n-1)]
        U = np.vstack([Us, Un])                 # (2n, d)
        C = U @ U.T                             # (2n, 2n) einmal
        np.fill_diagonal(C, 0.0)
        tri = np.triu(np.ones((2 * n, 2 * n)), k=1)

        null = np.empty(N_PERM)
        for p_i in range(N_PERM):
            perm = RNG.permutation(2 * n)
            a, b = perm[:n], perm[n:]
            Ca = C[np.ix_(a, a)]
            Cb = C[np.ix_(b, b)]
            ma = (Ca * np.triu(np.ones((n, n)), k=1)).sum() / (n * (n - 1) / 2)
            mb = (Cb * np.triu(np.ones((n, n)), k=1)).sum() / (n * (n - 1) / 2)
            null[p_i] = ma - mb
        obs = s_obs - n_obs
        p_perm = float((np.abs(null) >= abs(obs)).mean())

        # --- Bootstrap-CI (gepaart: gleiche Index-Resamples für sys/nosys)
        bs, bn = [], []
        for _ in range(N_BOOT):
            idx = RNG.integers(0, n, n)
            Us_b, Un_b = Us[idx], Un[idx]
            bs.append(mean_upper(Us_b @ Us_b.T, n))
            bn.append(mean_upper(Un_b @ Un_b.T, n))
        ci_s = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
        ci_n = (float(np.percentile(bn, 2.5)), float(np.percentile(bn, 97.5)))

        results[l] = {
            "cos_self_sys": s_obs, "cos_self_nosys": n_obs, "delta": obs,
            "p_perm": p_perm, "ci_sys": ci_s, "ci_nosys": ci_n,
            "null_mean": float(null.mean()), "null_sd": float(null.std()),
        }
        print(f"{l:>3} {s_obs:>8.4f} {n_obs:>8.4f} {obs:>+8.4f} {p_perm:>9.5f} "
              f"[{ci_s[0]:>6.3f},{ci_s[1]:>6.3f}] "
              f"[{ci_n[0]:>6.3f},{ci_n[1]:>6.3f}]")

    print("\n" + "-" * 84)
    for name, layers in (("L26-34", LAYERS),
                         ("L30-34", [l for l in LAYERS if l >= 30])):
        d = np.mean([results[l]["delta"] for l in layers])
        pmin = min(results[l]["p_perm"] for l in layers)
        pmax = max(results[l]["p_perm"] for l in layers)
        print(f"  {name}: mean delta = {d:+.4f}   "
              f"p_perm Spanne = [{pmin:.5f}, {pmax:.5f}]")

    # --- Gegencheck: rel_norm (ist der Effekt nur "mehr Störung"?)
    print("\n" + "=" * 80)
    print("GEGENCHECK — relative Eingriffsstärke rel_norm")
    print("  Wenn sys nur STAERKER stoert, waere rel_norm(sys) > rel_norm(nosys).")
    print("=" * 80)
    print(f"{'L':>3} {'sys':>8} {'nosys':>8} {'delta':>8}  Lesart")
    rn_out = {}
    for l in LAYERS:
        Ws, Ns = data["sys"]
        Wn, Nn = data["nosys"]
        rs = float((np.linalg.norm(Ws[:, l, :] - Ns[:, l, :], axis=1) /
                    (np.linalg.norm(Ws[:, l, :], axis=1) + 1e-12)).mean())
        rn = float((np.linalg.norm(Wn[:, l, :] - Nn[:, l, :], axis=1) /
                    (np.linalg.norm(Wn[:, l, :], axis=1) + 1e-12)).mean())
        rn_out[l] = {"sys": rs, "nosys": rn, "delta": rs - rn}
        tag = ("sys stoert STAERKER" if rs - rn > 0.02 else
               "sys stoert SCHWAECHER" if rs - rn < -0.02 else "gleich")
        print(f"{l:>3} {rs:>8.4f} {rn:>8.4f} {rs - rn:>+8.4f}  {tag}")

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "significance_cosself.json")
    with open(p, "w") as f:
        json.dump({"cos_self": {str(k): v for k, v in results.items()},
                   "rel_norm": {str(k): v for k, v in rn_out.items()}}, f, indent=2)
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
