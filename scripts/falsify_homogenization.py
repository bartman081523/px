"""Falsifikationstest: Ist der cos_self-Effekt nur Input-Homogenisierung?

Der Befund (cos_self der WIDE-NARROW-Differenz ist MIT Systemprompt höher
als OHNE) hat zwei konkurrierende Erklärungen:

  H1 (interessant, User-Hypothese):
      Der Systemprompt schärft den Zugriff auf endogene Zustands-
      Repräsentationen. Die relay-induzierte Richtung wird dadurch
      "besser getragen" — die Perturbation bleibt über die Layer kohärent.

  H2 (banal, muss ausgeschlossen werden):
      Der Systemprompt macht die Hidden States über verschiedene Prompts
      hinweg ÄHNLICHER. Dann durchlaufen die Perturbationen ähnlichere
      nichtlineare Transformationen und bleiben deshalb kohärent — ohne
      dass irgendetwas "geschärft" wäre.

Unterscheidung:
  Wenn H2 gilt, muss cos_self der BASIS-Zustände (wide-Arm ohne
  Relay-Effekt bzw. BASE-Arm) mit Sys ebenfalls höher sein als ohne.
  Ist die Basis-Kohärenz gleich, aber die Delta-Kohärenz verschieden,
  ist H2 als alleinige Erklärung ausgeschlossen.

Zusätzlich: Norm-Verhältnis. Wenn Sys die Zustände nur "größer" macht,
wäre norm(sys) > norm(nosys) bei gleicher Richtungsstruktur.

Aufruf:
  python scripts/falsify_homogenization.py
"""
import json
import os

import numpy as np

CAP = "/run/media/julian/ML2/px_captures"
NPY = os.path.join(CAP, "npy")
OUT = os.path.join(CAP, "analysis")
LAYERS = [16, 21, 25, 26, 27, 30, 33, 34]


def load(arm, sp):
    p = os.path.join(NPY, f"probe_{sp}_{arm}_probe.npy")
    return np.load(p).astype(np.float32) if os.path.exists(p) else None


def mean_pairwise_cos(X):
    """X: (n, D) -> mittlerer paarweiser Kosinus."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    C = Xn @ Xn.T
    iu = np.triu_indices(X.shape[0], k=1)
    return float(C[iu].mean())


def main():
    arms = {}
    for sp in ("sys", "nosys"):
        for a in ("wide", "narrow", "base"):
            v = load(a, sp)
            if v is not None:
                arms[(sp, a)] = v
    print("geladen:", sorted({k[0] for k in arms}), "| Arme:",
          sorted({k[1] for k in arms}))

    need = [("sys", "base"), ("nosys", "base")]
    if not all(k in arms for k in need):
        print("BASE-Arm fehlt — Test nicht durchführbar.")
        return

    print("\n" + "=" * 76)
    print("TEST H2 — Basis-Kohärenz über die Probes (ohne Relay-Effekt)")
    print("  cos_self der Zustände SELBST, im BASE-Arm (kein Relay).")
    print("  Wenn Sys die Inputs homogenisiert, muss das hier steigen.")
    print("=" * 76)
    print(f"\n{'L':>3} {'sys':>9} {'nosys':>9} {'delta':>9}  Lesart")
    print("-" * 66)
    hom = {}
    for l in LAYERS:
        cs = mean_pairwise_cos(arms[("sys", "base")][:, l, :])
        cn = mean_pairwise_cos(arms[("nosys", "base")][:, l, :])
        hom[l] = (cs, cn, cs - cn)
        tag = ("Sys HOMOGENER" if cs - cn > 0.02 else
               "Sys DIVERSER" if cs - cn < -0.02 else "kein Unterschied")
        print(f"{l:>3} {cs:>9.4f} {cn:>9.4f} {cs - cn:>+9.4f}  {tag}")

    print("\n" + "=" * 76)
    print("TEST H2b — Norm-Verhältnis (macht Sys die Zustände nur größer?)")
    print("=" * 76)
    print(f"{'L':>3} {'sys':>10} {'nosys':>10} {'ratio':>9}")
    for l in LAYERS:
        ns = float(np.linalg.norm(arms[("sys", "base")][:, l, :], axis=1).mean())
        nn = float(np.linalg.norm(arms[("nosys", "base")][:, l, :], axis=1).mean())
        print(f"{l:>3} {ns:>10.2f} {nn:>10.2f} {ns / nn:>9.4f}")

    print("\n" + "=" * 76)
    print("GEGENÜBERSTELLUNG — Delta-Kohärenz vs Basis-Kohärenz")
    print("=" * 76)
    print(f"{'L':>3} {'d_cos(delta)':>14} {'d_cos(base)':>13}  "
          f"{'d_delta - d_base':>17}  Lesart")
    print("-" * 92)
    out = {}
    for l in LAYERS:
        if ("sys", "wide") not in arms or ("sys", "narrow") not in arms:
            continue
        ds = mean_pairwise_cos(arms[("sys", "wide")][:, l, :] -
                               arms[("sys", "narrow")][:, l, :])
        dn = mean_pairwise_cos(arms[("nosys", "wide")][:, l, :] -
                               arms[("nosys", "narrow")][:, l, :])
        d_delta = ds - dn
        d_base = hom[l][2]
        resid = d_delta - d_base
        out[l] = {"d_delta": d_delta, "d_base": d_base, "resid": resid}
        tag = ("Delta-Effekt > Basis-Effekt" if resid > 0.02 else
               "durch Basis erklaerbar" if resid < -0.02 else "unklar")
        print(f"{l:>3} {d_delta:>+14.4f} {d_base:>+13.4f} "
              f"{resid:>+17.4f}  {tag}")

    # Verdict
    print("\n" + "=" * 76)
    print("VERDICT")
    print("=" * 76)
    post = [l for l in LAYERS if l >= 26]
    if post:
        mean_delta = np.mean([out[l]["d_delta"] for l in post if l in out])
        mean_base = np.mean([out[l]["d_base"] for l in post if l in out])
        mean_resid = np.mean([out[l]["resid"] for l in post if l in out])
        print(f"  L>=26:  d_cos(delta)={mean_delta:+.4f}   "
              f"d_cos(base)={mean_base:+.4f}   Residuum={mean_resid:+.4f}")
        if abs(mean_base) < 0.02 and abs(mean_delta) > 0.05:
            print("  -> H2 (Input-Homogenisierung) ist als ALLEINIGE Erklärung")
            print("     ausgeschlossen: die Basis-Kohärenz ist unverändert,")
            print("     die Delta-Kohärenz steigt deutlich.")
        elif mean_resid > 0.02:
            print("  -> Delta-Effekt übersteigt den Basis-Effekt; H2 erklärt")
            print("     nur einen Teil. Rest ist richtungsspezifisch.")
        else:
            print("  -> H2 kann den Effekt weitgehend erklären. Der Befund")
            print("     ist NICHT als 'geschärfter Zustandszugriff' lesbar.")
            print("     (Ehrlich: Hypothese nicht gestützt.)")

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "homogenization_test.json")
    with open(p, "w") as f:
        json.dump({"hom": {str(k): list(v) for k, v in hom.items()},
                   "contrast": {str(k): v for k, v in out.items()}}, f, indent=2)
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
