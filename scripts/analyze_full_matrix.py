"""Vollmatrix-Auswertung: 2 Fragensätze x 2 Systemprompt-Zustände x 3 Arme.

Erwartet 12 Capture-JSONs in /run/media/julian/ML2/px_captures/:
  q1_sys_{wide,base,narrow}   q1_nosys_{wide,base,narrow}
  q2_sys_{wide,base,narrow}   q2_nosys_{wide,base,narrow}

Metriken, die pro Lauf verglichen werden:
  Decoder-Genauigkeit   L50/L90 (Layer, ab dem top1_match >= 0.5 / 0.9)
                        final_kl (Selbstkontrolle: muss ~0 sein)
  Relay-Wirkung         dwidth_cos bei L25 vs L26 (Sprung an der Injektion)
  Rekursions-Signatur   loop_cos je Layer (Konvergenz ueber die Zeit)
  Trajektorie           traj_stab (1 - mittlere cos-Distanz aufeinander-
                        folgender Turn-Mittelwerte), turn_spread
  Norm                  norm_mean je Layer (Normwachstum)

Wichtig zur Ehrlichkeit: die Laeufe sind greedy (do_sample=False), also ist
der Text zwischen den Armen NICHT identisch — anders als bei den Probes.
Ein WIDE/base/narrow-Unterschied im Decode-Kanal ist daher nicht rein
mechanisch, sondern Text + Zustand vermischt. Die Probes bleiben der kausale
Test; diese Matrix ist der oekologische.

Aufruf:
  python scripts/analyze_full_matrix.py
  python scripts/analyze_full_matrix.py --csv out.csv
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
QS = ["q1", "q2"]
SPS = ["sys", "nosys"]
ARMS = ["wide", "base", "narrow"]
KEY_LAYERS = [16, 21, 25, 26, 27, 30, 33, 34]


def load_json(tag):
    p = os.path.join(CAP, f"{tag}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def load_npy(tag):
    p = os.path.join(NPY, f"{tag}_decode.npy")
    if not os.path.exists(p):
        return None, None
    H = np.load(p)
    if H.ndim != 3:
        return None, None
    m = np.load(os.path.join(NPY, f"{tag}_meta.npz"))
    return H.astype(np.float32), m["turns"]


def traj_stability(H, turns, layer):
    """1 - mittlere cos-Distanz aufeinanderfolgender Turn-Mittelwerte."""
    uniq = np.unique(turns)
    if len(uniq) < 2:
        return float("nan")
    vecs = [H[turns == t][:, layer, :].mean(0) for t in uniq]
    cs = []
    for i in range(len(vecs) - 1):
        a, b = vecs[i], vecs[i + 1]
        n = np.linalg.norm(a) * np.linalg.norm(b)
        cs.append(float(a @ b / (n + 1e-12)))
    return 1.0 - float(np.mean([1.0 - c for c in cs]))


def first_layer(d, key, thresh):
    for k in sorted(d["layers"], key=int):
        if d["layers"][k].get(key, 0) >= thresh:
            return int(k)
    return None


def collect():
    rows = []
    for q in QS:
        for sp in SPS:
            for arm in ARMS:
                tag = f"{q}_{sp}_{arm}"
                d = load_json(tag)
                row = {"tag": tag, "q": q, "sp": sp, "arm": arm,
                       "present": d is not None}
                if d is not None:
                    L = d.get("layers", {})
                    row["n_dec"] = d.get("n_decode_steps", 0)
                    row["n_tok"] = sum(t.get("n_tokens", 0)
                                       for t in d.get("turns", []))
                    row["elapsed_s"] = d.get("elapsed_s")
                    row["final_kl"] = L.get("34", {}).get("kl_mean")
                    row["l50"] = first_layer(d, "top1_match", 0.5)
                    row["l90"] = first_layer(d, "top1_match", 0.9)
                    row["ent34"] = L.get("34", {}).get("entropy_mean")
                    row["dwidth_l25"] = L.get("25", {}).get("dwidth_cos_mean")
                    row["dwidth_l26"] = L.get("26", {}).get("dwidth_cos_mean")
                    row["loop_cos_26"] = L.get("26", {}).get("loop_cos")
                    row["norm_34"] = L.get("34", {}).get("norm_mean")
                    H, turns = load_npy(tag)
                    if H is not None:
                        row["traj_stab_34"] = traj_stability(H, turns, 34)
                        row["traj_stab_26"] = traj_stability(H, turns, 26)
                        row["T"] = int(H.shape[0])
                    else:
                        row["traj_stab_34"] = None
                        row["traj_stab_26"] = None
                        row["T"] = 0
                rows.append(row)
    return rows


def fmt(v, w=7, p=3):
    if v is None:
        return "—".rjust(w)
    if isinstance(v, float) and np.isnan(v):
        return "nan".rjust(w)
    if isinstance(v, float):
        return f"{v:>{w}.{p}f}"
    return f"{v:>{w}}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(OUT, "full_matrix.csv"))
    args = ap.parse_args()

    rows = collect()
    have = [r for r in rows if r["present"]]
    missing = [r["tag"] for r in rows if not r["present"]]

    print("=" * 92)
    print(f"VOLLMATRIX — {len(have)}/12 Laeufe vorhanden")
    if missing:
        print(f"  fehlt: {', '.join(missing)}")
    print("=" * 92)

    print(f"\n{'tag':<16} {'T':>5} {'tok':>6} {'L50':>5} {'L90':>5} "
          f"{'finalKL':>9} {'dW25':>8} {'dW26':>8} {'loop26':>7} "
          f"{'tstab34':>8}")
    print("-" * 92)
    for r in have:
        print(f"{r['tag']:<16} {fmt(r.get('T'),5,0)} {fmt(r.get('n_tok'),6,0)} "
              f"{fmt(r.get('l50'),5,0)} {fmt(r.get('l90'),5,0)} "
              f"{fmt(r.get('final_kl'),9,5)} {fmt(r.get('dwidth_l25'),8)} "
              f"{fmt(r.get('dwidth_l26'),8)} {fmt(r.get('loop_cos_26'),7)} "
              f"{fmt(r.get('traj_stab_34'),8)}")

    # --- Arm-Vergleich je Zelle
    print("\n" + "=" * 92)
    print("ARM-VERGLEICH je Zelle (Fragen x Systemprompt-Zustand)")
    print("  Achtung: greedy, aber Text divergiert zwischen Armen ->")
    print("  oekologisch, nicht kausal. Kausal sind die Probes.")
    print("=" * 92)
    print(f"{'Zelle':<12} {'Arm':<8} {'tok':>6} {'L50':>5} {'tstab34':>8} "
          f"{'dW26':>8} {'loop26':>7}")
    print("-" * 60)
    for q in QS:
        for sp in SPS:
            for arm in ARMS:
                r = next((x for x in rows
                          if x["tag"] == f"{q}_{sp}_{arm}"), None)
                if not r or not r["present"]:
                    continue
                print(f"{q+'/'+sp:<12} {arm:<8} {fmt(r.get('n_tok'),6,0)} "
                      f"{fmt(r.get('l50'),5,0)} {fmt(r.get('traj_stab_34'),8)} "
                      f"{fmt(r.get('dwidth_l26'),8)} {fmt(r.get('loop_cos_26'),7)}")
            print()

    # --- Aggregat: traj_stab je Arm (ueber beide Fragen x sp-Zustaende)
    print("=" * 92)
    print("AGGREGAT traj_stab(L34) je Arm — Mittel ueber alle vorhandenen Zellen")
    print("=" * 92)
    for arm in ARMS:
        vals = [r["traj_stab_34"] for r in have
                if r["arm"] == arm and r.get("traj_stab_34") is not None]
        if vals:
            print(f"  {arm:<8} n={len(vals)}  mean={np.mean(vals):.4f}  "
                  f"sd={np.std(vals, ddof=1) if len(vals) > 1 else float('nan'):.4f}  "
                  f"werte={[round(v,4) for v in vals]}")

    # --- Selbstkontrolle
    print("\n" + "=" * 92)
    print("SELBSTKONTROLLE")
    print("=" * 92)
    bad = [r["tag"] for r in have
           if r.get("final_kl") is None or abs(r["final_kl"]) > 1e-6]
    print(f"  final_kl == 0 (Lens exakt): "
          f"{'ALLE OK' if not bad else 'FEHLER bei ' + ', '.join(bad)}")
    rel = [r for r in have
           if r.get("dwidth_l26") is not None
           and r.get("dwidth_l25") is not None]
    if rel:
        jumps = [abs(r["dwidth_l26"] - r["dwidth_l25"]) for r in rel]
        print(f"  Relay-Sprung |dW26-dW25|: min={min(jumps):.4f} "
              f"max={max(jumps):.4f} (Basis-Arm sollte ~0 sein)")

    os.makedirs(OUT, exist_ok=True)
    with open(args.csv, "w", encoding="utf-8") as f:
        cols = ["tag", "q", "sp", "arm", "present", "T", "n_tok", "n_dec",
                "elapsed_s", "l50", "l90", "final_kl", "ent34",
                "dwidth_l25", "dwidth_l26", "loop_cos_26", "norm_34",
                "traj_stab_26", "traj_stab_34"]
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join("" if r.get(c) is None else str(r.get(c))
                             for c in cols) + "\n")
    print(f"\n-> {args.csv}")
    with open(os.path.join(OUT, "full_matrix.json"), "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
