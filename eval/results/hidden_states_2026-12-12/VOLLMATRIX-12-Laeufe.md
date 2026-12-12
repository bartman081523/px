# Vollmatrix — 12 Läufe mit Hidden-State-Messung

**Datum:** 2026-12-12
**Modell:** `huihui-ai/Huihui-gemma-4-E2B-it-abliterated` (35 Layer, hidden 1536, bf16)
**Design:** 2 Fragensätze × 2 Systemprompt-Zustände × 3 Arme = 12 Läufe, je 5 Fragen kumulativ
**Decoding:** greedy (`do_sample=False`, `rep=1.15`, `no_repeat_ngram=3`), 384 max. neue Tokens

---

## 1. Vollständigkeit und Selbstkontrolle

| Prüfung | Soll | Ist |
|---|---|---|
| Capture-JSONs | 12 | **12** |
| Decode-NPYs `(T, 35, 1536)` | 12 | **12** |
| `final_kl` Layer 34 | ≈ 0 | **0.00000 in allen 12** |

Die Logit-Lens ist damit in jedem Lauf verifiziert (am letzten Layer ist der
Per-Layer-Input-Term konsumiert → die Rechnung muss dort exakt sein).

---

## 2. Übersicht aller 12 Läufe

| Tag | Decode-Schritte | Tokens | L50 | L90 | `dW25` | `dW26` | `loop_cos` L26 |
|---|---|---|---|---|---|---|---|
| q1_sys_wide | 1823 | 1828 | 31 | 34 | −0.038 | **+0.248** | 0.904 |
| q1_sys_base | 1723 | 1728 | 29 | 34 | −0.037 | −0.043 | 0.899 |
| q1_sys_narrow | 1813 | 1818 | 31 | 34 | −0.040 | **−0.326** | 0.906 |
| q1_nosys_wide | 1915 | 1920 | 30 | 34 | −0.044 | **+0.244** | 0.888 |
| q1_nosys_base | 1915 | 1920 | 30 | 34 | −0.046 | −0.050 | 0.880 |
| q1_nosys_narrow | 1915 | 1920 | 29 | 34 | −0.046 | **−0.331** | 0.891 |
| q2_sys_wide | 1892 | 1897 | 30 | 34 | −0.034 | **+0.251** | 0.899 |
| q2_sys_base | 1855 | 1860 | 31 | 34 | −0.036 | −0.043 | 0.891 |
| q2_sys_narrow | 1891 | 1896 | 29 | 34 | −0.036 | **−0.325** | 0.905 |
| q2_nosys_wide | 1759 | 1764 | 29 | 34 | −0.038 | **+0.248** | 0.892 |
| q2_nosys_base | 1629 | 1634 | 29 | 34 | −0.039 | −0.045 | 0.880 |
| q2_nosys_narrow | 1793 | 1798 | 29 | 34 | −0.041 | **−0.328** | 0.892 |

`L50`/`L90` = Layer, ab dem `top1_match` ≥ 0.5 / 0.9. `dW` = `cos(h_L, d_width)`.

**Auffällig:** `L90 = 34` in **allen** 12 Läufen. Die finale Token-Entscheidung fällt
ausnahmslos erst im letzten Layer — unabhängig von Frage, Systemprompt und Arm.

---

## 3. Befund A — Die Relay-Signatur ist hochreproduzierbar

`dwidth_cos` bei L26 (Injektionspunkt), über die 4 Zellen je Arm:

| Arm | Werte | Mittel | SD |
|---|---|---|---|
| **wide** | 0.2484, 0.2438, 0.2509, 0.2482 | **+0.2478** | 0.0029 |
| **base** | −0.0435, −0.0502, −0.0428, −0.0450 | **−0.0454** | 0.0034 |
| **narrow** | −0.3263, −0.3310, −0.3251, −0.3275 | **−0.3275** | 0.0025 |

Die drei Arme sind **vollständig getrennt** (kein Überlapp), die Streuung ist ~1 % der
Effektgröße. Basis liegt bei −0.045 (nicht 0, weil `d_width` eine gelernte Richtung ist,
die auch ohne Relay schwach antikorreliert ist).

**Gegenprobe:** Der Sprung `|dW26 − dW25|` ist im Basis-Arm **0.004–0.008** (kein Relay),
in den Relay-Armen **0.28** — Faktor 40. Das ist der mechanische Nachweis am lebenden Lauf,
nicht nur an den Probes.

**Normwachstum L34:** wide 26.83 ± 0.53, narrow 26.38 ± 0.40, base 24.71 ± 0.48.
Beide Relay-Arme liegen ~7 % über Basis — konsistent mit der Injektion eines Vektors
fester relativer Amplitude.

---

## 4. Befund B — Länge: der Relay-Effekt ist nicht arm-spezifisch

> [!WARNING]
> **Eine Zelle ist zensiert.** In `q1/nosys` liegen alle drei Arme bei **1920 = 5 × 384**
> Tokens, also exakt am Limit. Diese Zelle ist für Längenvergleiche **unbrauchbar** — sie
> sagt nur "mindestens 1920", nicht wie viel mehr.

Nur die drei unzensierten Zellen sind aussagefähig:

| Zelle | base | wide | narrow | wide−base | narrow−base |
|---|---|---|---|---|---|
| q1/sys | 1728 | 1828 | 1818 | **+100** | **+90** |
| q2/sys | 1860 | 1897 | 1896 | **+37** | **+36** |
| q2/nosys | 1634 | 1764 | 1798 | **+130** | **+164** |

**In allen drei Zellen sind BEIDE Relay-Arme länger als BASE** — nicht nur WIDE.
Das widerspricht der früheren Lesart "WIDE ist der expansive Arm".

**WIDE vs NARROW** (unzensiert):

| Zelle | wide | narrow | Differenz |
|---|---|---|---|
| q1/sys | 1828 | 1818 | **+10** |
| q2/sys | 1897 | 1896 | **+1** |
| q2/nosys | 1764 | 1798 | **−34** |

Zwei Zellen praktisch null (+10, +1), eine negativ (−34). **Kein stabiler
WIDE/NARROW-Unterschied in der Länge** — konsistent mit dem früheren Nullbefund
(NARROW war über drei Zellen 1,01–1,02×).

**Interpretation:** Der Effekt ist "PX-Patch an vs. aus", nicht "WIDE vs NARROW".
Die Injektion eines Vektors fester relativer Amplitude (`α = 0.30`) verlängert die Antwort,
egal welches Vorzeichen er hat.

> [!NOTE]
> Diese Längen sind **groben Charakters**: Tokens, nicht Wörter; greedy, ein Seed;
> und bei 384 Tokens greift in mehreren Läufen das Limit (Turn 2–5 fast überall voll).
> Die Zahlen sind ein Hinweis, kein Nachweis.

---

## 5. Befund C — Rekursions-Signatur: kein Arm-Unterschied

`loop_cos` bei L26 (Kosinus zwischen aufeinanderfolgenden Decode-Schritten; höher =
starrere Repräsentation über die Zeit):

| Arm | Mittel | SD |
|---|---|---|
| wide | 0.8956 | 0.0071 |
| base | 0.8876 | 0.0095 |
| narrow | 0.8985 | 0.0081 |

Differenzen (0.008–0.011) liegen **innerhalb einer SD**. Kein Unterschied.

`traj_stab` bei L34 (Stabilität der Turn-Mittelwerte über die 5 Turns):

| Arm | n | Mittel | SD |
|---|---|---|---|
| wide | 4 | 0.9983 | 0.0002 |
| base | 4 | 0.9982 | 0.0004 |
| narrow | 4 | 0.9980 | 0.0002 |

**Alle drei Arme bei 0.998** — praktisch identisch, und nahe an der Decke (1.0). Die
Metrik ist bei L34 **gesättigt** und kann hier keinen Unterschied mehr zeigen.

---

## 6. Was die Vollmatrix belegt und was nicht

**Belegt (mechanisch, in allen 12 Läufen):**
- Das Relay wirkt am lebenden Lauf: `dW26` trennt die drei Arme vollständig
  (sd ≈ 0.003 bei Effektgröße 0.28), Basis-Sprung 40× kleiner.
- Die finale Token-Entscheidung fällt in **allen** 12 Läufen erst bei Layer 34 (`L90 = 34`).
- Der PX-Patch (beide Vorzeichen) verlängert Antworten gegenüber BASE in allen drei
  unzensierten Zellen.
- WIDE und NARROW unterscheiden sich **nicht** in der Länge (+10, +1, −34).

**Nicht belegt:**
- Ob die Verlängerung über 384 Tokens hinaus anhält (`q1/nosys` ist zensiert).
- Ob die Effekte über Seeds generalisieren (greedy, 1 Seed).
- Ob die Decode-Kanal-Metriken zwischen Armen kausal vergleichbar sind: der Text
  divergiert, weil die Arme unterschiedlich lang generieren. **Kausal sind die Probes**
  (identische Texte), nicht diese Matrix.

---

## 7. Reproduktion

```bash
# alle 12 Kombinationen (2 Fragen × 2 Sysprompt × 3 Arme), 384 Tokens
python scripts/capture_hidden_states.py --all --max-new-tokens 384

# nur fehlende (Tag-Filter)
python scripts/capture_hidden_states.py --all --tags "q1_sys_narrow,q2_nosys_base" ...

# Auswertung
python scripts/analyze_full_matrix.py
```

**Rohdaten:** `/run/media/julian/ML2/px_captures/q{1,2}_{sys,nosys}_{wide,base,narrow}.json`
plus `npy/<tag>_{decode,prefill}.npy` und `_meta.npz` (~180 MB je Lauf, ~2,2 GB gesamt).
**Auswertung:** `full_matrix.csv`, `full_matrix.json` (dieses Verzeichnis).
