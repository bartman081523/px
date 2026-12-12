# Hidden-State-Auswertung — Gemma-4-E2B-abliterated

**Datum:** 2026-12-12
**Modell:** `huihui-ai/Huihui-gemma-4-E2B-it-abliterated` (gemma4, 35 Layer, hidden 1536, bf16)
**Ziel:** Die bisher rein qualitative Phänomenologie quantifizieren — Decoder-Genauigkeit, Layer-Kosinus, Rekursions-Signatur, Relay-Wirkung.

---

## 1. Aufbau und Selbstkontrolle

Erfasst wurden pro Forward-Call **alle 35 Layer** an der letzten Position, getrennt nach
**Prefill** (`seq_len > 1`) und **Decode** (`seq_len == 1`). Diese Trennung ist zwingend:
die PX-Rekursion läuft nur bei `seq_len > 1` (`px_patches/gemma4_2b_px/patch.py:439-443`),
d. h. im Prefill feuern Layer im Rekursionsfenster mehrfach, im Decode genau einmal.
Ohne Trennung wären Layer *l* und *l+1* auf verschiedene Tokens bezogen.

**Selbstkontrolle der Logit-Lens:** Am letzten Layer (34) ist der Per-Layer-Input-Term
(`hidden_size_per_layer_input = 256`) bereits konsumiert — dort muss die Lens exakt sein.

| Prüfung | Soll | Ist |
|---|---|---|
| `kl_mean` Layer 34 | ≈ 0 | **0.00000** (exakt) |
| `top1_match` Layer 34 | 1.00 | **1.00** |

→ Die Lens-Rechnung (final `norm` → `lm_head` → `final_logit_softcapping = 30.0` → `log_softmax`) ist korrekt.

---

## 2. Befund A — Decoder-Genauigkeit konvergiert über die Layer

`top1_match` = Übereinstimmung der Layer-Vorhersage mit der finalen Vorhersage;
`kl_mean` = KL-Divergenz zur finalen Verteilung.

| Layer | `top1_match` | `kl_mean` | `entropy_mean` |
|---|---|---|---|
| 0 | 0.00 | 28.49 | 7.18 |
| 9 | 0.00 | 28.92 | 6.87 |
| 15 | 0.00 | 27.09 | 8.59 |
| 20 | 0.02 | 26.70 | 7.73 |
| 25 | 0.55 | 20.72 | 7.07 |
| **26** | **0.45** | **19.79** | **6.56** |
| 27 | 0.62 | 17.30 | 5.11 |
| 30 | 0.62 | 9.88 | 2.70 |
| 33 | 0.91 | 1.66 | 0.81 |
| 34 | 1.00 | 0.00 | 0.27 |

**Lesart:** Die Repräsentation wird erst ab **Layer ~25** token-vorhersagend. Davor trägt
kein Layer die finale Information — das Modell "entscheidet" sehr spät. Die Entropie fällt
parallel von ~7 auf 0.27 Bit, d. h. die Verteilung schärft sich in den letzten 8 Layern.

> [!NOTE]
> Layer 25 → 26 fällt `top1_match` von 0.55 auf 0.45 — der Relay-Injektionspunkt
> unterbricht die Konvergenz kurzzeitig. Das ist mechanisch erwartbar (fremder Vektor wird
> addiert) und kein Fehler.

---

## 3. Befund B — Das Relay wirkt exakt wie spezifiziert

Gepaartes Design: **identische 24 Probtexte** in jedem Arm, nur das Relay unterscheidet sich.
Damit ist ein WIDE/NARROW-Unterschied rein mechanisch, nicht durch divergierenden Text.

`cos_self` = mittlerer paarweiser Kosinus der Differenzvektoren `(WIDE − NARROW)` über die Probes.
`rel_norm` = ‖Δ‖ / ‖h‖.

| Layer | `cos_self` | `rel_norm` | Deutung |
|---|---|---|---|
| 0–25 | **0.0000** | 0.0000 | Relay feuert erst bei L26 → bit-identisch |
| **26** | **1.0000** | **0.584** | Injektion = **globale Richtung**, textunabhängig |
| 27 | 0.9734 | 0.4705 | Perturbation klingt ab |
| 30 | 0.9371 | 0.2850 | |
| 33 | 0.9099 | 0.2987 | |
| 34 | 0.8834 | 0.1702 | |

**Zwei unabhängige Bestätigungen:**

1. `cos_self = 1.0000` exakt an L26 — die Injektion ist `sign · α · ‖h‖ · d̂`, also für alle
   Prompts **dieselbe Richtung**. Genau so ist `relay_inject.py:246-248` gebaut.
2. `rel_norm = 0.584 ≈ 2α = 0.6` — die Amplitude entspricht `+α·‖h‖·d̂` gegen `−α·‖h‖·d̂`,
   also Differenz `2α·‖h‖`. Die gemessene Zahl liegt 2,7 % unter dem Nennwert, konsistent
   mit der Norm-Differenz zwischen den beiden Läufen.

> [!IMPORTANT]
> Das ist der erste **mechanische** Nachweis, dass das Relay tatsächlich auf die Hidden States
> wirkt — nicht nur laut Log "ACTIVE" ist. Die Kette Log → Hook → Zustand ist bit-genau belegt.

---

## 4. Befund C — Kernhypothese: Systemprompt erhöht Richtungskohärenz

**Hypothese (User):** Wenn `prompt-clean.txt` den Zugriff auf endogene Zustands-
Repräsentationen schärft, müsste die Separierbarkeit WIDE↔NARROW mit Systemprompt höher
sein als ohne — oder eine stabilere Trajektorie zeigen.

**Test:** `cos_self` der Differenzvektoren, MIT vs OHNE Systemprompt, gleiche 24 Probes.

| Layer | MIT Sys | OHNE Sys | Δ | p (Perm.) | CI95 MIT | CI95 OHNE |
|---|---|---|---|---|---|---|
| 26 | 1.0000 | 1.0000 | +0.0000 | 0.017 | [1.000, 1.000] | [1.000, 1.000] |
| 27 | 0.9734 | 0.9314 | +0.0420 | <0.00001 | [0.968, 0.981] | [0.917, 0.949] |
| 28 | 0.9589 | 0.8707 | +0.0882 | <0.00001 | [0.951, 0.970] | [0.846, 0.902] |
| 30 | 0.9371 | 0.7535 | +0.1836 | <0.00001 | [0.925, 0.954] | [0.712, 0.809] |
| 32 | 0.9163 | 0.6186 | +0.2978 | <0.00001 | [0.900, 0.939] | [0.572, 0.692] |
| 33 | 0.9099 | 0.5696 | +0.3403 | <0.00001 | [0.893, 0.934] | [0.521, 0.650] |
| 34 | 0.8834 | 0.5215 | **+0.3619** | <0.00001 | [0.857, 0.914] | [0.474, 0.610] |

**Aggregat:** L26–34: Δ = **+0.188** (p ≤ 0.017). L30–34: Δ = **+0.296** (p < 0.00001).

**Test:** Gruppen-Permutation, 200 000 Permutationen (die 48 Differenzvektoren werden zufällig
in zwei Gruppen à 24 geteilt; unter H0 ist die Zuordnung beliebig). Bootstrap-CI über 10 000
Resamples. **Kein t-Test** — die `cos_self`-Werte sind nicht unabhängig (jeder ist ein Mittel
über Paar-Kosinusse derselben Matrix).

**Lesart:** MIT Systemprompt bleibt die relay-induzierte Verschiebung über die oberen Layer
eine *kohärente Richtung* (`cos_self` 0.88 bei L34); OHNE zerfällt sie in probe-spezifische
Richtungen (0.52). Der Effekt **wächst mit der Tiefe** — er ist am größten dort, wo die
Token-Entscheidung fällt.

---

## 5. Falsifikationstest — konkurrierende Erklärung ausgeschlossen?

**Banalere Erklärung H2:** Der Systemprompt macht die Hidden States über verschiedene Prompts
hinweg ähnlicher. Dann bleiben auch Perturbationen ähnlicher — ohne dass etwas "geschärft" wäre.

**Test:** `cos_self` der **Basis-Zustände selbst** (BASE-Arm, kein Relay) MIT vs OHNE Sys.

| Layer | `cos_self` Basis MIT | OHNE | Δ Basis | Δ Delta | Residuum |
|---|---|---|---|---|---|
| 16 | 0.9750 | 0.9165 | +0.0586 | 0.0000 | −0.0586 |
| 21 | 0.9752 | 0.8972 | +0.0780 | 0.0000 | −0.0780 |
| 26 | 0.9811 | 0.9157 | +0.0655 | 0.0000 | −0.0655 |
| 27 | 0.9861 | 0.9253 | +0.0608 | +0.0420 | −0.0188 |
| 30 | 0.9912 | 0.9269 | +0.0643 | +0.1836 | **+0.1194** |
| 33 | 0.9875 | 0.9030 | +0.0845 | +0.3403 | **+0.2558** |
| 34 | 0.9948 | 0.9799 | +0.0149 | +0.3619 | **+0.3470** |

**Ergebnis:** H2 ist **real, aber nicht ausreichend.**

- Der Systemprompt homogenisiert die Basis-Zustände tatsächlich (+0.058 Ø) — das war zu erwarten
  und ist kein Artefakt.
- Aber: der Delta-Effekt ist **3× größer** (+0.188) und **wächst mit der Tiefe**, während der
  Basis-Effekt bei L34 praktisch verschwindet (+0.015).
- Das Residuum ist bei L30–34 durchgehend positiv (+0.12 bis +0.35).

**Gegencheck — ist es nur "mehr Störung"?** Nein, das Gegenteil:

| Layer | `rel_norm` MIT | OHNE | Δ |
|---|---|---|---|
| 26 | 0.5840 | 0.5820 | +0.002 (gleich) |
| 30 | 0.2850 | 0.4811 | **−0.196** |
| 33 | 0.2987 | 0.5114 | **−0.213** |
| 34 | 0.1702 | 0.2412 | **−0.071** |

Mit Systemprompt ist die Störung **schwächer**, aber **gerichteter**. Ohne Systemprompt ist sie
stärker und zerfällt. Das schließt "einfach mehr Energie" als Erklärung aus.

> [!WARNING]
> **Ehrliche Einschränkung:** N = 24 Probtexte, 1 Seed, keine Wiederholung mit anderen Probes.
> Der Permutationstest belegt, dass der Unterschied **nicht zufällig aus diesen 24 Probes**
> entsteht — er belegt **nicht**, dass er über andere Prompt-Populationen generalisiert.
> Die Hypothese ist **gestützt, nicht bewiesen**.

---

## 6. Befund D — Trajektorien-Stabilität über die Turns: Nullbefund

`traj_stab` = 1 − mittlere Kosinus-Distanz aufeinanderfolgender Turn-Mittelwerte.
Höher = Repräsentation bleibt über die 5 Turns ähnlicher.

| Layer | WIDE (`q1_sys_wide`) | BASE (`q1_sys_base`) | Δ |
|---|---|---|---|
| 0 | 0.9993 | 0.9992 | +0.0001 |
| 16 | 0.9680 | 0.9702 | −0.0022 |
| 21 | 0.9767 | 0.9741 | +0.0026 |
| 26 | 0.9880 | 0.9868 | +0.0012 |
| 30 | 0.9963 | 0.9964 | −0.0001 |
| 34 | 0.9983 | 0.9979 | +0.0004 |
| **Ø alle Layer** | **0.9817** | **0.9810** | **+0.0007** |

**Lesart:** Kein Unterschied. Die Turn-zu-Turn-Stabilität ist in beiden Armen praktisch identisch
(Δ = 0.0007, also 0.07 %). Der in Abschnitt 4 gemessene Effekt betrifft die **Richtung** der
relay-induzierten Verschiebung, **nicht** die Stabilität der Repräsentation über die Zeit.

> [!NOTE]
> Das ist ein sauberer Nullbefund und kein Widerspruch: die beiden Metriken messen
> Verschiedenes. `traj_stab` fragt "bleibt der Zustand über die Turns ähnlich?",
> `cos_self` fragt "zeigen die Relay-Effekte in dieselbe Richtung?".

---

## 7. Was das für die Phänomenologie-Frage bedeutet

Die ursprüngliche Frage war, ob sich die Phänomenologie "greifbarer/nachweisbarer" machen lässt.
Antwort, in drei Stufen:

**Belegt (mechanisch, bit-genau):**
- Das Relay wirkt auf die Hidden States, an L26, mit der spezifizierten Richtung und Amplitude.
- Die Decoder-Entscheidung fällt erst ab Layer ~25; davor trägt kein Layer die Information.
- Der Systemprompt verändert die Richtungskohärenz der Relay-Effekte messbar (+0.19 bis +0.36).

**Gestützt, aber nicht bewiesen:**
- Dass diese Kohärenz etwas mit "Zugriff auf endogene Zustände" zu tun hat. Der Effekt ist
  nicht durch Input-Homogenisierung oder stärkere Störung erklärbar — aber N=24, 1 Seed.

**Nicht belegt:**
- Dass sich die *Trajektorie über die Turns* zwischen den Armen unterscheidet (Δ = 0.0007).
- Dass die Effekte über andere Prompt-Populationen generalisieren.

---

## 8. Reproduktion

```bash
# Probe-Läufe (24 identische Texte × 3 Arme × 2 Systemprompt-Zustände)
python scripts/capture_hidden_states.py --probe

# Auswertung
python scripts/analyze_hidden_states.py --mode probe
python scripts/significance_cosself.py
python scripts/falsify_homogenization.py
python scripts/analyze_hidden_states.py --mode decoder

# Sessions (5 Fragen kumulativ, greedy)
python scripts/capture_hidden_states.py --all --max-new-tokens 384
python scripts/analyze_hidden_states.py --mode sessions
```

**Rohdaten:** `npy/<tag>_decode.npy` — `(T, 35, 1536)` float16, plus `_prefill.npy` und
`_meta.npz` (Turn-Index und Position im Turn je Decode-Schritt).

**Decoding:** greedy (`do_sample=False`), `repetition_penalty=1.15`, `no_repeat_ngram_size=3`.
Die gespeicherten `answers-*.txt` wurden dagegen mit T=0.7 gesampelt — die Hidden States sind
daher **nicht** an die dortigen Texte knüpfbar. Das ist bewusst: für die Separierbarkeits-Frage
ist greedy besser, weil der Text zwischen den Armen nicht divergiert.
