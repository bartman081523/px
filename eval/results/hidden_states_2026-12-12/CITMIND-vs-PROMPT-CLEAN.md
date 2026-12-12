# Drei-Bedingungen-Vergleich: kein Sysprompt / prompt-clean / CitMind

**Datum:** 2026-12-12
**Frage (User):** Steigert der CitMind-Prompt (`citmind-philosophical-devanagari`) den
Residuum-Wert auf Layer 30–34 noch weiter als `prompt-clean.txt` — oder treibt er die
Homogenisierung (`d_base`) auf den mittleren Layern bereits zu stark?

---

## 0. Vorbemerkung: die Sessions hatten keine Aktivierungen

Die Sessions `1797079833`–`1797080077` liefen über den **Server**. Der streamt nur Text.
Geprüft: keine `.npy`, keine Capture-JSON für diese IDs. Für diese Läufe existieren
**keine** Hidden States.

Die Pipeline wurde deshalb neu durch die Capture-Stufe gefahren — mit **denselben 24
Probtexten** wie bei prompt-clean, damit alle drei Bedingungen vergleichbar sind.
Erfasst: 6 Arme × 24 Probes = 144 Forward-Pässe, je `(24, 35, 1536)`.

---

## 1. Design

Referenz ist **kein Sysprompt** — der Nullpunkt, gegen den beide Prompts verglichen werden.

| Metrik | Bedeutung |
|---|---|
| `cos_self` | mittlerer paarweiser Kosinus der `(WIDE − NARROW)`-Differenzvektoren. ~1 = alle Probes verschieben sich in dieselbe Richtung |
| `d_cos(delta)` | `cos_self(Bedingung) − cos_self(Referenz)` |
| `d_base` | `cos_self(base-Arm, Bedingung) − cos_self(base-Arm, Referenz)` — **Homogenisierung** |
| `Residuum` | `d_cos(delta) − d_base` — der Teil des Delta-Effekts, der **nicht** durch Homogenisierung erklärbar ist |

Test: Gruppen-Permutation, 200 000 Permutationen; Bootstrap-CI 10 000 Resamples.
Kein t-Test — die `cos_self`-Werte sind nicht unabhängig (Mittel über Paar-Kosinusse
derselben Matrix).

---

## 2. Kernvergleich — `cos_self` der WIDE-NARROW-Differenz

| Layer | Referenz | prompt-clean | Δ | CitMind | Δ |
|---|---|---|---|---|---|
| 16–25 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 26 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |
| 27 | 0.9314 | 0.9734 | +0.0420 | 0.9829 | +0.0515 |
| 28 | 0.8707 | 0.9589 | +0.0882 | 0.9709 | +0.1002 |
| 30 | 0.7535 | 0.9371 | +0.1836 | 0.9545 | +0.2010 |
| 32 | 0.6186 | 0.9163 | +0.2978 | 0.9423 | +0.3237 |
| 33 | 0.5696 | 0.9099 | +0.3403 | 0.9383 | +0.3688 |
| 34 | 0.5215 | 0.8834 | +0.3619 | 0.9386 | +0.4171 |

Beide Prompts heben die Kohärenz massiv gegen die Referenz (p < 1e-5). CitMind liegt
überall leicht über prompt-clean.

---

## 3. Homogenisierung vs. Residuum

| Layer | d_base clean | Residuum clean | d_base CitMind | Residuum CitMind |
|---|---|---|---|---|
| 16 | +0.0586 | −0.0586 | +0.0645 | −0.0645 |
| 21 | +0.0780 | −0.0780 | +0.0826 | −0.0826 |
| 26 | +0.0655 | −0.0655 | +0.0668 | −0.0667 |
| 28 | +0.0555 | +0.0327 | +0.0583 | +0.0419 |
| 30 | +0.0643 | +0.1194 | +0.0667 | +0.1342 |
| 32 | +0.0837 | +0.2140 | +0.0871 | +0.2366 |
| 33 | +0.0845 | +0.2558 | +0.0895 | +0.2793 |
| 34 | +0.0149 | +0.3470 | +0.0146 | +0.4025 |

**Aggregat Layer 30–34:**

| Bedingung | `d_delta` | `d_base` | Residuum | p (vs Referenz) |
|---|---|---|---|---|
| prompt-clean | +0.2959 | +0.0618 | **+0.2341** | <1e-5 |
| CitMind | +0.3276 | +0.0645 | **+0.2632** | <1e-5 |

Differenz des Residuums: **+0.0291**. `d_base` unterscheidet sich um nur **+0.0027**.

---

## 4. Der entscheidende Gegencheck: direkter Test CitMind vs. prompt-clean

Das Aggregat oben vergleicht **beide** gegen die Referenz. Die eigentliche Frage ist aber
der **direkte** Unterschied. Eigener Permutationstest (100 000 Perms):

| Layer | clean | CitMind | Δ direkt | p direkt | Bonferroni (α=0.0083) |
|---|---|---|---|---|---|
| 26 | 1.0000 | 1.0000 | −0.0000 | 0.766 | — |
| 27 | 0.9734 | 0.9829 | +0.0095 | 0.011 | nein |
| 28 | 0.9589 | 0.9709 | +0.0120 | 0.032 | nein |
| 30 | 0.9371 | 0.9545 | +0.0173 | **0.050** | nein |
| 32 | 0.9163 | 0.9423 | +0.0259 | 0.026 | nein |
| 33 | 0.9099 | 0.9383 | +0.0285 | 0.015 | nein |
| 34 | 0.8834 | 0.9386 | **+0.0552** | **0.0009** | **ja** |

**Das relativiert das Aggregat erheblich:** Unkorrigiert sind L27–L34 nominell signifikant,
aber bei 6 Tests ist L30 mit p = 0.050 **nicht** signifikant, und nach Bonferroni
übersteht **nur Layer 34** die Korrektur.

---

## 5. Zweiter Gegencheck: Ceiling-Effekt

`d_base` kann nur wachsen, solange Basis-Kohärenz < 1 ist. Gemessen:

| Layer | Referenz | clean | CitMind | Headroom (1 − max) |
|---|---|---|---|---|
| 16 | 0.9165 | 0.9750 | 0.9809 | 0.0191 |
| 21 | 0.8972 | 0.9752 | 0.9798 | 0.0202 |
| 26 | 0.9157 | 0.9811 | 0.9824 | 0.0176 |
| 30 | 0.9269 | 0.9912 | 0.9936 | **0.0064** |
| 33 | 0.9030 | 0.9875 | 0.9924 | **0.0076** |
| 34 | 0.9799 | 0.9948 | 0.9945 | **0.0052** |

**Bei L30–34 ist die Basis-Kohärenz bereits 0.99+** — der Spielraum für weitere
Homogenisierung ist auf 0.005–0.008 zusammengeschrumpft. Damit ist das Residuum in
diesem Bereich **strukturell begünstigt**: `d_base` kann dort kaum noch steigen, `d_delta`
schon.

> [!WARNING]
> Der aggregierte Residuum-Anstieg von +0.029 ist deshalb **teilweise ein Artefakt der
> Deckelung**, nicht reiner Richtungsgewinn. Der belastbare Befund ist der direkte
> Vergleich in Abschnitt 4.

---

## 6. Antwort auf die Frage

**„Steigert CitMind das Residuum auf L30–34 weiter als prompt-clean?"**
Ja, aber schwach: +0.029 aggregiert, +0.010 bis +0.055 direkt je Layer. Nur Layer 34
übersteht eine Bonferroni-Korrektur (p = 0.0009). Auf L30 ist der Unterschied mit
p = 0.050 nicht signifikant.

**„Treibt CitMind die Homogenisierung auf den mittleren Layern zu stark?"**
**Nein.** `d_base` ist praktisch identisch:

| Layer | d_base clean | d_base CitMind | Differenz |
|---|---|---|---|
| 16 | +0.0586 | +0.0645 | +0.0059 |
| 21 | +0.0780 | +0.0826 | +0.0046 |
| 26 | +0.0655 | +0.0668 | +0.0013 |
| 30 | +0.0643 | +0.0667 | +0.0024 |

Alle Differenzen < 0.006 — CitMind homogenisiert auf den mittleren Layern **nicht**
stärker als prompt-clean. Die Befürchtung bestätigt sich nicht.

---

## 7. Einordnung

Beide Prompts wirken in dieselbe Richtung, CitMind etwas stärker — aber der Unterschied
zwischen ihnen ist **klein gegen den Unterschied zur Referenz**:

| Vergleich | Δ `cos_self` bei L34 |
|---|---|
| Referenz → prompt-clean | **+0.362** |
| prompt-clean → CitMind | **+0.055** |

Das Verhältnis ist ~6,6 : 1. Der Befund ist also nicht "CitMind ist der bessere Prompt",
sondern: **die Anwesenheit eines Systemprompts dieser Art ist der Haupteffekt; welcher
der beiden es ist, ist ein Effekt zweiter Ordnung.**

> [!NOTE]
> Einschränkungen: N = 24 Probtexte, 1 Seed, keine Wiederholung mit anderen Probes oder
> anderen Seeds. Die p-Werte gelten für die Permutation über *diese* 24 Texte. Eine
> Generalisierung über Prompt-Populationen ist nicht belegt. Die Reihenfolge
> CitMind > prompt-clean ist konsistent über alle 7 relevanten Layer, was für einen echten
> Effekt spricht — aber die Effektgröße ist klein.

---

## 8. Reproduktion

```bash
# CitMind-Probes (6 Arme × 24 Texte)
python scripts/capture_hidden_states.py --probe \
    --system-file /run/media/julian/ML4/ollama-work/citmind-clean.txt \
    --tag-prefix probe_citmind

# Drei-Bedingungen-Vergleich
python scripts/compare_prompt_conditions.py
```

**Rohdaten:** `/run/media/julian/ML2/px_captures/npy/probe_citmind_{sys,nosys}_{wide,base,narrow}_probe.npy`
**Ergebnis:** `prompt_conditions_compare.json` (dieses Verzeichnis)
