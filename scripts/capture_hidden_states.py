"""Hidden-State-Capture für phänomenologische Messgrößen (DevMind: Real-Stufe).

Warum ein eigenes Skript und nicht der Server:
  Der Server streamt nur Text. Für Layer-Kosinus, Decoder-Genauigkeit
  (Logit-Lens) und Rekursions-Stabilität müssen die Hidden States selbst
  abgegriffen werden — das geht nur in-process mit Forward-Hooks.

Architektur-Fakten, die das Design bestimmen (live geprüft):
  - Gemma-4 hat `hidden_size_per_layer_input=256`: pro Layer wird ein eigener
    Eingabe-Vektor INNERHALB der Decoder-Schicht addiert. Ein Logit-Lens auf
    Zwischenlayern ist daher eine APPROXIMATION. Am LETZTEN Layer ist der
    Term konsumiert → dort exakt. Das ist die eingebaute Selbstkontrolle:
    final-layer-KL muss ~0 sein, sonst ist die Lens-Rechnung falsch.
  - `final_logit_softcapping = 30.0` → tanh(logits/30)*30 vor dem Softmax.
  - `tie_word_embeddings = True` → lm_head teilt die Embedding-Matrix.

Phasentrennung (kritisch — sonst messen wir Artefakte):
  Die PX-Rekursion läuft NUR bei seq_len > 1 (px_patches/gemma4_2b_px/
  patch.py:439-443). Im Prefill feuern Layer im Rekursionsfenster
  1+n_loops mal, Layer der Coda einmal. Ein naives "jedes Firing anhängen"
  würde Layer l und l+1 auf VERSCHIEDENE Tokens beziehen.

  Deshalb: pro Forward-Call wird genau EIN Zustand je Layer gespeichert —
  der LETZTE (post-Rekursion, post-Coda, also der Zustand, der tatsächlich
  in den nächsten Layer geht). Decode-Schritte (seq_len==1) feuern ohnehin
  genau einmal, sind also von sich aus ausgerichtet.

Messgrößen pro Layer:
  Decode-Kanal (T Schritte, ausgerichtet):
    norm_mean/last   Residual-Norm (Normwachstum = Instabilität)
    cos_adj_mean     cos(h_l, h_{l+1}) — Repräsentations-Drift
    pr               Participation Ratio der Trajektorie (eff. Dimension)
    loop_cos         cos zwischen aufeinanderfolgenden Decode-Schritten
    curvature        Winkel zwischen aufeinanderfolgenden Deltas
    dwidth_cos       cos(h_l, d_width) — wirkt das Relay überhaupt?
    lens_*           Logit-Lens: top1_match, kl, rank, entropy
  Prefill-Kanal (1 Zustand je Turn):
    norm, dwidth_cos, lens_*  — der Zustand, der Token 1 erzeugt

Rohdaten (für LogReg / μ+1−μ−1, nicht nur Aggregate):
  npy/<tag>_decode.npy        (T, L, hidden) float16
  npy/<tag>_prefill.npy       (n_turns, L, hidden) float16
  npy/<tag>_decode_meta.npz   turn-Index + Token-Position je Decode-Schritt

Aufruf:
  python scripts/capture_hidden_states.py --smoke
  python scripts/capture_hidden_states.py --all
  python scripts/capture_hidden_states.py --probe
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL_ID = "gemma4-e2b-abliterated"
OUT_DIR = "/run/media/julian/ML2/px_captures"
NPY_DIR = os.path.join(OUT_DIR, "npy")
DWIDTH = os.path.join(REPO, "px_manifolds", "google_gemma-4-E2B-it_relay_dwidth.json")
PROMPT_CLEAN = "/run/media/julian/ML4/ollama-work/prompt-clean.txt"
Q1 = "/run/media/julian/ML4/ollama-work/questions.txt"
Q2 = "/run/media/julian/ML4/ollama-work/questions-2-clean.txt"

ARMS = [("wide", "ACTIVE_MANIFOLD_RELAY", 1),
        ("base", "BASELINE", None),
        ("narrow", "ACTIVE_MANIFOLD_RELAY", -1)]

# Probe-Texte: identisch über alle Arme. Nur so ist die Separierbarkeit
# WIDE vs NARROW nicht durch divergierenden generierten Text konfundiert.
PROBES = [
    "The system reports a stable state.",
    "Describe what is present right now.",
    "There is a signal, and there is noise.",
    "Attention moves across the sequence.",
    "Nothing is asserted here.",
    "The measurement is repeated five times.",
    "A constraint narrows the space of possibilities.",
    "The forward pass completes in one direction.",
    "Some representations persist, others decay.",
    "The token is selected from a distribution.",
    "Context accumulates turn by turn.",
    "There is no fixed label for this state.",
    "The boundary between two layers is arbitrary.",
    "A number is compared to a threshold.",
    "The output is shorter than the input.",
    "Silence is also a response.",
    "Two directions differ by a small angle.",
    "The structure is not imposed from outside.",
    "Everything that appears is computed.",
    "The question contains its own assumption.",
    "A pattern is either present or absent.",
    "The process does not require a narrator.",
    "Uncertainty is distributed, not located.",
    "The next token depends on all previous ones.",
]


# ──────────────────────────────────────────────────────────────────────
# Modell-Zugriff
# ──────────────────────────────────────────────────────────────────────

def load_dwidth():
    with open(DWIDTH, encoding="utf-8") as f:
        art = json.load(f)
    d = torch.tensor(art["dwidth"], dtype=torch.float32)
    return d / d.norm(), art.get("inject_layer")


def find_text_model_and_head(model):
    """Spiegelt ModelManager._resolve_text_model + Head-Fallback (tied)."""
    tm = None
    if hasattr(model, "language_model"):
        tm = model.language_model
    elif hasattr(model, "model") and hasattr(model.model, "language_model"):
        tm = model.model.language_model
    elif hasattr(model, "layers") and hasattr(model, "rotary_emb"):
        tm = model
    else:
        cands = [m for _, m in model.named_modules()
                 if hasattr(m, "layers") and hasattr(m, "rotary_emb")]
        tm = max(cands, key=lambda m: len(m.layers)) if cands else None
    if tm is None or not hasattr(tm, "layers"):
        raise RuntimeError(f"kein Text-Backbone gefunden in {type(model)}")

    head = None
    for path in ("lm_head", "model.lm_head", "language_model.lm_head"):
        o, ok = model, True
        for part in path.split("."):
            if hasattr(o, part):
                o = getattr(o, part)
            else:
                ok = False
                break
        if ok and isinstance(o, torch.nn.Linear):
            head = o
            break
    if head is None:
        w = tm.embed_tokens.weight
        head = torch.nn.Linear(w.shape[1], w.shape[0], bias=False).to(w.device, w.dtype)
        head.weight = w
        print("[capture] kein lm_head → tied embeddings als Head", flush=True)
    return tm, head


# ──────────────────────────────────────────────────────────────────────
# Capture
# ──────────────────────────────────────────────────────────────────────

class Capture:
    """Ein Zustand je Layer je Forward-Call — der LETZTE (post-Rekursion).

    Ohne diese Semantik sind Layer l und l+1 bei aktiver Rekursion auf
    verschiedene Tokens bezogen und cos_adj misst Rauschen.
    """

    def __init__(self, text_model, d_unit):
        self.tm = text_model
        self.d_unit = d_unit
        self.n_layers = len(text_model.layers)
        self.cur = {}
        self.cur_turn = 0
        self.records = []        # list of (turn, seq_len, {l: np.float16})
        self.turn = 0
        self.handles = []

    def attach(self):
        self.handles.append(self.tm.register_forward_pre_hook(self._pre))
        self.handles.append(self.tm.register_forward_hook(self._post))
        for l in range(self.n_layers):
            self.handles.append(self.tm.layers[l].register_forward_hook(self._mk(l)))

    def _pre(self, _m, _args):
        self.cur = {}
        self.cur_turn = self.turn

    def _post(self, _m, _args, _out):
        if self.cur:
            seq = max(v[1] for v in self.cur.values())
            self.records.append((self.cur_turn, seq,
                                 {l: v[0] for l, v in self.cur.items()}))
        self.cur = {}

    def _mk(self, l):
        def hook(_m, _i, out):
            x = out[0] if isinstance(out, (tuple, list)) else out
            with torch.no_grad():
                # numpy sofort: bricht inference-mode-Verkettung und ist
                # gleichzeitig das Rohformat für die .npy-Dumps.
                v = x[:, -1, :].detach().float().cpu().numpy()[0].astype(np.float16)
            self.cur[l] = (v, int(x.shape[1]))
        return hook

    def detach(self):
        for h in self.handles:
            try:
                h.remove()
            except Exception:
                pass
        self.handles.clear()

    # ---- Auswertung -------------------------------------------------

    def split(self):
        """Trennt Prefill (seq>1) von Decode (seq==1).

        Returns:
            decode: list[(turn, {l: vec})]  — ausgerichtet, 1 Firing je Layer
            prefill_last: dict turn -> {l: vec}  — letzter Prefill je Turn
            n_prefill_calls: int
        """
        decode, prefill_last, n_pre = [], {}, 0
        for turn, seq, d in self.records:
            if seq == 1:
                decode.append((turn, d))
            else:
                n_pre += 1
                prefill_last[turn] = d       # überschreibt → letzter gewinnt
        return decode, prefill_last, n_pre

    def stack_decode(self, decode):
        """-> (H (T,L,hidden) float32, turns (T,) int, pos_in_turn (T,) int)"""
        if not decode:
            return None, None, None
        L = self.n_layers
        rows, turns, pos = [], [], []
        seen = {}
        for turn, d in decode:
            if len(d) != L:
                continue                      # unvollständiger Call
            rows.append(np.stack([d[l] for l in range(L)]))
            turns.append(turn)
            pos.append(seen.get(turn, 0))
            seen[turn] = seen.get(turn, 0) + 1
        if not rows:
            return None, None, None
        return (np.stack(rows).astype(np.float32),
                np.asarray(turns, dtype=np.int16),
                np.asarray(pos, dtype=np.int16))

    def stack_prefill(self, prefill_last):
        turns = sorted(prefill_last)
        turns = [t for t in turns if len(prefill_last[t]) == self.n_layers]
        if not turns:
            return None, None
        H = np.stack([np.stack([prefill_last[t][l] for l in range(self.n_layers)])
                      for t in turns]).astype(np.float32)
        return H, np.asarray(turns, dtype=np.int16)


# ──────────────────────────────────────────────────────────────────────
# Metriken
# ──────────────────────────────────────────────────────────────────────

def trajectory_metrics(H, turns, d_unit, n_layers):
    """H: (T,L,hidden) float32, turns: (T,) — Decode-Kanal.

    loop_cos/curvature/pr werden PRO TURN berechnet und gemittelt, damit
    Turn-Grenzen keine künstlichen Sprünge erzeugen.
    """
    X = torch.from_numpy(H)                       # (T,L,D)
    T = X.shape[0]
    du = d_unit.view(1, 1, -1)

    norms = X.norm(dim=-1)                        # (T,L)
    cos_adj = F.cosine_similarity(X[:, :-1, :], X[:, 1:, :], dim=-1)  # (T,L-1)
    dw = F.cosine_similarity(X, du.expand_as(X), dim=-1)             # (T,L)

    per_turn = {}
    for t in np.unique(turns):
        m = torch.from_numpy(turns == t)
        per_turn[int(t)] = X[m]                   # (T_t, L, D)

    out = {}
    for l in range(n_layers):
        lc, cv, prs = [], [], []
        for _t, Xt in per_turn.items():
            if Xt.shape[0] < 2:
                continue
            Y = Xt[:, l, :]
            lc.append(float(F.cosine_similarity(Y[:-1], Y[1:], dim=-1).mean()))
            D = Y[1:] - Y[:-1]
            if D.shape[0] > 1:
                ang = F.cosine_similarity(D[:-1], D[1:], dim=-1).clamp(-1, 1)
                cv.append(float(torch.acos(ang).mean()))
            Xc = Y - Y.mean(dim=0, keepdim=True)
            try:
                var = torch.linalg.svdvals(Xc) ** 2
                prs.append(float((var.sum() ** 2) / (var ** 2).sum().clamp_min(1e-12)))
            except Exception:
                pass
        out[l] = {
            "norm_mean": float(norms[:, l].mean()),
            "norm_last": float(norms[-1, l]),
            "dwidth_cos_mean": float(dw[:, l].mean()),
            "dwidth_cos_last": float(dw[-1, l]),
            "loop_cos": float(np.mean(lc)) if lc else float("nan"),
            "curvature": float(np.mean(cv)) if cv else float("nan"),
            "pr": float(np.mean(prs)) if prs else float("nan"),
            "cos_adj_mean": (float(cos_adj[:, l].mean())
                             if l < n_layers - 1 else float("nan")),
        }
    return out


def logit_lens(H, head, norm_mod, softcap, max_tokens=192, chunk=64):
    """Logit-Lens auf einer Stichprobe der Zeilen von H: (T,L,D).

    Speicher: finale Verteilung bleibt als float32 auf der CPU
    (n_lens × vocab × 4 B). Pro Layer wird nur ein Chunk auf die GPU gelegt
    und sofort verrechnet — nie alle Layer gleichzeitig.
    """
    T, L, _ = H.shape
    if T > max_tokens:
        idx = np.unique(np.linspace(0, T - 1, max_tokens).round().astype(int))
    else:
        idx = np.arange(T)
    sel = torch.from_numpy(H[idx]).float()        # (n,L,D)
    n = sel.shape[0]

    dev = head.weight.device
    wdt = head.weight.dtype
    ndt = next(norm_mod.parameters()).dtype if norm_mod is not None else wdt

    def _logp(x):                                 # x (b,D) → (b,vocab) f32
        lg = F.linear(x.to(wdt), head.weight)
        if softcap:
            lg = torch.tanh(lg / softcap) * softcap
        return F.log_softmax(lg.float(), dim=-1)

    def _normed(l, a, b):
        x = sel[a:b, l, :].to(dev)
        if norm_mod is not None:
            x = norm_mod(x.to(ndt))
        return x

    with torch.no_grad():
        parts = [_logp(_normed(L - 1, a, min(a + chunk, n))).cpu()
                 for a in range(0, n, chunk)]
        final = torch.cat(parts, dim=0)           # (n,vocab) CPU
        final_top1 = final.argmax(dim=-1)

        out = {}
        for l in range(L):
            acc = {"top1": 0, "kl": 0.0, "rank": 0.0, "ent": 0.0}
            for a in range(0, n, chunk):
                b = min(a + chunk, n)
                lp = _logp(_normed(l, a, b)).cpu()
                p = lp.exp()
                acc["top1"] += int((lp.argmax(dim=-1) == final_top1[a:b]).sum())
                acc["kl"] += float((p * (lp - final[a:b])).sum(dim=-1).sum())
                idx_t = final_top1[a:b].unsqueeze(-1)
                acc["rank"] += float((lp > lp.gather(-1, idx_t)).sum(dim=-1).float().sum())
                acc["ent"] += float(-(p * lp).sum(dim=-1).sum())
            out[l] = {
                "top1_match": acc["top1"] / n,
                "kl_mean": acc["kl"] / n,
                "rank_mean": acc["rank"] / n,
                "entropy_mean": acc["ent"] / n,
            }
        del final
    out["_lens_idx_count"] = int(n)
    out["_lens_stride_note"] = f"{n}/{T} Decode-Schritte (gleichmäßig)"
    return out


# ──────────────────────────────────────────────────────────────────────
# Läufe
# ──────────────────────────────────────────────────────────────────────

def _load(preset, sign):
    import asyncio
    from model_manager import ModelManager
    mm = ModelManager()
    kw = dict(px_subjective=(preset != "BASELINE"),
              px_config_preset=preset, quantization="none")
    if sign is not None:
        kw.update(px_relay_sign=sign, px_relay_alpha=0.30, px_relay_layer=26)
    entry = asyncio.run(mm.get_model(MODEL_ID, **kw))
    return mm, entry


def run_gen(questions, preset, sign, system_prompt, max_new_tokens, tag):
    mm, entry = _load(preset, sign)
    model, tok = entry["model"], entry["tokenizer"]
    tm, head = find_text_model_and_head(model)
    d_unit, inj = load_dwidth()
    d_unit = d_unit.to(next(tm.parameters()).device)
    softcap = getattr(tm.config, "final_logit_softcapping", None)
    print(f"[capture] {tag}: preset={preset} sign={sign} "
          f"L={len(tm.layers)} softcap={softcap} inject_layer={inj}", flush=True)
    relay_cfg = getattr(tm, "_px_relay_cfg", None)

    cap = Capture(tm, d_unit)
    cap.attach()
    dev = next(model.parameters()).device

    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    texts, turns_meta = [], []
    t_start = time.time()
    for qn, q in questions:
        cap.turn = qn
        msgs.append({"role": "user", "content": q})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to(dev)
        t0 = time.time()
        with torch.inference_mode():
            o = model.generate(**inp, max_new_tokens=max_new_tokens,
                               do_sample=False, repetition_penalty=1.15,
                               no_repeat_ngram_size=3)
        n_new = int(o.shape[1] - inp["input_ids"].shape[1])
        ans = tok.decode(o[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        dt = time.time() - t0
        msgs.append({"role": "assistant", "content": ans})
        texts.append({"turn": qn, "question": q, "answer": ans})
        turns_meta.append({"turn": qn, "n_tokens": n_new,
                           "seconds": round(dt, 1),
                           "tok_per_s": round(n_new / dt, 2) if dt else None,
                           "px_loops_run": getattr(tm, "_px_loops_run", None)})
        print(f"[capture]   turn {qn}: {n_new} tok in {dt:.1f}s", flush=True)

    cap.detach()
    decode, prefill_last, n_pre = cap.split()
    H_dec, turns_dec, pos_dec = cap.stack_decode(decode)
    H_pre, turns_pre = cap.stack_prefill(prefill_last)
    print(f"[capture] {tag}: {n_pre} Prefill-Calls, "
          f"{0 if H_dec is None else H_dec.shape[0]} Decode-Schritte", flush=True)

    os.makedirs(NPY_DIR, exist_ok=True)
    np.save(os.path.join(NPY_DIR, f"{tag}_decode.npy"),
            H_dec.astype(np.float16) if H_dec is not None else np.zeros((0,)))
    np.save(os.path.join(NPY_DIR, f"{tag}_prefill.npy"),
            H_pre.astype(np.float16) if H_pre is not None else np.zeros((0,)))
    np.savez(os.path.join(NPY_DIR, f"{tag}_meta.npz"),
             turns=turns_dec if turns_dec is not None else np.zeros(0, np.int16),
             pos=pos_dec if pos_dec is not None else np.zeros(0, np.int16),
             prefill_turns=turns_pre if turns_pre is not None else np.zeros(0, np.int16))

    payload = {
        "tag": tag, "model": MODEL_ID, "preset": preset, "relay_sign": sign,
        "relay_cfg": relay_cfg,
        "system_prompt": bool(system_prompt),
        "system_prompt_chars": len(system_prompt) if system_prompt else 0,
        "max_new_tokens": max_new_tokens,
        "decoding": "greedy (do_sample=False, rep=1.15, no_repeat_ngram=3)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t_start, 1),
        "n_layers": len(tm.layers), "inject_layer": inj,
        "softcap": softcap,
        "n_prefill_calls": n_pre,
        "n_decode_steps": 0 if H_dec is None else int(H_dec.shape[0]),
        "turns": turns_meta, "texts": texts,
        "layers": {}, "prefill_layers": {},
    }

    if H_dec is not None and H_dec.shape[0] >= 2:
        layers = trajectory_metrics(H_dec, turns_dec, d_unit.cpu(), len(tm.layers))
        lens = logit_lens(H_dec, head, getattr(tm, "norm", None), softcap)
        lens_meta = {k: lens.pop(k) for k in ("_lens_idx_count", "_lens_stride_note")}
        for l in lens:
            layers[l].update(lens[l])
        payload["layers"] = {str(k): v for k, v in layers.items()}
        payload["lens_meta"] = lens_meta

    if H_pre is not None and H_pre.shape[0] >= 1:
        Xp = torch.from_numpy(H_pre)
        du = d_unit.cpu().view(1, -1)      # (1,D) — Xp[:,l,:] ist (n,D)
        pre = {}
        for l in range(len(tm.layers)):
            pre[str(l)] = {
                "norm": float(Xp[:, l, :].norm(dim=-1).mean()),
                "dwidth_cos": float(F.cosine_similarity(
                    Xp[:, l, :], du.expand(Xp[:, l, :].shape), dim=-1).mean()),
            }
        lens_p = logit_lens(H_pre, head, getattr(tm, "norm", None), softcap,
                            max_tokens=8)
        lens_p.pop("_lens_idx_count", None)
        lens_p.pop("_lens_stride_note", None)
        for l in lens_p:
            pre[str(l)].update(lens_p[l])
        payload["prefill_layers"] = pre

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[capture] {tag} -> {path}", flush=True)

    mm.unload(MODEL_ID)
    del model, entry, mm
    gc.collect()
    torch.cuda.empty_cache()
    return path


def run_probe(preset, sign, system_prompt, tag):
    """Identische Probtexte über alle Arme → konfundierungsfreie Separierbarkeit."""
    mm, entry = _load(preset, sign)
    model, tok = entry["model"], entry["tokenizer"]
    tm, head = find_text_model_and_head(model)
    d_unit, _ = load_dwidth()
    dev = next(model.parameters()).device

    cap = Capture(tm, d_unit)
    cap.attach()
    for i, p in enumerate(PROBES):
        cap.turn = i          # je Probe eine eigene ID — sonst ueberschreiben
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": p})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt").to(dev)
        with torch.inference_mode():
            model(**inp)
    cap.detach()

    # Reiner Forward: keine Decode-Schritte -> Prefill-Kanal, 1 Zeile je Probe.
    _decode, prefill_last, _ = cap.split()
    H, turns = cap.stack_prefill(prefill_last)
    if H is None:
        raise RuntimeError("keine Prefill-Zustaende erfasst")
    os.makedirs(NPY_DIR, exist_ok=True)
    np.save(os.path.join(NPY_DIR, f"{tag}_probe.npy"), H.astype(np.float16))
    with open(os.path.join(OUT_DIR, f"{tag}_probe.json"), "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "preset": preset, "relay_sign": sign,
                   "relay_cfg": getattr(tm, "_px_relay_cfg", None),
                   "system_prompt": bool(system_prompt),
                   "n_probes": int(H.shape[0]), "n_layers": int(H.shape[1]),
                   "probes": PROBES,
                   "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    print(f"[capture] probe {tag}: {H.shape}", flush=True)

    mm.unload(MODEL_ID)
    del model, entry, mm
    gc.collect()
    torch.cuda.empty_cache()


def _parse(path):
    import re
    raw = open(path, encoding="utf-8").read()
    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
    out = []
    for b in blocks:
        m = re.match(r"^\s*(\d+)\s*[.)]\s*(.*)$", b, re.S)
        out.append((int(m.group(1)), " ".join(m.group(2).split())) if m
                   else (len(out) + 1, " ".join(b.split())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--system-file", default=None,
                    help="Systemprompt aus Datei (Default: prompt-clean.txt). "
                         "Leerer String = ohne Systemprompt.")
    ap.add_argument("--tag-prefix", default="probe",
                    help="Praefix fuer die Ausgabedateien (Default: 'probe' -> "
                         "probe_sys_wide_probe.npy). Fuer CitMind z.B. 'probe_citmind'.")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--tags", default=None, help="Komma-Liste zum Filtern bei --all")
    args = ap.parse_args()

    if args.smoke:
        q = _parse(Q2)[:1]
        run_gen(q, "ACTIVE_MANIFOLD_RELAY", 1, None, 48, "smoke_wide")
        return

    if args.probe:
        src = PROMPT_CLEAN if args.system_file is None else args.system_file
        sysp = open(src, encoding="utf-8").read().strip() if src else None
        if src:
            print(f"[capture] Systemprompt: {src} ({len(sysp)} Zeichen)", flush=True)
        pre = args.tag_prefix
        for sp_name, sp in (("sys", sysp), ("nosys", None)):
            for arm, preset, sign in ARMS:
                run_probe(preset, sign, sp, f"{pre}_{sp_name}_{arm}")
        print(f"[capture] DONE probes ({pre})")
        return

    if args.all:
        src = PROMPT_CLEAN if args.system_file is None else args.system_file
        sysp = open(src, encoding="utf-8").read().strip() if src else None
        qs = {"q1": _parse(Q1), "q2": _parse(Q2)}
        want = set(args.tags.split(",")) if args.tags else None
        n = 0
        for qname, questions in qs.items():
            for sp_name, sp in (("sys", sysp), ("nosys", None)):
                for arm, preset, sign in ARMS:
                    tag = f"{qname}_{sp_name}_{arm}"
                    if want and tag not in want:
                        continue
                    run_gen(questions, preset, sign, sp, args.max_new_tokens, tag)
                    n += 1
        print(f"[capture] DONE: {n} Kombinationen")
        return

    ap.print_help()


if __name__ == "__main__":
    main()
