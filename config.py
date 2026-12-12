"""
config.py — Model Registry and Server Configuration
=====================================================
Defines available models, their HuggingFace IDs, and default patch info.
Redundant patched variants removed; PX mode is now a dynamic parameter.
"""

import os

# ═══════════════════════════════════════════════════════════════════════════════
# Model Registry
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_REGISTRY = {
    # ── Gemma3 270M ──
    # NOTE: As of 2026-06-09 isolation, gemma3 models route to the
    # BYTE-IDENTICAL pre-gemma4 baseline patch directory. Do NOT point
    # these to gemma3_270m_px or gemma4_2b_px — that would re-introduce
    # the cross-contamination this isolation was meant to fix.
    "gemma3-270m": {
        "hf_id": "google/gemma-3-270m",
        "tokenizer_id": "google/gemma-3-270m-it",
        "patch_dir": "gemma3_270m_px_baseline",
        "patch_kwargs": {"recur_start": 5, "recur_end": 12, "routing_mode": "adaptive", "gamma": 0.08},
        "chat_template_manual": "{% for message in messages %}{% if message['role'] == 'user' %}{{ 'User: ' + message['content'] + '\\n' }}{% else %}{{ 'Assistant: ' + message['content'] + '\\n' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'Assistant: ' }}{% endif %}",
        "model_type": "gemma3",
        "dtype": "bfloat16",
        "max_length": 2048,
    },
    "gemma3-270m-it": {
        "hf_id": "google/gemma-3-270m-it",
        "tokenizer_id": "google/gemma-3-270m-it",
        "patch_dir": "gemma3_270m_px_baseline",
        "patch_kwargs": {"recur_start": 5, "recur_end": 12, "routing_mode": "adaptive", "gamma": 0.08},
        "model_type": "gemma3",
        "dtype": "bfloat16",
        "max_length": 2048,
    },

    # ── Gemma3 1B ──
    "gemma3-1b": {
        "hf_id": "google/gemma-3-1b-pt",
        "tokenizer_id": "google/gemma-3-1b-it",
        "patch_dir": "gemma3_270m_px_baseline",
        "patch_kwargs": {"recur_start": 10, "recur_end": 20, "routing_mode": "adaptive", "gamma": 0.12},
        "model_type": "gemma3",
        "dtype": "bfloat16",
        "max_length": 4096,
    },
    "gemma3-1b-it": {
        "hf_id": "google/gemma-3-1b-it",
        "tokenizer_id": "google/gemma-3-1b-it",
        "patch_dir": "gemma3_270m_px_baseline",
        "patch_kwargs": {"recur_start": 10, "recur_end": 20, "routing_mode": "adaptive", "gamma": 0.12},
        "model_type": "gemma3",
        "dtype": "bfloat16",
        "max_length": 4096,
    },

    # ── Gemma3 4B ──
    "gemma3-4b": {
        "hf_id": "google/gemma-3-4b-pt",
        "tokenizer_id": "google/gemma-3-4b-it",
        "patch_dir": "gemma3_270m_px_baseline",
        "patch_kwargs": {"recur_start": 8, "recur_end": 22, "routing_mode": "adaptive", "gamma": 0.05},
        "model_type": "gemma3_conditional",
        "dtype": "bfloat16",
        "max_length": 4096,
    },
    "gemma3-4b-it": {
        "hf_id": "google/gemma-3-4b-it",
        "tokenizer_id": "google/gemma-3-4b-it",
        "patch_dir": "gemma3_270m_px_baseline",
        "patch_kwargs": {"recur_start": 8, "recur_end": 22, "routing_mode": "adaptive", "gamma": 0.05},
        "model_type": "gemma3_conditional",
        "dtype": "bfloat16",
        "max_length": 4096,
        # Plan 1 Phase D: int8 by default to fit 4b on 12 GB GPUs for long
        # prefills. bf16 path OOM'd at the MLP layer (T=4800 needed >200 MB
        # headroom that bf16 weight memory didn't leave). int8 monkey-patches
        # every nn.Linear with QuantizedLinear (~50% weight-VRAM reduction).
        # Override per-request with `quantization="none"` if you need bf16.
        "quantization": "int8",
    },

    # ── Gemma4 E2B ──
    # Own isolated patch directory (gemma4_2b_px) with model_type-specific
    # behavior. Does NOT share patch code with gemma3 — the previous setup
    # had gemma4 reusing gemma3_270m_px with model_type conditionals, but
    # several of the token-loop mitigations and SCALE_DEFAULTS[1536] entries
    # leaked into gemma3 behavior. Isolating here keeps gemma3 bit-identical
    # to the pre-gemma4 baseline (5e46ed2).
    "gemma4-e2b-it": {
        "hf_id": "google/gemma-4-E2B-it",
        "tokenizer_id": "google/gemma-4-E2B-it",
        "patch_dir": "gemma4_2b_px",
        "patch_kwargs": {"routing_mode": "adaptive"},
        "model_type": "gemma4_conditional",
        "dtype": "bfloat16",
        # HF-Config deklariert max_position_embeddings = 131072 (Sliding-Window
        # 512 auf 28/35 Layern, Full-Attention alle 5.). Die Registry stand auf
        # 4096 — das war ein Serving-Deckel, keine Modellgrenze. Praktisch
        # limitiert jetzt der Speicher: ohne flash-attn fällt SDPA auf den
        # Math-Backend zurück (O(T^2)); ~8k ist mit bf16 auf 12 GB die Grenze.
        "max_length": 131072,
    },

    # ── Gemma4 E2B, abliterated (huihui-ai Re-Upload) ──
    # Architektur ist bit-identisch zum Google-Original: config.json stimmt in
    # allen 122 flatten Keys überein (model_type=gemma4, hidden_size=1536,
    # num_hidden_layers=35, dtype=bfloat16); nur die Gewichte sind abliteriert.
    # Deshalb teilt sich das Modell den Patch-Ordner gemma4_2b_px und die
    # SCALE_DEFAULTS[1536]-Erkennung (hidden_size==1536 and num_layers==35).
    #
    # px_hf_id: Das eigene Repo hat kein d_width-Artefakt. Wir zeigen bewusst
    # auf das Basis-Artefakt (px_manifolds/google_gemma-4-E2B-it_relay_dwidth.json,
    # inject_layer=26), weil d_width die Zustands-Richtung des Basismodells
    # kodiert und die Architektur identisch ist. Ohne diesen Override würde
    # relay_inject über _name_or_path auf den huihui-Repo-Namen zeigen und
    # keinen Treffer landen (→ Relay still inaktiv).
    "gemma4-e2b-abliterated": {
        "hf_id": "huihui-ai/Huihui-gemma-4-E2B-it-abliterated",
        "tokenizer_id": "huihui-ai/Huihui-gemma-4-E2B-it-abliterated",
        "patch_dir": "gemma4_2b_px",
        "patch_kwargs": {
            "routing_mode": "adaptive",
            "px_hf_id": "google/gemma-4-E2B-it",
        },
        "model_type": "gemma4_conditional",
        "dtype": "bfloat16",
        # Bewusst KEIN "quantization"-Override: das Basismodell gemma4-e2b-it
        # läuft mit bf16 auf derselben 12-GB-Karte (9,6 GiB = 10,3 GB, gemessen
        # in den K2/M-Eval-Läufen), und die Gewichtsgröße ist identisch. int8
        # würde Quantisierungsrauschen einführen und damit jeden Vergleich mit
        # dem Basismodell verfälschen. Falls der Load OOM't, ist int8 der
        # dokumentierte Ausweg (siehe gemma3-4b-it).
        "max_length": 131072,
    },

    # ── Gemma4 E2B, GF(5)-Embedding-Variante (langer Kontext) ──
    # Nur die Per-Layer-Lookup-Tabelle (4,7 GB) ist GF(5)-gepackt (3 Stufen,
    # rel-L2 0,045); alle Matrizen bleiben bitgenau. Modell 10,25 -> 5,5 GB
    # VRAM. Zusammen mit fp16 + Chunked-Prefill trägt das 128k auf 12 GB
    # (gemessen: 134 625 Tokens, Needle-Recall korrekt, 6,9 GB Peak).
    "gemma4-e2b-gf5": {
        "hf_id": "/home/julian/.cache/huggingface/gf5-emb3",
        "tokenizer_id": "/home/julian/.cache/huggingface/gf5-emb3",
        "patch_dir": None,
        "patch_kwargs": {},
        "model_type": "gf5_gemma4",
        "dtype": "float16",
        "max_length": 131072,
    },

    # ── MiniCPM5 1B ──
    "minicpm5-1b": {
        "hf_id": "openbmb/MiniCPM5-1B",
        "tokenizer_id": "openbmb/MiniCPM5-1B",
        "patch_dir": "minicpm5_1b_px",
        "patch_kwargs": {"routing_mode": "adaptive"},
        "model_type": "llama",
        "dtype": "bfloat16",
        "max_length": 4096,
    },

    # ── Ternary-Bonsai-2-27B (PTQ1_0 ternary, GGUF→HF, qwen3.5 hybrid) ──
    # Stufe-3-Fusion (2026-10-04): GF(3)-Kernel-Runtime als
    # Default-Gewichtsformat (weight_format="gf3", lossless gegen PTQ1_0,
    # max|Δ| = 0 — Stufe-2-Bench + Repack-Verify). Der Long-Context-Pfad
    # (KV-4bit-Cache + Chunked-Prefill, long_context.generate_long) ist
    # nur im GF3-Lauf freigeschaltet (_px_long_ctx) und trägt Kontexte
    # bis max_length: kv4 = 1,11 GiB @131k (bf16 wäre 8,0 GiB).
    # Env-Override zum alten PTQ10-Lauf: PX_WEIGHT_FORMAT=ptq10.
    # Portable-Quelle (Plan hf-space-v4-publish): PX_BONSAI_HF_ID kann eine
    # Hub-Repo-Id sein (HF Space lädt via snapshot_download); lokale Pfade
    # bleiben der Default (model_manager: qwen35_ptq-Zweig).
    # Priorität (2026-10-08): env > lokaler Cache (bestehende lokale Server,
    # snapshot_download würde sonst unnötig 6 GB spiegeln) > Hub-Repo-Id
    # (Space/fremde Hosts — ein lokaler Pfad wäre dort invalid repo_id).
    "ternary-bonsai-27b": {
        "hf_id": (
            os.environ.get("PX_BONSAI_HF_ID")
            or ("/home/julian/.cache/huggingface/ternary-bonsai-2-27b-hf"
                if os.path.exists("/home/julian/.cache/huggingface/ternary-bonsai-2-27b-hf")
                else "neuralworm/ternary-bonsai-2-27b-hf")),
        "tokenizer_id": (
            os.environ.get("PX_BONSAI_TOKENIZER_ID")
            or (os.environ.get("PX_BONSAI_HF_ID"))
            or ("/home/julian/.cache/huggingface/ternary-bonsai-2-27b-hf"
                if os.path.exists("/home/julian/.cache/huggingface/ternary-bonsai-2-27b-hf")
                else "neuralworm/ternary-bonsai-2-27b-hf")),
        "patch_dir": "ternary_bonsai_27b_px",
        "patch_kwargs": {"routing_mode": "adaptive"},
        "model_type": "qwen35_ptq",
        "weight_format": "gf3",
        "dtype": "bfloat16",
        "max_length": 131072,
    },

    # ── Inkling-2-Mini (Thinking Machines, looped MoE) ──
    # 24 physical decoder layers, loop zone L6-L17 run 3x → logical depth 48,
    # 128 routed experts (8/token), hidden 2304, context 1M.
    # PX patch: px_patches/inkling2_mini_px (loop-depth allostasis + relay).
    # HARDWARE: the published checkpoint is modelopt/NVFP4 at ≈19.5 GB — it does
    # NOT fit a 12 GB card. Requires the upstream `inkling2_loop` architecture
    # (absent from transformers 5.13.0 and from PyPI 5.20.2); see
    # px_patches/inkling2_mini_px/README.md for the two supported routes.
    "inkling2-mini": {
        "hf_id": os.environ.get("PX_INKLING2_HF_ID", "thinkingmachines/Inkling-2-Mini"),
        "tokenizer_id": os.environ.get("PX_INKLING2_TOKENIZER_ID", "thinkingmachines/Inkling-2-Mini"),
        "patch_dir": "inkling2_mini_px",
        # loop_span=1 → each |alpha| step adds/removes one loop pass around the
        # checkpoint's own depth (3), clamped to [min_passes, max_passes].
        "patch_kwargs": {
            "loop_alpha": 0.0,
            "loop_span": 1,
            "min_passes": 1,
            "max_passes": 4,
        },
        "model_type": "inkling2_conditional",
        "dtype": "bfloat16",
        "max_length": 1048576,
        # ≈19.5 GB weights (NVFP4) — advisory, used by the loader guard/message.
        "min_vram_gb": 24,
    },
}
# ═══════════════════════════════════════════════════════════════════════════════

# `import os` steht jetzt am Modulkopf (Registry nutzt os.environ für
# PX_BONSAI_HF_ID); der frühere Mid-File-Import hier ist entfallen.

SERVER_CONFIG = {
    "host": os.environ.get("PX_HOST", "0.0.0.0"),
    "port": int(os.environ.get("PX_PORT", 7860)),
    "default_model": "gemma3-270m-it",
    "default_max_tokens": 512,
    "default_temperature": 0.7,
    "default_top_p": 0.9,
    "ssl_cert": os.environ.get("SSL_CERTFILE"),
    "ssl_key": os.environ.get("SSL_KEYFILE"),
}
