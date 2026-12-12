#!/usr/bin/env bash
# ── Lokaler Space-Start mit allen Debugs + HTTPS ──
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ── HF-Cache auf ML2 (Platz-Entscheidung 2026-12-12) ───────────────
# /home/julian (sdd2) ist zu 100 % voll (1,7 GB frei); ML4 hat 5,7 GB.
# Der Hub-Cache (33 GB) liegt deshalb auf ML2 (226 GB frei).
# HF_HOME verschiebt hub/, xet/ und token/ gemeinsam — HF_HUB_CACHE
# allein würde nur den Hub umlenken und den Token-Cache verfehlen.
# Existiert der Pfad nicht (anderer Rechner), bleibt HF unverändert.
HF_CACHE_ROOT="/run/media/julian/ML2/hf_cache"
if [[ -d "$HF_CACHE_ROOT/hub" ]]; then
    export HF_HOME="$HF_CACHE_ROOT"
    # Legacy-Kompatibilität: ältere Bibliotheken lesen noch diese Variablen.
    export HUGGINGFACE_HUB_CACHE="$HF_CACHE_ROOT/hub"
    export TRANSFORMERS_CACHE="$HF_CACHE_ROOT/hub"
fi

# ── .env laden (Tab-Breaker 2026-10-08) ─────────────────────────
# Ohne HF_TOKEN scheitert der ModelManager-Download gated Repos
# (google/gemma-3-*) mit 401, sobald der lokale Hub-Cache-Miss
# vorliegt → jede Tab-Aktion, die das Default-Modell lädt, liefert
# 503. Konvention wie push_hf.sh: .env (gitignored) wird gesourced,
# Token-Werte NIE echoen.
if [[ -f "$SCRIPT_DIR/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.env"
    set +a
fi

export DEBUG_ROUTING=0
export DEBUG_PX=0
export SUBJECTIVE_TELEMETRY=0

# ── Decode-Speedups (env-Opt-in, RTPF 5f1064e9 + Modul-Alignment-Fix) ──
# PX_KV_STATIC=1    Static-Capacity-KV4 (index_copy_ statt cat, long-path Cache)
# PX_DECODE_GRAPH=1 CUDA-Graph Decode-Capture/Replay (transparenter Eager-Fallback)
# Beides lang-path only (T > 3000); Ausschalten: Zeile loeschen oder Wert 0.
# Evidenz 2026-10-06 @T=3892, gepaart (warm, gleicher Server, 96 Tok):
# Eager-static 219 ms/Tok (4,57 tok/s) → Graph-Replay 172 ms/Tok (5,80 tok/s)
# = +27 % Decode; Capture-Setup ca. +7 s je Anfrage (Break-even ~155 Tok).
# Paritaet: quantifiziertes Delta (fp32-Akkumulationsordnung im Full-Cap-
# Dequant, 1-4 bf16-ULP, Flip nur an Near-Ties; scratches/rtpf/L1_report.md).
export PX_KV_STATIC=1
export PX_DECODE_GRAPH=1
export PX_PORT=7860
export PX_HOST=0.0.0.0

# ── SSL-Zertifikate ──
SSL_DIR="${SCRIPT_DIR}/ssl"
export SSL_CERTFILE="${SSL_DIR}/cert.pem"
export SSL_KEYFILE="${SSL_DIR}/key.pem"

if [ ! -f "$SSL_CERTFILE" ] || [ ! -f "$SSL_KEYFILE" ]; then
    echo "[SSL] Generiere Selbstsigniertes Zertifikat..."
    mkdir -p "$SSL_DIR"
    openssl req -x509 -newkey rsa:2048 -nodes \
        -keyout "$SSL_KEYFILE" \
        -out "$SSL_CERTFILE" \
        -days 365 \
        -subj "/CN=localhost" \
        2>/dev/null
    echo "[SSL] Zertifikat erstellt: $SSL_CERTFILE"
fi

echo "=== PX-Subjective Local Debug Start (HTTPS) ==="
echo "HOST: $PX_HOST"
echo "PORT: $PX_PORT"
echo "DEBUG_ROUTING=$DEBUG_ROUTING"
echo "DEBUG_PX=$DEBUG_PX"
echo "PX_KV_STATIC=$PX_KV_STATIC"
echo "PX_DECODE_GRAPH=$PX_DECODE_GRAPH"
echo "SUBJECTIVE_TELEMETRY=$SUBJECTIVE_TELEMETRY"
echo "SSL_CERTFILE=$SSL_CERTFILE"
echo "========================================="

# Ggf. alten Prozess auf Port $PX_PORT killen
if lsof -ti:$PX_PORT >/dev/null 2>&1; then
    echo "[!] Port $PX_PORT belegt — kille alten Prozess..."
    kill $(lsof -ti:$PX_PORT) 2>/dev/null || true
    sleep 2
fi

PYTHON="/run/media/julian/ML4/open-mythos_p2/venv_openmythos/bin/python"
# PYTORCH_CUDA_ALLOC_CONF: expandable_segments:True reduziert Fragmentierung
# (PyTorch allokiert einen großen Block und expandiert ihn dynamisch statt
# vieler kleiner Splits). max_split_size_mb:256 verhindert überdimensionierte
# Splits, die nach free nicht zurückgegeben werden. Wichtig für 4b auf 12 GB:
# ohne diese Settings OOM beim MLP-Layer trotz 200+ MB freiem Speicher
# (siehe GQA-Smoke vom 23. Jun).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:256
PYTHONUNBUFFERED=1 $PYTHON app.py 2>&1 | tee -a "${SCRIPT_DIR}/local_debug.log"
