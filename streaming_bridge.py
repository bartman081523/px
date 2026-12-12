import httpx
import json
import os
import sys
import time
import base64
import argparse

# Configuration
# HTTPS via self-signed cert (see ssl/ dir). The all_space server (app.py)
# is started by run_local.sh from THIS checkout with SSL_CERTFILE / SSL_KEYFILE
# pointing to ssl/cert.pem and ssl/key.pem. verify=False is required because
# the cert is self-signed.
API_URL = "https://localhost:7860/v1/chat/completions"
# Sessions live next to this script (run_local.sh serves from the same dir),
# NOT in the sibling `all_space` checkout the old hardcoded path pointed at.
# Overridable via ALL_SPACE_SESSION_DIR for tests / alternate checkouts.
_HERE = os.path.dirname(os.path.abspath(__file__))
SESSION_DIR = os.environ.get("ALL_SPACE_SESSION_DIR", os.path.join(_HERE, "sessions"))
SSL_VERIFY = False  # set True to enforce real certs

# Map file extension → MIME for data: URLs (CLI --image)
_MIME_BY_EXT = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _basename_marker(path: str) -> str:
    """Best-effort basename from a path/URL, falls back to ``?`` if empty.

    Plan 2026-07-09: Streaming-Bridge zeigt beim History-Rebuild einen
    kurzen ``[image: cat.png]``-Marker statt den File-Block still zu
    droppen. So behält der User den Kontext, dass in der migrierten
    Message ein Bild war (Gradio-FileData ``{"type":"file","file":{...}}``).
    """
    if not path:
        return "?"
    # data:-URLs haben keinen Pfad — basename wirkt, gibt aber nur "image/png"
    # o.ä. Wir nehmen einfach den Teil nach dem letzten "/" — bei data:-URLs
    # ist das der Base64-Payload-Identifier, was OK ist als "irgendein Marker".
    return os.path.basename(path) or "?"


def _extract_text_from_content(content):
    """Flatten a multimodal message-content into a plain text string for
    the ``/v1/chat/completions`` API (which is text-only on the wire).

    Plan 2026-07-09: Vorher hat der History-Rebuild in ``main()`` nur
    ``type:text``-Blöcke extrahiert und alles andere still gedroppt.
    Nach Gradio-Migration (Plan 2026-07-09: pre-2026-07-09-Sessions mit
    ``type:image``, neuere Sessions mit ``type:file``+mime_type) wäre
    das ein **stiller Datenverlust**: der Bild-Kontext verschwindet,
    das Modell sieht nur noch Text.

    Dieser Helper konvertiert jeden Block-Typ in einen lesbaren Marker:

      - ``type:text`` → dessen Text
      - ``type:file`` mit mime_type image/* → ``[image: <basename>]``
      - ``type:file`` mit mime_type audio/* → ``[audio: <basename>]``
      - ``type:file`` mit mime_type text/* → ``[text-file: <basename>]``
      - ``type:file`` sonst → ``[file: <basename>]``
      - ``type:image`` (legacy pre-2026-07-09) → ``[image: <basename>]``
      - ``type:image_url`` (OpenAI) → ``[image: <basename>]``
      - ``type:input_audio`` (OpenAI) → ``[audio: <basename>]``
      - unbekannter Typ → wird gedroppt (kein Crash)
      - Plain-String → unverändert
      - None → ``""``

    Returns the concatenated string (text parts interleaved with markers
    in the original order). Roundtrip: ``_extract_text_from_content([...])``
    verliert zwar die Bild-Daten, aber NICHT den Kontext-Hinweis.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    parts = []
    for block in content:
        if not isinstance(block, dict):
            if isinstance(block, str):
                parts.append(block)
            continue
        btype = block.get("type")
        if btype == "text":
            parts.append(str(block.get("text", "") or ""))
        elif btype == "file":
            file_data = block.get("file") or {}
            path = file_data.get("path") or file_data.get("url") or ""
            mime = str(file_data.get("mime_type", "")).lower()
            base = _basename_marker(path)
            if mime.startswith("image/"):
                parts.append(f"[image: {base}]")
            elif mime.startswith("audio/"):
                parts.append(f"[audio: {base}]")
            elif mime.startswith("text/") or mime.startswith("application/"):
                parts.append(f"[text-file: {base}]")
            else:
                parts.append(f"[file: {base}]")
        elif btype == "image":
            # Legacy pre-2026-07-09: Gradio erzeugte {"type":"image","image":path}.
            # Wird in Gradio-Sessions nicht mehr produziert, kann aber in
            # von Hand exportierten JSONs noch vorkommen.
            path = block.get("image") or ""
            parts.append(f"[image: {_basename_marker(path)}]")
        elif btype == "image_url":
            url = (block.get("image_url") or {}).get("url") or ""
            parts.append(f"[image: {_basename_marker(url)}]")
        elif btype == "input_audio":
            audio = block.get("input_audio") or {}
            url = audio.get("url") or audio.get("data") or ""
            parts.append(f"[audio: {_basename_marker(url)}]")
        # else: unbekannter Typ → silently dropped
    return "".join(parts)


def _resolve_relay_layer(model_id, user_layer):
    """Resolve den effektiven relay_layer für die API.

    Plan 2026-07-09: per-Modell-Default statt globalem 21. Reihenfolge:
      1. user_layer (CLI-arg ``--relay-layer``) — höchste Priorität
      2. inject_layer aus d_width-Artefakt via get_inject_layer_for_hf_id
      3. finaler Fallback L21 (1b-default, häufigster Fall)
    Auch wenn 0 als user_layer übergeben wird, wird 0 akzeptiert
    (defensive — 0 wäre ein unsinniger Layer, aber Caller entscheidet).
    """
    if user_layer is not None:
        return user_layer
    hf_id = None
    try:
        from config import MODEL_REGISTRY
        if model_id in MODEL_REGISTRY:
            hf_id = MODEL_REGISTRY[model_id].get("hf_id")
    except ImportError:
        pass
    if hf_id:
        from px_patches.gemma3_270m_px_baseline.relay_inject import (
            get_inject_layer_for_hf_id,
        )
        layer = get_inject_layer_for_hf_id(hf_id)
        if layer is not None:
            return layer
    # Final fallback: 1b-default (häufigster Fall in der Praxis)
    return 21


def _build_image_data_url(image_path=None, image_base64=None):
    """Build an OpenAI-compatible data: URL for an image. Exactly one of
    (image_path, image_base64) must be provided.

    - image_path: read file, base64-encode, wrap with MIME by extension.
    - image_base64: if it already starts with 'data:' pass through; else
      wrap as data:image/jpeg;base64,<raw> (defaulting to jpeg)."""
    if image_path and image_base64:
        raise ValueError("Pass only one of --image / --image-base64.")
    if image_path:
        ext = os.path.splitext(image_path)[1].lower()
        mime = _MIME_BY_EXT.get(ext, "image/jpeg")
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    if image_base64:
        if image_base64.startswith("data:"):
            return image_base64
        return f"data:image/jpeg;base64,{image_base64}"
    return None

def load_local_session(session_id):
    path = os.path.join(SESSION_DIR, f"{session_id}.json")
    if not os.path.exists(path):
        return {"session_id": session_id, "history": []}
    with open(path, "r") as f:
        return json.load(f)

def save_local_session(session_id, history):
    path = os.path.join(SESSION_DIR, f"{session_id}.json")
    data = load_local_session(session_id)
    data["history"] = history
    data["updated_at"] = str(time.time())
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def _build_argparser():
    """Baut den streaming_bridge CLI-Argument-Parser. Pure-Funktion, damit
    Tests die Defaults + Choices pinnen können ohne main() zu triggern."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=str, default="aab82b16", help="Session ID to load or create")
    parser.add_argument("--message", type=str, help="The message to send (if omitted, will ask)")
    parser.add_argument("--preset", type=str, default="ACTIVE_MANIFOLD",
                        help="PX preset: BASELINE | ACTIVE_MANIFOLD | ACTIVE_MANIFOLD_LEAN | ACTIVE_MANIFOLD_RELAY "
                             "(RELAY = LEAN + verstärkbar Selbst-Injektions-Relay, psychomotrik seite15)")
    parser.add_argument("--model", type=str, default="gemma3-1b-it", help="Model ID")
    # verstärkbar Relay-Parameter (nur wirksam mit ACTIVE_MANIFOLD_RELAY oder relay_sign≠0;
    # gemma3-1b-it hat ein d_width-Artefakt, andere Modelle → relay no-op).
    parser.add_argument("--relay-sign", type=int, default=None, choices=[-1, 0, 1],
                        help="Relay-Richtung: +1 WIDE/expansiv/aktiv (default bei RELAY) | -1 NARROW/eng/still | 0 off")
    parser.add_argument("--relay-alpha", type=float, default=None,
                        help="Relay-Dosis als Bruchteil der L21-last-pos-Norm (kohärenter Chat ~0.30, seite15-stark=0.5)")
    parser.add_argument("--relay-layer", type=int, default=None,
                        help="Post-recur Injektions-Layer (default 21)")
    # Qwen3.5-Thinking-Schalter (ternary-bonsai ist ein Thinking-Modell):
    # on = Modell denkt im sichtbaren Vorlauf-Monolog (Template-Default,
    # effort xhigh); off = leeres geschlossenes Think-Präfix im Prompt,
    # das Modell antwortet direkt. Andere Modelle ignorieren es.
    parser.add_argument("--thinking", choices=["on", "off"], default="on",
                        help="Thinking an/aus (Qwen3.5-Templates; default on)")
    parser.add_argument("--thinking-effort", choices=["xhigh", "medium", "low"],
                        default=None,
                        help="Denk-Aufwand bei thinking=on (Template-Default xhigh)")
    parser.add_argument("--thinking-budget", type=int, default=None,
                        help="Gemma-4: max_thinking_tokens — Token-Budget im "
                             "thought-Kanal (App-Level LogitsProcessor); 0 = "
                             "unbegrenzt, None = kein Budget")
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="max_tokens für den Response (default 2048: Platz, "
                        "damit die Antwort eigenständig terminieren kann — "
                        "EOS/<end_of_turn> + rep-penalty 1.15 + ngram 3)")
    # Multimodal input: --image (local file path, preferred) or
    # --image-base64 (raw base64 or data: URL, fallback for pipelines).
    # When set, the user-turn becomes a content list [image, text].
    # Requires a multimodal model (e.g. gemma3-4b-it); text-only models
    # return HTTP 400.
    parser.add_argument("--image", type=str, default=None,
                        help="Path to a local image file (jpg/png/webp/gif). "
                             "Encoded to data: URL and sent as image_url content block.")
    parser.add_argument("--image-base64", type=str, default=None,
                        help="Raw base64 (or pre-built data: URL) for an image. "
                             "Fallback for pipeline use; --image is preferred.")
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed for reproducible generation (>0 for deterministic; 0 or None = unseeded/random)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature (default 0.7; 0.0 or 1e-10 for greedy)")
    # Systemprompt (2026-12-12): Die Bridge hatte bisher keine Möglichkeit,
    # eine system-Rolle zu setzen — der Verlauf begann immer beim ersten
    # user-Turn. app.py kann es (Chat-Tab), die OpenAI-API ohnehin. Für
    # Evaluationsläufe mit vorgegebenem Systemprompt ist das nötig.
    # Gemma-4-Template rendert `system` als eigenen <|turn>system-Block
    # (verifiziert), andere Templates ignorieren die Rolle ggf. still.
    parser.add_argument("--system", type=str, default=None,
                        help="Systemprompt als Text ODER Pfad zu einer Datei "
                             "(@datei.txt / existierender Pfad). Wird als "
                             "system-Rolle VOR der Historie eingefügt.")
    parser.add_argument("--system-file", type=str, default=None,
                        help="Systemprompt aus Datei lesen (explizit, UTF-8).")
    return parser


def main():
    args = _build_argparser().parse_args()

    session_id = args.session
    # Plan 2026-07-09: per-Modell-Default für relay_layer, statt globalem 21.
    # Reihenfolge: User (--relay-layer) > d_width-Artefakt > Fallback 21.
    # User sieht jetzt beim print UND der API-Call nutzt den richtigen Layer
    # automatisch — kein manuelles --relay-layer mehr nötig für 270m/4b/E2B.
    resolved_layer = _resolve_relay_layer(args.model, args.relay_layer)
    print("="*60)
    print(f" LIVE SPACE INTERFACE - SESSION: {session_id} ")
    print(f" MODE: {args.preset} | MODEL: {args.model} | TEMP: {args.temperature}"
          + (f" | SEED: {args.seed}" if (args.seed is not None and args.seed > 0) else " | SEED: None (0 = unseeded)")
          + f" | THINKING: {args.thinking}"
          + (f" (effort {args.thinking_effort})" if args.thinking == "on" and args.thinking_effort else "")
          + (f" (budget {args.thinking_budget})" if args.thinking == "on" and args.thinking_budget else ""))
    if args.relay_sign is not None or args.preset == "ACTIVE_MANIFOLD_RELAY":
        # source: USER wenn --relay-layer explizit, sonst "auto ({modell})"
        layer_src = "user" if args.relay_layer is not None else f"auto ({args.model})"
        print(f" RELAY: sign={args.relay_sign if args.relay_sign is not None else '+1 (preset-default)'} "
              f"alpha={args.relay_alpha if args.relay_alpha is not None else 0.30} "
              f"layer={resolved_layer} [{layer_src}]")
    print("="*60)
    
    session_data = load_local_session(session_id)
    history = session_data.get("history", [])
    
    # Show last context
    if history:
        last_msg = history[-1]
        print(f"\n[LETZTER KONTEXT - {last_msg['role'].upper()}]:")
        # Plan 2026-07-09: Robust gegen Multimodal-Listen (text+file/audio/
        # image) — vorher stille Drops bei type:file-Blöcken. Helper gibt
        # [image: <basename>]-Marker aus statt den Block zu verlieren.
        content = _extract_text_from_content(last_msg.get("content", ""))
        if content:
            print(content[:300] + "..." if len(content) > 300 else content)
    else:
        print("\n[NEUE SESSION GESTARTET]")

    new_user_msg = args.message
    if not new_user_msg:
        print("\n" + "-"*60)
        new_user_msg = input("Eingabe (oder leer lassen für Standard-Fortsetzung): ").strip()
        if not new_user_msg:
             new_user_msg = "Bitte setze deine Gedanken fort."

    print("\n" + "-"*20 + " MEIN INPUT (GEMINI CLI) " + "-"*20)
    print(new_user_msg)
    print("-" * 60)
    print("\n[WARTE AUF ANTWORT VON ALL_SPACE...]\n")

    # Build the new user-turn content. If --image/--image-base64 is set,
    # content becomes [{type:image_url, image_url:{url:data:...}}, {type:text, text:...}]
    # (image first, then text — Reihenfolge wie der Nutzer angefragt hat).
    # If --image is set without --message, a minimal default text is appended
    # so the chat template always has a text block.
    image_data_url = _build_image_data_url(args.image, args.image_base64)
    if image_data_url is not None:
        text_block_text = new_user_msg if new_user_msg else "Was ist auf dem Bild zu sehen?"
        new_user_content = [
            {"type": "image_url", "image_url": {"url": image_data_url}},
            {"type": "text", "text": text_block_text},
        ]
    else:
        new_user_content = new_user_msg

    # Prepare API payload
    api_messages = []

    # Systemprompt (2026-12-12) — Auflösung: --system-file > --system als Pfad
    # > --system als Literal. Bewusst VOR der Historie und NICHT in der
    # Session-JSON persistiert: der Systemprompt ist Teil des Versuchsaufbaus,
    # nicht des Gesprächsinhalts. So bleibt eine Session mit demselben
    # Verlauf unter verschiedenen Systemprompts reproduzierbar.
    _system_text = None
    if args.system_file:
        with open(args.system_file, "r", encoding="utf-8") as f:
            _system_text = f.read().strip()
        print(f"[system] aus Datei: {args.system_file} ({len(_system_text)} Zeichen)")
    elif args.system:
        _cand = args.system[1:] if args.system.startswith("@") else args.system
        if os.path.isfile(_cand):
            with open(_cand, "r", encoding="utf-8") as f:
                _system_text = f.read().strip()
            print(f"[system] aus Pfad: {_cand} ({len(_system_text)} Zeichen)")
        else:
            _system_text = args.system.strip()
            print(f"[system] Literal ({len(_system_text)} Zeichen)")
    if _system_text:
        api_messages.append({"role": "system", "content": _system_text})

    for msg in history:
        role = msg["role"]
        # Plan 2026-07-09: Robust gegen Multimodal-Listen (text+file/audio/
        # image) — vorher stille Drops bei type:file-Blöcken. Helper gibt
        # [image: <basename>]-Marker aus, damit der Bild-Kontext nicht
        # komplett verloren geht, wenn die History aus einer Gradio-Session
        # (Gradio file-Block) oder einer alten pre-2026-07-09-Session
        # (legacy type:image) geladen wird.
        content = _extract_text_from_content(msg.get("content", ""))
        api_messages.append({"role": role, "content": content})

    api_messages.append({"role": "user", "content": new_user_content})
    
    payload = {
        "model": args.model,
        "messages": api_messages,
        "px_subjective": True,
        "px_config_preset": args.preset,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens if args.max_tokens else 2048,
        "stream": True
    }
    if args.seed is not None and args.seed > 0:
        payload["seed"] = args.seed
    # Qwen3.5-Thinking-Schalter: off → leeres geschlossenes Think-Präfix im
    # Generation-Prompt. Nur senden, wenn abweichend vom Default (on).
    if args.thinking == "off":
        payload["px_thinking"] = False
    if args.thinking == "on" and args.thinking_effort:
        payload["px_thinking_effort"] = args.thinking_effort
    # Gemma-4-Denk-Budget (Plan 2026-10-05): nur senden, wenn gesetzt —
    # None = kein Budget am Modell (Server-Default), 0 = unbegrenzt.
    if args.thinking == "on" and args.thinking_budget is not None:
        payload["px_thinking_budget"] = args.thinking_budget
    # verstärkbar Relay-Parameter (nur gesetzt wenn CLI-arg angegeben —
    # AUSNAHME px_relay_layer: der wird per-Modell auto-resolved, sonst
    # kriegt z.B. 270m die 1b-Schicht 21 statt 14, und der Relay-Effekt
    # verpufft. Plan 2026-07-09.)
    if args.relay_sign is not None:
        payload["px_relay_sign"] = args.relay_sign
    if args.relay_alpha is not None:
        payload["px_relay_alpha"] = args.relay_alpha
    # relay_layer: User-Angabe > d_width-Artefakt > Fallback 21
    if args.relay_layer is not None or args.preset == "ACTIVE_MANIFOLD_RELAY":
        payload["px_relay_layer"] = resolved_layer

    full_response = ""
    print("[MODELL ANTWORT]:")
    try:
        with httpx.stream("POST", API_URL, json=payload, verify=SSL_VERIFY, timeout=None) as response:
            if response.status_code != 200:
                print(f"Error: {response.status_code}")
                try:
                    print(response.read().decode())
                except:
                    pass
                return

            for line in response.iter_lines():
                if not line:
                    continue
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        # Error frames (e.g. text-only model + image → 400-style
                        # SSE error from the multimodal generator) carry
                        # {"error": {"message": ..., "type": ...}}.
                        if "error" in data:
                            err = data["error"]
                            print(f"\n[SERVER-ERROR] {err.get('type','error')}: {err.get('message','(no message)')}")
                            full_response = ""  # don't save a misleading empty assistant turn
                            break
                        delta = data["choices"][0]["delta"]
                        if "content" in delta:
                            content = delta["content"]
                            full_response += content
                            sys.stdout.write(content)
                            sys.stdout.flush()
                    except:
                        pass
    except Exception as e:
        print(f"\n[FEHLER]: {e}")
        return

    print("\n\n" + "="*60)
    
    # Save session
    new_history = history + [
        {"role": "user", "content": new_user_content},
        {"role": "assistant", "content": full_response}
    ]
    save_local_session(session_id, new_history)
    print(f"Update: Session {session_id} gespeichert.")

if __name__ == "__main__":
    main()
