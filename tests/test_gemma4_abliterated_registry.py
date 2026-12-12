"""Registry-/Artefakt-Konsistenz für gemma4-e2b-abliterated (kein GPU).

Hintergrund (2026-12-12): `huihui-ai/Huihui-gemma-4-E2B-it-abliterated` ist ein
weight-only Abliteration-Re-Upload von `google/gemma-4-E2B-it`. Die config.json
ist in allen 122 flatten Keys identisch (model_type=gemma4, hidden_size=1536,
num_hidden_layers=35), nur die Gewichte differieren. Das Modell kann deshalb den
Patch-Ordner `gemma4_2b_px` mitbenutzen.

Der kritische Punkt ist NICHT die Architektur, sondern das d_width-Artefakt:
`relay_inject.load_dwidth()` schlägt `px_manifolds/<hf_id>_relay_dwidth.json`
nach. Für den huihui-Repo-Namen existiert kein Artefakt → der Resolver liefert
None → `install_relay()` steigt still aus (Relay inaktiv, LEAN-Engine läuft).
Deshalb setzt die Registry `patch_kwargs["px_hf_id"]` explizit auf das
Basismodell. Diese Tests verankern genau diese Kette.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEW_KEY = "gemma4-e2b-abliterated"
BASE_KEY = "gemma4-e2b-it"
BASE_HF_ID = "google/gemma-4-E2B-it"
NEW_HF_ID = "huihui-ai/Huihui-gemma-4-E2B-it-abliterated"


def _registry():
    import config
    return config.MODEL_REGISTRY


def test_registry_entry_exists():
    """Der Key ist vorhanden und zeigt auf das huihui-Repo."""
    reg = _registry()
    assert NEW_KEY in reg, f"{NEW_KEY} fehlt in MODEL_REGISTRY"
    entry = reg[NEW_KEY]
    assert entry["hf_id"] == NEW_HF_ID
    assert entry["tokenizer_id"] == NEW_HF_ID


def test_architecture_flags_match_base_model():
    """Gleiche Architektur wie das Google-Original → gleicher Patch-Ordner.

    Wäre model_type oder patch_dir unterschiedlich, würde der Loader einen
    anderen Pfad nehmen und die 122 identischen Config-Keys wären irrelevant.
    """
    reg = _registry()
    new, base = reg[NEW_KEY], reg[BASE_KEY]
    assert new["model_type"] == base["model_type"] == "gemma4_conditional"
    assert new["patch_dir"] == base["patch_dir"] == "gemma4_2b_px"
    assert new["dtype"] == base["dtype"] == "bfloat16"
    assert new["max_length"] == base["max_length"] == 131072


def test_px_hf_id_override_points_at_base_artefact():
    """patch_kwargs.px_hf_id muss auf das Basismodell zeigen (Artefakt-Träger)."""
    entry = _registry()[NEW_KEY]
    assert entry["patch_kwargs"].get("px_hf_id") == BASE_HF_ID


def test_base_dwidth_artefact_exists_and_matches_hidden_size():
    """Das geteilte Artefakt existiert und passt zur Architektur (1536)."""
    path = os.path.join(
        REPO_ROOT, "px_manifolds", "google_gemma-4-E2B-it_relay_dwidth.json"
    )
    assert os.path.exists(path), f"d_width-Artefakt fehlt: {path}"
    art = json.load(open(path, encoding="utf-8"))
    assert art["inject_layer"] == 26
    assert art["hidden_size"] == 1536
    assert len(art["dwidth"]) == 1536


def test_own_repo_name_has_no_artefact():
    """Negativkontrolle: der huihui-Name hat KEIN Artefakt.

    Das ist die Begründung für den Override — ohne ihn wäre das Relay still
    inaktiv, und zwar ohne Fehlermeldung (install_relay loggt nur).
    """
    safe = NEW_HF_ID.replace("/", "_")
    path = os.path.join(REPO_ROOT, "px_manifolds", f"{safe}_relay_dwidth.json")
    assert not os.path.exists(path)


def test_resolver_distinguishes_both_ids():
    """Der Resolver liefert 26 für das Basismodell und None für den Repo-Namen."""
    from px_patches.gemma4_2b_px.relay_inject import get_inject_layer_for_hf_id
    assert get_inject_layer_for_hf_id(BASE_HF_ID) == 26
    assert get_inject_layer_for_hf_id(NEW_HF_ID) is None


def test_relay_module_routes_to_gemma4_patch():
    """ManifoldRelayHook._relay_module muss für den neuen Key gemma4_2b_px wählen.

    Die Dispatch-Logik ist substring-basiert und ordnungsabhängig; ein Key mit
    "1b" oder "27b" im Namen könnte falsch abbiegen. Der Key enthält "e2b" und
    "gemma4" → erster Treffer ist korrekt, aber das soll festgenagelt sein.
    """
    from px_patches.manifold_relay_hook import ManifoldRelayHook
    install_relay, remove_relay = ManifoldRelayHook._relay_module(NEW_KEY)
    assert install_relay.__module__ == "px_patches.gemma4_2b_px.relay_inject"
    assert remove_relay.__module__ == "px_patches.gemma4_2b_px.relay_inject"


def test_px_defaults_entry_matches_base_model():
    """PX-UI-Defaults müssen dem Basismodell entsprechen (35 Layer, L26)."""
    from gradio_tabs.px_defaults import get_px_defaults
    d = get_px_defaults(NEW_KEY)
    assert d is not None, f"px_defaults fehlt für {NEW_KEY}"
    assert d["n_layers"] == 35
    assert d["hidden_size"] == 1536
    assert d["inject_layer"] == 26
    assert d["relay_available"] is True


@pytest.mark.parametrize("key", [NEW_KEY])
def test_no_quantization_override(key):
    """Kein int8-Override: das Basismodell läuft mit bf16 auf derselben Karte.

    Ein Quantisierungs-Override würde Rauschen einführen und jeden Vergleich
    mit `gemma4-e2b-it` verfälschen. Die Gewichtsgröße ist identisch
    (10,28 GB bf16), also ist bf16 der erwartbare, messbare Pfad.
    """
    entry = _registry()[key]
    assert "quantization" not in entry
