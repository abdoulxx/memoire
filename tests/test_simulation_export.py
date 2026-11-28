"""Tests de l'export vers l'onglet Simulation de l'app mobile (lot A, A1).

Les fixtures ecrivent directement `traces.npz` / `metrics.json` / `events.jsonl`,
au format que `src.evaluation.replay.save_run` produit, sans passer par un
rejeu reel (meme raisonnement qu'en D48 : la seule chose que ce module lit est
deja ecrite sur disque, aucun modele n'est entraine ici).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation import simulation_export as export_module
from src.evaluation.simulation_export import SCENARIOS, build_scenario_export, export_all


def _ecrire_run(
    directory: Path,
    scores: list[float],
    thresholds: list[float],
    alerts: list[int],
    y_true: list[int],
    drift_window: int,
    events: list[dict],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        directory / "traces.npz",
        scores=np.asarray(scores, dtype=np.float64),
        thresholds=np.asarray(thresholds, dtype=np.float64),
        alerts=np.asarray(alerts, dtype=np.int64),
        y_true=np.asarray(y_true, dtype=np.int64),
    )
    (directory / "metrics.json").write_text(json.dumps({"drift_window": drift_window}))
    with (directory / "events.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


@pytest.fixture
def perimetre(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Une machine, un scenario, static + proposed, 23 fenetres, pas de 5."""
    monkeypatch.setattr(export_module, "RUNS_DIR", tmp_path)
    machine, seed, scenario = "machine-test", 7, "s1_soudaine"

    n = 23
    static_alerts = [0] * n
    static_alerts[9] = 1  # hors du pas (0,5,10,...) : doit survivre au sous-echantillonnage
    _ecrire_run(
        export_module.run_dir(machine, scenario, "static", seed),
        scores=[0.1 * i for i in range(n)],
        thresholds=[0.5] * n,
        alerts=static_alerts,
        y_true=[0] * n,
        drift_window=12,
        events=[],
    )

    proposed_alerts = [0] * n
    proposed_alerts[9] = 1
    events = [
        {"event": "drift_confirmed", "details": {"position": 14}},
        {"event": "promoted", "details": {"position": 17}},
        {"event": "alert", "details": {"position": 9}},  # bruit : ne doit pas etre confondu
    ]
    _ecrire_run(
        export_module.run_dir(machine, scenario, "proposed", seed),
        scores=[0.1 * i for i in range(n)],
        thresholds=[0.5] * n,
        alerts=proposed_alerts,
        y_true=[0] * n,
        drift_window=12,
        events=events,
    )
    return {"machine": machine, "seed": seed, "scenario": scenario, "n": n}


def test_aucune_fenetre_en_alerte_n_est_perdue_au_sous_echantillonnage(perimetre: dict) -> None:
    export = build_scenario_export(
        perimetre["machine"], perimetre["seed"], perimetre["scenario"], step=5
    )
    for name in ("static", "proposed"):
        assert sum(export["series"][name]["alerte"]) == 1
    assert 9 in export["indices"]


def test_confirmations_et_promotions_sont_dans_les_indices_retenus(perimetre: dict) -> None:
    export = build_scenario_export(
        perimetre["machine"], perimetre["seed"], perimetre["scenario"], step=5
    )
    assert export["series"]["proposed"]["confirmations"] == [14]
    assert export["series"]["proposed"]["promotions"] == [17]
    assert {14, 17}.issubset(set(export["indices"]))
    assert "confirmations" not in export["series"]["static"]


def test_debut_derive_et_fenetres_lus_depuis_le_rejeu(perimetre: dict) -> None:
    export = build_scenario_export(
        perimetre["machine"], perimetre["seed"], perimetre["scenario"], step=5
    )
    assert export["debut_derive"] == 12
    assert export["fenetres"] == perimetre["n"]
    assert export["scenario"] == SCENARIOS[perimetre["scenario"]]


def test_longueurs_differentes_entre_strategies_leve_une_erreur(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(export_module, "RUNS_DIR", tmp_path)
    machine, seed, scenario = "machine-test", 1, "s1_soudaine"
    _ecrire_run(
        export_module.run_dir(machine, scenario, "static", seed),
        scores=[0.0] * 10,
        thresholds=[0.5] * 10,
        alerts=[0] * 10,
        y_true=[0] * 10,
        drift_window=5,
        events=[],
    )
    _ecrire_run(
        export_module.run_dir(machine, scenario, "proposed", seed),
        scores=[0.0] * 11,
        thresholds=[0.5] * 11,
        alerts=[0] * 11,
        y_true=[0] * 11,
        drift_window=5,
        events=[],
    )
    with pytest.raises(ValueError, match="meme flux"):
        build_scenario_export(machine, seed, scenario, step=5)


def test_trace_absente_leve_filenotfounderror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(export_module, "RUNS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        build_scenario_export("machine-absente", 42, "s1_soudaine", step=5)


def test_export_all_ecrit_un_fichier_json_par_scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, perimetre: dict
) -> None:
    sortie = tmp_path / "sortie_app"
    ecrits = export_all(
        perimetre["machine"],
        seed=perimetre["seed"],
        scenarios=(perimetre["scenario"],),
        step=5,
        assets_dir=sortie,
    )
    assert set(ecrits) == {perimetre["scenario"]}
    chemin = ecrits[perimetre["scenario"]]
    assert chemin == sortie / f"{perimetre['scenario']}.json"
    donnees = json.loads(chemin.read_text(encoding="utf-8"))
    assert donnees["machine"] == perimetre["machine"]
    assert donnees["graine"] == perimetre["seed"]
