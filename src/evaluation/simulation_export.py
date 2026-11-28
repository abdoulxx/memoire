"""Export des traces de rejeu vers l'onglet Simulation de l'app mobile (lot A, A1).

Ne recalcule rien : cette commande relit ce qu'un rejeu a deja produit
(`results/runs/smd/<machine>/<scenario>/<strategie>/seed<graine>/`) et ecrit un
JSON par scenario dans `app_mobile/assets/simulation/`, pour que l'application
n'affiche jamais un chiffre qui ne vient pas du harnais (regle n6 du cahier des
charges mobile, `mobile/CLAUDE-code-app-mobile.md`).

Sous-echantillonnage non uniforme : une fenetre en alerte (`static` ou
`proposed`) ou un evenement de derive (confirmation, promotion) n'est jamais
retire ; le reste du flux est pris a un pas fixe. Le schema ajoute donc, par
rapport a l'exemple du cahier des charges, un tableau `indices` (D53) : sans
lui, une fenetre en alerte conservee hors du pas regulier ne pourrait pas etre
replacee sur l'axe des fenetres par l'application.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import PROJECT_ROOT

RUNS_DIR = PROJECT_ROOT / "results" / "runs" / "smd"
ASSETS_DIR = PROJECT_ROOT / "app_mobile" / "assets" / "simulation"

# Nom interne du scenario -> libelle affiche par l'app (meme ordre que le
# selecteur A2 : Soudaine, Incrementale, Graduelle, Recurrente).
SCENARIOS = {
    "s1_soudaine": "S1",
    "s2_incrementale": "S2",
    "s3_graduelle": "S3",
    "s4_recurrente": "S4",
}

# L'onglet Simulation (A2) n'affiche que B0 (static) et P (proposed).
STRATEGIES = ("static", "proposed")


def run_dir(machine: str, scenario: str, strategy: str, seed: int) -> Path:
    return RUNS_DIR / machine / scenario / strategy / f"seed{seed}"


def _load_traces(directory: Path) -> dict[str, np.ndarray]:
    path = directory / "traces.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} absent : rejouer d'abord (`mdrift campaign` ou `mdrift run`)."
        )
    with np.load(path) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _load_metrics(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "metrics.json").read_text(encoding="utf-8"))


def _load_events(directory: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with (directory / "events.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def _event_positions(events: list[dict[str, Any]], name: str) -> list[int]:
    return sorted(int(event["details"]["position"]) for event in events if event["event"] == name)


def _subsample_indices(n: int, step: int, keep: set[int]) -> list[int]:
    """Un index sur `step`, plus tout index de `keep` (alertes, evenements)."""
    indices = set(range(0, n, step))
    indices.update(i for i in keep if 0 <= i < n)
    indices.add(n - 1)
    return sorted(indices)


def build_scenario_export(machine: str, seed: int, scenario: str, step: int = 5) -> dict[str, Any]:
    """Construit l'export d'un scenario : traces de B0 et P, sous-echantillonnees."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Scenario inconnu pour l'app mobile : {scenario}")

    directories = {name: run_dir(machine, scenario, name, seed) for name in STRATEGIES}
    traces = {name: _load_traces(directories[name]) for name in STRATEGIES}
    events = _load_events(directories["proposed"])

    n = len(traces["proposed"]["scores"])
    for name in STRATEGIES:
        if len(traces[name]["scores"]) != n:
            raise ValueError(
                f"{machine}/{scenario} : longueurs differentes entre static et proposed, "
                "ce n'est pas le meme flux rejoue."
            )

    confirmations = _event_positions(events, "drift_confirmed")
    promotions = _event_positions(events, "promoted")

    alert_indices: set[int] = set()
    for name in STRATEGIES:
        alert_indices.update(int(i) for i in np.flatnonzero(traces[name]["alerts"]))

    keep = alert_indices | set(confirmations) | set(promotions)
    indices = _subsample_indices(n, step, keep)

    metrics = _load_metrics(directories["static"])
    debut_derive = metrics.get("drift_window")

    series: dict[str, Any] = {}
    for name in STRATEGIES:
        serie = {
            "score": [round(float(traces[name]["scores"][i]), 4) for i in indices],
            "seuil": [round(float(traces[name]["thresholds"][i]), 4) for i in indices],
            "alerte": [int(traces[name]["alerts"][i]) for i in indices],
        }
        if name == "proposed":
            serie["confirmations"] = confirmations
            serie["promotions"] = promotions
        series[name] = serie

    verite = [int(traces["proposed"]["y_true"][i]) for i in indices]

    return {
        "source": "SMD",
        "machine": machine,
        "graine": seed,
        "scenario": SCENARIOS[scenario],
        "debut_derive": None if debut_derive is None else int(debut_derive),
        "fenetres": n,
        "indices": indices,
        "series": series,
        "verite": verite,
    }


def export_all(
    machine: str,
    seed: int = 42,
    scenarios: tuple[str, ...] = tuple(SCENARIOS),
    step: int = 5,
    assets_dir: Path = ASSETS_DIR,
) -> dict[str, Path]:
    """Ecrit un JSON par scenario dans `assets_dir`. Retourne scenario -> chemin ecrit."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for scenario in scenarios:
        export = build_scenario_export(machine, seed, scenario, step)
        path = assets_dir / f"{scenario}.json"
        path.write_text(json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8")
        written[scenario] = path
    return written


def raw_alert_counts(machine: str, seed: int, scenario: str) -> dict[str, int]:
    """Nombre d'alertes dans `traces.npz`, avant tout sous-echantillonnage.

    Sert de reference au test de l'export (A1) : aucune fenetre en alerte
    n'etant jamais retiree par `_subsample_indices`, ce compte doit rester
    identique a `sum(serie["alerte"])` dans le JSON ecrit.
    """
    return {
        name: int(np.count_nonzero(_load_traces(run_dir(machine, scenario, name, seed))["alerts"]))
        for name in STRATEGIES
    }
