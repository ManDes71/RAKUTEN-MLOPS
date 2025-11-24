#!/usr/bin/env python3
"""
CLI helpers to manage simulated weekly datasets used for drift monitoring.

Usage examples:
  python scripts/manage_simulated_weeks.py generate
  python scripts/manage_simulated_weeks.py rotate --target-dir data/last-week
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from src.data.drift_simulator import DriftSimulator, list_generated_weeks


def cmd_generate(args: argparse.Namespace) -> None:
    simulator = DriftSimulator(
        baseline_dir=Path(args.baseline_dir),
        output_dir=Path(args.output_dir),
        sample_size=args.sample_size,
    )
    simulator.generate_all(overwrite=args.force)


def _load_state(state_file: Path) -> dict:
    if state_file.exists():
        return json.loads(state_file.read_text(encoding="utf-8"))
    return {"next_index": 0}


def _save_state(state_file: Path, data: dict) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


def cmd_rotate(args: argparse.Namespace) -> None:
    source_dir = Path(args.source_dir)
    target_dir = Path(args.target_dir)
    state_file = Path(args.state_file)

    weeks = list_generated_weeks(source_dir)
    if not weeks:
        raise SystemExit(f"Aucune semaine simulée trouvée dans {source_dir}. Lance 'generate' d'abord.")

    state = _load_state(state_file)
    next_idx = state.get("next_index", 0) % len(weeks)
    week_path = weeks[next_idx]

    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.copytree(week_path, target_dir)

    state["next_index"] = (next_idx + 1) % len(weeks)
    _save_state(state_file, state)

    print(f"📦  Copie de {week_path.name} → {target_dir}")
    print(f"➡️  Prochaine rotation: {weeks[state['next_index']].name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gestion des jeux de données hebdomadaires simulés.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser("generate", help="Générer les 3 semaines simulées (une seule fois).")
    gen.add_argument("--baseline-dir", default="data/raw", help="Dossier contenant X_train/Y_train originaux.")
    gen.add_argument("--output-dir", default="data/simulated_weeks", help="Dossier de sortie.")
    gen.add_argument("--sample-size", type=int, default=None, help="Nombre de lignes par semaine (défaut 2000).")
    gen.add_argument("--force", action="store_true", help="Écraser les semaines existantes.")
    gen.set_defaults(func=cmd_generate)

    rot = subparsers.add_parser("rotate", help="Copier la prochaine semaine vers un dossier cible (ex. last-week).")
    rot.add_argument("--source-dir", default="data/simulated_weeks", help="Dossier contenant les semaines générées.")
    rot.add_argument("--target-dir", default="data/last-week", help="Dossier destination local.")
    rot.add_argument(
        "--state-file",
        default="artifacts/simulated_weeks_state.json",
        help="Fichier JSON stockant le pointeur de rotation.",
    )
    rot.set_defaults(func=cmd_rotate)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

