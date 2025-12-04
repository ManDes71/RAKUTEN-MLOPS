#!/usr/bin/env python3
"""
CLI helpers to manage simulated weekly datasets used for drift monitoring.

Usage examples:
  python scripts/manage_simulated_weeks.py generate --upload-s3
  python scripts/manage_simulated_weeks.py rotate
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from src.data.drift_simulator import DriftSimulator, list_generated_weeks


def cmd_generate(args: argparse.Namespace) -> None:
    simulator = DriftSimulator(
        baseline_dir=Path(args.baseline_dir),
        output_dir=Path(args.output_dir)
    )
    simulator.generate_all(overwrite=args.force)
    
    if args.upload_s3:
        s3_path = "s3://mlops-dvc-s3store/simulated_weeks"
        print(f"☁️  Upload vers S3: {args.output_dir} -> {s3_path}")
        subprocess.run(
            ["aws", "s3", "sync", str(args.output_dir), s3_path, "--delete"],
            check=True
        )
        print("✅  Upload terminé.")


def _load_state(state_file: Path) -> dict:
    if state_file.exists():
        return json.loads(state_file.read_text(encoding="utf-8"))
    return {"next_index": 0}


def _save_state(state_file: Path, data: dict) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(data, indent=2), encoding="utf-8")


def cmd_rotate(args: argparse.Namespace) -> None:
    # Rotation is now S3 to S3
    s3_base = "s3://mlops-dvc-s3store"
    s3_simulated = f"{s3_base}/simulated_weeks"
    s3_target = f"{s3_base}/last-week"
    state_file = Path(args.state_file)

    # We still need to know how many weeks exist. 
    # We can either list S3 or rely on local generation if available.
    # For simplicity, we assume local generation is available or we check S3.
    # Here we list S3 to be robust if run from a clean worker.
    try:
        result = subprocess.run(
            ["aws", "s3", "ls", s3_simulated + "/"], 
            capture_output=True, text=True, check=True
        )
        # Parse output like "PRE week_00/"
        weeks = []
        for line in result.stdout.splitlines():
            parts = line.strip().split()
            if "PRE" in parts:
                # parts = ['PRE', 'week_00/']
                folder = parts[-1].rstrip("/")
                weeks.append(folder)
        weeks = sorted(weeks)
    except subprocess.CalledProcessError:
        print("⚠️  Impossible de lister le bucket S3. Utilisation du dossier local si présent.")
        weeks = [p.name for p in list_generated_weeks("data/simulated_weeks")]

    if not weeks:
        raise SystemExit("Aucune semaine trouvée (ni sur S3 ni en local).")

    state = _load_state(state_file)
    next_idx = state.get("next_index", 0) % len(weeks)
    week_name = weeks[next_idx]

    # S3 Copy: s3://.../simulated_weeks/week_XX/ -> s3://.../last-week/
    src_path = f"{s3_simulated}/{week_name}/"
    
    print(f"🔄  Rotation S3: {src_path} -> {s3_target}/")
    subprocess.run(
        ["aws", "s3", "sync", src_path, s3_target, "--delete"],
        check=True
    )
    # sync ne copie pas les fichiers avec même taille/date, ce qui est le cas pour notre metadata.json
    src_path = f"{s3_simulated}/{week_name}/metadata.json"
    subprocess.run(
        ["aws", "s3", "cp", src_path, s3_target],
        check=True
    )

    state["next_index"] = (next_idx + 1) % len(weeks)
    _save_state(state_file, state)

    print(f"✅  Semaine {week_name} copiée dans last-week.")
    print(f"➡️  Prochaine rotation: {weeks[state['next_index']]}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gestion des jeux de données hebdomadaires simulés.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen = subparsers.add_parser("generate", help="Générer les semaines simulées.")
    gen.add_argument("--baseline-dir", default="data/raw", help="Dossier contenant X_train/Y_train originaux.")
    gen.add_argument("--output-dir", default="data/simulated_weeks", help="Dossier de sortie.")
    gen.add_argument("--sample-size", type=int, default=None, help="Nombre de lignes par semaine (défaut 2000).")
    gen.add_argument("--force", action="store_true", help="Écraser les semaines existantes.")
    gen.add_argument("--upload-s3", action="store_true", help="Synchroniser le résultat vers S3.")
    gen.set_defaults(func=cmd_generate)

    rot = subparsers.add_parser("rotate", help="Copier la prochaine semaine S3 -> S3.")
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

