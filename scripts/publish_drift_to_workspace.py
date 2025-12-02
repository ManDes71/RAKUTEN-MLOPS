#!/usr/bin/env python3
"""
Generate a drift report with Evidently and publish it to a local Evidently UI
workspace for visualization.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from evidently.report import Report
from evidently.ui.workspace import Workspace

from src.monitoring.evidently_runner import DriftReportConfig, EvidentlyDriftRunner

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish drift report to Evidently workspace.")
    parser.add_argument("--baseline-dir", default="artifacts", help="Directory containing X_train.pkl / y_train.pkl.")
    parser.add_argument("--current-dir", default="data/last-week", help="Directory with X_current.csv / Y_current.csv.")
    parser.add_argument("--workspace", default="artifacts/evidently_workspace", help="Workspace storage directory.")
    parser.add_argument("--project-name", default="rakuten-drift-monitoring", help="Evidently project name.")
    parser.add_argument("--run-description", default=None, help="Optional description added to the workspace run.")
    parser.add_argument("--baseline-x", default="X_train.pkl")
    parser.add_argument("--baseline-y", default="y_train.pkl")
    parser.add_argument("--current-x", default="X_week.csv")
    parser.add_argument("--current-y", default="Y_week.csv")
    parser.add_argument("--metadata-file", default="metadata.json", help="Metadata file in current dir.")
    parser.add_argument("--target-column", default="prdtypecode")
    parser.add_argument("--no-text-preprocess", action="store_true", help="Disable TextPreprocessor on current data.")
    parser.add_argument("--timestamp", default=None, help="Override timestamp for artifacts output.")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def ensure_workspace(workspace_path: Path) -> Workspace:
    workspace_path.mkdir(parents=True, exist_ok=True)
    return Workspace.create(str(workspace_path))


def ensure_project(workspace: Workspace, project_name: str):
    for project in workspace.list_projects():
        if project.name == project_name:
            return project
    LOGGER.info("Création du projet Evidently '%s'", project_name)
    workspace.create_project(project_name, description="Drift monitoring Rakuten classification.")
    for project in workspace.list_projects():
        if project.name == project_name:
            return project
    raise RuntimeError(f"Impossible de récupérer le projet '{project_name}' dans le workspace Evidently.")


def publish_report(workspace: Workspace, project_id, report: Report, description: str | None = None) -> None:
    LOGGER.info("Publication du rapport dans le workspace Evidently (%s)", project_id)
    
    if description:
        report.tags = [description]

    workspace.add_report(
        project_id=project_id,
        report=report
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    config = DriftReportConfig(
        baseline_dir=Path(args.baseline_dir),
        current_dir=Path(args.current_dir),
        output_dir=Path("artifacts/evidently_reports"),
        baseline_x_name=args.baseline_x,
        baseline_y_name=args.baseline_y,
        current_x_name=args.current_x,
        current_y_name=args.current_y,
        metadata_filename=args.metadata_file,
        target_column=args.target_column,
        preprocess_text=not args.no_text_preprocess,
        timestamp=args.timestamp,
    )

    runner = EvidentlyDriftRunner(config)
    LOGGER.info("Génération du rapport Evidently...")
    output_dir, report = runner.run()
    LOGGER.info("Rapport généré dans %s", output_dir)

    workspace_path = Path(args.workspace)
    workspace = ensure_workspace(workspace_path)
    project = ensure_project(workspace, args.project_name)

    # Construire automatiquement la description depuis les métadonnées
    description = args.run_description
    if not description:
        metadata_path = Path(args.current_dir) / args.metadata_file
        if metadata_path.exists():
            try:
                import json
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                week_name = metadata.get("week_name", "unknown")
                bias = metadata.get("bias", 0.0) or metadata.get("bias_strength", 0.0)
                bias_pct = int(bias * 100)
                if bias_pct == 0:
                    description = f"{week_name.replace('_', ' ').title()} - Baseline (pas de biais)"
                else:
                    description = f"{week_name.replace('_', ' ').title()} - Biais {bias_pct}%"
                LOGGER.info("Description auto-générée : %s", description)
            except Exception as e:
                LOGGER.warning("Impossible de lire les métadonnées : %s", e)
                description = None

    # Enregistrer la description dans le résumé JSON pour référence
    if description:
        summary_file = output_dir / "summary.json"
        if summary_file.exists():
            try:
                summary = json.loads(summary_file.read_text(encoding="utf-8"))
                summary["report_label"] = description
                summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            except Exception as e:
                LOGGER.warning("Impossible de mettre à jour le summary: %s", e)

    publish_report(workspace=workspace, project_id=project.id, report=report, description=description)
    LOGGER.info("Publication terminée. Consultez l'UI Evidently pour visualiser le run.")
    if description:
        LOGGER.info("📊 Rapport labellé: %s", description)


if __name__ == "__main__":
    main()

