"""
Evidently integration helpers to compute data/target drift reports between the
baseline training data (stored as artifacts) and a "last-week" dataset.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
from evidently.report import Report

from src.features.build_features import TextPreprocessor

logger = logging.getLogger(__name__)


@dataclass
class DriftReportConfig:
    baseline_dir: Path = Path("artifacts")
    current_dir: Path = Path("data/last-week")
    output_dir: Path = Path("artifacts/evidently_reports")
    baseline_x_name: str = "X_ref_balanced.csv"
    baseline_y_name: str = "y_ref_balanced.csv"
    current_x_name: str = "X_week.csv"
    current_y_name: str = "Y_week.csv"
    metadata_filename: str = "metadata.json"
    target_column: str = "prdtypecode"
    text_columns: List[str] = field(default_factory=lambda: ["description"])
    drop_columns: List[str] = field(
        default_factory=lambda: ["Unnamed: 0", "designation", "productid", "imageid", "image_path"]
    )
    preprocess_text: bool = True
    timestamp: Optional[str] = None

    def run_output_dir(self) -> Path:
        ts = self.timestamp or datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        return self.output_dir / ts


class EvidentlyDriftRunner:
    def __init__(self, config: DriftReportConfig):
        self.config = config
        self.text_preprocessor: Optional[TextPreprocessor] = (
            TextPreprocessor() if config.preprocess_text else None
        )

    def run(self) -> Tuple[Path, Report]:
        logger.info("Chargement des données baseline depuis %s", self.config.baseline_dir)
        baseline_df = self._load_baseline_df()
        logger.info("Chargement des données courantes depuis %s", self.config.current_dir)
        current_df = self._load_current_df()

        baseline_df, current_df = self._align_columns(baseline_df, current_df)
        column_mapping = self._build_column_mapping(baseline_df)

        report = Report(metrics=[DataDriftPreset(), TargetDriftPreset()])
        logger.info("Exécution du rapport Evidently...")
        report.run(reference_data=baseline_df, current_data=current_df, column_mapping=column_mapping)

        output_dir = self.config.run_output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)

        report_html = output_dir / "report.html"
        report_json = output_dir / "report.json"
        summary_json = output_dir / "summary.json"

        report.save_html(str(report_html))
        report_dict = report.as_dict()
        report_json.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")

        summary = self._build_summary(report_dict, baseline_df, current_df)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Rapport Evidently généré dans %s", output_dir)
        return output_dir, report

    # ------------------------------------------------------------------ loaders
    def _load_baseline_df(self) -> pd.DataFrame:
        cfg = self.config
        x_path = cfg.baseline_dir / cfg.baseline_x_name
        y_path = cfg.baseline_dir / cfg.baseline_y_name

        logger.info("Chargement des données baseline depuis %s, %s", x_path, y_path)
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Impossible de trouver les fichiers baseline ({x_path}, {y_path})."
            )

        if x_path.suffix == ".csv":
            X = pd.read_csv(x_path)
        else:
            X = pd.read_pickle(x_path)

        if y_path.suffix == ".csv":
            y = pd.read_csv(y_path)
        else:
            y = pd.read_pickle(y_path)

        return self._preprocess_raw_df(X, y)

    def _load_current_df(self) -> pd.DataFrame:
        cfg = self.config
        x_path = cfg.current_dir / cfg.current_x_name
        y_path = cfg.current_dir / cfg.current_y_name
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Impossible de trouver les fichiers de la semaine courante ({x_path}, {y_path})."
            )

        X = pd.read_csv(x_path)
        y = pd.read_csv(y_path)
        return self._preprocess_raw_df(X, y)

    def _preprocess_raw_df(self, X: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if "designation" in df.columns:
            df["designation"] = df["designation"].fillna("")
        if "description" in df.columns:
            df["description"] = df["description"].fillna("")
        if "designation" in df.columns and "description" in df.columns:
            df["description"] = (df["designation"].astype(str) + " " + df["description"].astype(str)).str.strip()
        if "designation" in df.columns:
            df = df.drop(columns="designation")

        for col in self.config.drop_columns:
            if col in df.columns:
                df = df.drop(columns=col)
                
        # Drop any remaining "Unnamed" columns (artifacts from CSV save/load)
        unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed:")]
        if unnamed_cols:
            df = df.drop(columns=unnamed_cols)
        
        # Ensure target column is present
        if self.config.target_column in y.columns:
            df[self.config.target_column] = y[self.config.target_column].values
        elif y.shape[1] == 1:
             df[self.config.target_column] = y.squeeze()

        if self.text_preprocessor and "description" in df.columns:
            logger.info("Prétraitement texte pour alignement.")
            df["description"] = df["description"].apply(self.text_preprocessor.preprocess_text)
            
            # Patch: Replace empty strings with a space to avoid ZeroDivisionError in Evidently features
            # (some features divide by len(text))
            mask_empty = df["description"].str.len() == 0
            if mask_empty.any():
                logger.info("Remplacement de %d chaînes vides par un espace pour éviter les erreurs Evidently.", mask_empty.sum())
                df.loc[mask_empty, "description"] = " "

        return df.reset_index(drop=True)

    # ------------------------------------------------------------------ utilities
    def _align_columns(self, baseline: pd.DataFrame, current: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        baseline_cols = set(baseline.columns)
        current_cols = set(current.columns)
        common_cols = list(sorted(baseline_cols & current_cols))

        if self.config.target_column not in common_cols:
            raise ValueError(
                f"La colonne cible '{self.config.target_column}' doit être présente dans les deux jeux."
            )

        baseline_aligned = baseline[common_cols].copy()
        current_aligned = current[common_cols].copy()

        # cast target to int for consistency
        baseline_aligned[self.config.target_column] = baseline_aligned[self.config.target_column].astype(int)
        current_aligned[self.config.target_column] = current_aligned[self.config.target_column].astype(int)

        return baseline_aligned, current_aligned

    def _build_column_mapping(self, df: pd.DataFrame) -> ColumnMapping:
        target = self.config.target_column
        numerical_features: List[str] = []
        categorical_features: List[str] = []
        text_features: List[str] = []

        for col in df.columns:
            if col == target:
                continue
            if col in self.config.text_columns:
                text_features.append(col)
            elif pd.api.types.is_numeric_dtype(df[col]):
                numerical_features.append(col)
            else:
                categorical_features.append(col)

        return ColumnMapping(
            target=target,
            prediction=None,
            numerical_features=numerical_features,
            categorical_features=categorical_features,
            text_features=text_features,
        )

    def _build_summary(
        self,
        report_dict: Dict,
        baseline_df: pd.DataFrame,
        current_df: pd.DataFrame,
    ) -> Dict:
        data_drift = next(
            (m for m in report_dict.get("metrics", []) if m.get("metric") == "DataDriftTable"),
            None,
        )
        target_drift = next(
            (m for m in report_dict.get("metrics", []) if m.get("metric") == "TargetDriftPreset"),
            None,
        )

        summary = {
            "generated_at_utc": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
            "baseline_rows": int(len(baseline_df)),
            "current_rows": int(len(current_df)),
            "target_column": self.config.target_column,
            "data_drift": {},
            "target_drift": {},
            "current_metadata": self._load_current_metadata(),
        }

        if data_drift:
            result = data_drift.get("result", {})
            summary["data_drift"] = {
                "dataset_drift": result.get("dataset_drift"),
                "share_drifted_columns": result.get("share_of_drifted_columns"),
                "nb_drifted_columns": result.get("number_of_drifted_columns"),
                "threshold": result.get("drift_share"),
            }

        if target_drift:
            result = target_drift.get("result", {})
            summary["target_drift"] = {
                "drift_detected": result.get("drift_detected"),
                "stattest_name": result.get("stattest_name"),
                "score": result.get("drift_score"),
                "current_distribution": result.get("current", {}).get("distr"),
                "reference_distribution": result.get("reference", {}).get("distr"),
            }

        summary["status"] = self._compute_status(summary)
        return summary

    def _load_current_metadata(self) -> Dict:
        meta_path = self.config.current_dir / self.config.metadata_filename
        if meta_path.exists():
            try:
                return json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as err:
                logger.warning("Impossible de lire %s: %s", meta_path, err)
        return {}

    @staticmethod
    def _compute_status(summary: Dict) -> str:
        data_drift = summary.get("data_drift", {})
        target_drift = summary.get("target_drift", {})

        if data_drift.get("dataset_drift") or target_drift.get("drift_detected"):
            return "alert"
        if data_drift or target_drift:
            return "ok"
        return "unknown"


__all__ = ["DriftReportConfig", "EvidentlyDriftRunner"]

