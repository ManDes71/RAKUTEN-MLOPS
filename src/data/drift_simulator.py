"""
Utilities to create simulated weekly datasets that exhibit a progressive
distribution drift. The generated CSV files can be versioned via DVC and later
used by monitoring workflows (Airflow + Evidently).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence
import json

import numpy as np
import pandas as pd


DEFAULT_WEEK_SPECS: Sequence[Dict[str, float]] = (
    {"name": "week_01", "bias": 0.05},
    {"name": "week_02", "bias": 0.12},
    {"name": "week_03", "bias": 0.20},
)


@dataclass
class DriftSimulator:
    """Generate biased weekly datasets based on the historical training set."""

    baseline_dir: Path = Path("data/raw")
    output_dir: Path = Path("data/simulated_weeks")
    sample_size: int | None = None
    week_specs: Sequence[Dict[str, float]] = DEFAULT_WEEK_SPECS
    random_seed: int = 42

    _baseline_df: pd.DataFrame = field(init=False, repr=False)
    _feature_columns: List[str] = field(init=False, repr=False)
    _id_column: str = field(default="Unnamed: 0", init=False, repr=False)
    _major_classes: List[int] = field(init=False, repr=False)
    _minor_classes: List[int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.baseline_dir = Path(self.baseline_dir)
        self.output_dir = Path(self.output_dir)
        self._baseline_df = self._load_baseline_dataframe()
        self._feature_columns = [col for col in self._baseline_df.columns if col != "prdtypecode"]
        self._initialise_class_groups()
        if self.sample_size is None:
            self.sample_size = min(2000, len(self._baseline_df))
        if self.sample_size <= 0:
            raise ValueError("sample_size must be a positive integer")

    def _load_baseline_dataframe(self) -> pd.DataFrame:
        x_path = self.baseline_dir / "X_train_update.csv"
        y_path = self.baseline_dir / "Y_train_CVw08PX.csv"

        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Impossible de charger les données de base. "
                f"Fichiers attendus: {x_path} et {y_path}"
            )

        X_df = pd.read_csv(x_path)
        y_df = pd.read_csv(y_path)

        # Align on the id column if present, otherwise rely on index order
        if self._id_column in X_df.columns and self._id_column in y_df.columns:
            df = X_df.merge(
                y_df[[self._id_column, "prdtypecode"]],
                on=self._id_column,
                how="inner",
            )
        else:
            df = pd.concat([X_df, y_df["prdtypecode"]], axis=1)

        if "prdtypecode" not in df.columns:
            raise ValueError("La colonne 'prdtypecode' est absente des données chargées.")

        return df

    def _initialise_class_groups(self) -> None:
        counts = self._baseline_df["prdtypecode"].value_counts().sort_values(ascending=False)
        # Boost top 5 classes, reduce bottom 5 (or fewer if dataset is small)
        self._major_classes = counts.head(min(5, len(counts))).index.tolist()
        self._minor_classes = counts.tail(min(5, len(counts))).index.tolist()

    def generate_all(self, overwrite: bool = False) -> None:
        """Generate all configured weeks."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for idx, spec in enumerate(self.week_specs):
            week_name = spec["name"]
            bias = float(spec.get("bias", 0.0))
            seed = self.random_seed + idx
            self._generate_week_dataset(week_name, bias, seed, overwrite=overwrite)

    def _generate_week_dataset(self, week_name: str, bias: float, seed: int, overwrite: bool) -> None:
        week_dir = self.output_dir / week_name
        if week_dir.exists() and not overwrite:
            print(f"⏭️  {week_name} existe déjà → passe (utilise --force pour régénérer).")
            return
        week_dir.mkdir(parents=True, exist_ok=True)

        sample = self._sample_with_bias(bias=bias, random_state=seed)
        X_week = sample[self._feature_columns].copy()
        y_week = sample[[self._id_column, "prdtypecode"]].copy()

        X_path = week_dir / f"X_{week_name}.csv"
        y_path = week_dir / f"Y_{week_name}.csv"
        meta_path = week_dir / "metadata.json"

        X_week.to_csv(X_path, index=False)
        y_week.to_csv(y_path, index=False)

        metadata = {
            "week_name": week_name,
            "bias_strength": bias,
            "sample_size": len(sample),
            "boosted_classes": self._major_classes,
            "reduced_classes": self._minor_classes,
            "class_distribution": sample["prdtypecode"].value_counts(normalize=True).to_dict(),
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"✅  {week_name} générée ({len(sample)} lignes) → {week_dir}")

    def _sample_with_bias(self, bias: float, random_state: int) -> pd.DataFrame:
        weights = np.ones(len(self._baseline_df))
        major_mask = self._baseline_df["prdtypecode"].isin(self._major_classes)
        minor_mask = self._baseline_df["prdtypecode"].isin(self._minor_classes)

        weights[major_mask] *= 1.0 + bias
        weights[minor_mask] *= max(1.0 - bias, 0.05)

        weights = weights / weights.sum()

        sample = self._baseline_df.sample(
            n=self.sample_size,
            weights=weights,
            replace=False,
            random_state=random_state,
        )
        return sample.reset_index(drop=True)


def list_generated_weeks(output_dir: Path | str) -> List[Path]:
    """Return ordered list of generated week directories."""
    base = Path(output_dir)
    if not base.exists():
        return []
    weeks = sorted([p for p in base.iterdir() if p.is_dir()])
    return weeks


__all__ = ["DriftSimulator", "DEFAULT_WEEK_SPECS", "list_generated_weeks"]

