"""
Utilities to create simulated weekly datasets that exhibit a progressive
distribution drift. The generated CSV files can be versioned via DVC and later
used by monitoring workflows (Airflow + Evidently).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence
import json

import numpy as np
import pandas as pd


DEFAULT_WEEK_SPECS: Sequence[Dict] = (
    {"name": "week_00", "multiplier": {"popular": 1.0, "medium": 1.0, "rare": 1.0}, "drift_intensity": 0.0},
    {"name": "week_01", "multiplier": {"popular": 1.3, "medium": 1.0, "rare": 0.7}, "drift_intensity": 0.3},
    {"name": "week_02", "multiplier": {"popular": 1.6, "medium": 1.0, "rare": 0.5}, "drift_intensity": 0.6},
    {"name": "week_03", "multiplier": {"popular": 2.0, "medium": 1.0, "rare": 0.3}, "drift_intensity": 1.0},
)


@dataclass
class DriftSimulator:
    """Generate weekly datasets with progressive class distribution drift."""

    baseline_dir: Path = Path("data/raw")
    output_dir: Path = Path("data/simulated_weeks")
    indices_file: str = "used_indices.json"
    week_specs: Sequence[Dict] = DEFAULT_WEEK_SPECS
    random_seed: int = 42

    _baseline_df: pd.DataFrame = field(init=False, repr=False)
    _feature_columns: List[str] = field(init=False, repr=False)
    _id_column: str = field(default="Unnamed: 0", init=False, repr=False)

    def __post_init__(self) -> None:
        self.baseline_dir = Path(self.baseline_dir)
        self.output_dir = Path(self.output_dir)
        self._baseline_df = self._load_baseline_dataframe()
        self._feature_columns = [col for col in self._baseline_df.columns if col != "prdtypecode"]

    def _load_baseline_dataframe(self) -> pd.DataFrame:
        """Load and filter baseline data, excluding train/val indices."""
        x_path = self.baseline_dir / "X_train_update.csv"
        y_path = self.baseline_dir / "Y_train_CVw08PX.csv"

        X_df = pd.read_csv(x_path)
        y_df = pd.read_csv(y_path)

        # Charger les indices utilisés pour train/val (si disponible)
        indices_file_path = self.output_dir / self.indices_file
        if indices_file_path.exists():
            with open(indices_file_path, 'r') as f:
                used_indices_data = json.load(f)
            
            train_indices = used_indices_data.get('train_indices', [])
            val_indices = used_indices_data.get('val_indices', [])
            all_used_indices = set(train_indices + val_indices)
        
            X_df = X_df[~X_df.index.isin(all_used_indices)].copy()
            y_df = y_df[~y_df.index.isin(all_used_indices)].copy()
        
            print(f"\n📊 Dataset disponible: {len(X_df)} échantillons (exclus train/val: {len(all_used_indices)})")
        else:
            print(f"📊 Dataset disponible: {len(X_df)} échantillons")

        # Merge X and y
        if self._id_column in X_df.columns and self._id_column in y_df.columns:
            df = X_df.merge(y_df[[self._id_column, "prdtypecode"]], on=self._id_column, how="inner")
        else:
            df = pd.concat([X_df, y_df["prdtypecode"]], axis=1)

        return df

    def _sample_with_progressive_imbalance(self) -> List[pd.DataFrame]:
        """
        Sample weeks with progressive class distribution drift.
        Week 0 is balanced, subsequent weeks show increasing class imbalance.
        """
        np.random.seed(self.random_seed)
        
        class_labels = sorted(self._baseline_df["prdtypecode"].unique())
        n_classes = len(class_labels)
        n_weeks = len(self.week_specs)
        
        # Calculer les échantillons disponibles par classe
        class_counts = {cls: len(self._baseline_df[self._baseline_df["prdtypecode"] == cls]) 
                       for cls in class_labels}
        
        # Taille de base : classe minoritaire divisée par nombre de semaines
        min_class_count = min(class_counts.values())
        base_samples_per_class = min_class_count // n_weeks
        
        # Diviser les classes en 3 groupes (par taille décroissante)
        sorted_classes = sorted(class_labels, key=lambda c: class_counts[c], reverse=True)
        n_per_group = n_classes // 3
        popular_classes = sorted_classes[:n_per_group]
        medium_classes = sorted_classes[n_per_group:2*n_per_group]
        rare_classes = sorted_classes[2*n_per_group:]
        
        print(f"\n📊 Configuration: {n_classes} classes, {base_samples_per_class} échantillons/classe/semaine (base)")
        print(f"   Populaires (↗): {len(popular_classes)} | Moyennes (→): {len(medium_classes)} | Rares (↘): {len(rare_classes)}\n")
        
        weeks_dfs = []
        used_indices = set()
        
        for week_idx, spec in enumerate(self.week_specs):
            week_name = spec["name"]
            multipliers = spec["multiplier"]
            week_samples = []
            
            print(f"📅 {week_name} (×{multipliers['popular']}/{multipliers['medium']}/{multipliers['rare']}):")
            
            for cls in class_labels:
                # Déterminer le multiplicateur
                if cls in popular_classes:
                    mult = multipliers["popular"]
                elif cls in medium_classes:
                    mult = multipliers["medium"]
                else:
                    mult = multipliers["rare"]
                
                # Calculer le nombre d'échantillons
                n_samples = int(base_samples_per_class * mult)
                
                # Récupérer les échantillons disponibles
                available_mask = (self._baseline_df["prdtypecode"] == cls) & (~self._baseline_df.index.isin(used_indices))
                class_data = self._baseline_df[available_mask]
                n_samples = min(n_samples, len(class_data))
                
                if n_samples > 0:
                    sampled = class_data.sample(n=n_samples, random_state=self.random_seed + week_idx * 100 + int(cls))
                    week_samples.append(sampled)
                    used_indices.update(sampled.index)
            
            # Combiner et mélanger (sans reset_index pour conserver les index originaux)
            week_df = pd.concat(week_samples)
            week_df = week_df.sample(frac=1, random_state=self.random_seed + week_idx)
            weeks_dfs.append(week_df)
            
            # Stats
            class_dist = week_df["prdtypecode"].value_counts().sort_index()
            print(f"   ✅ {len(week_df)} échantillons | min={class_dist.min()}, max={class_dist.max()}, std={class_dist.std():.1f}\n")
        
        return weeks_dfs

    def _save_week(self, week_name: str, week_df: pd.DataFrame, drift_intensity: float, overwrite: bool) -> None:
        """Save a week dataset to disk."""
        week_dir = self.output_dir / week_name
        
        if week_dir.exists() and not overwrite:
            print(f"⏭️  {week_name} existe déjà (utilise --force pour régénérer)")
            return
        
        week_dir.mkdir(parents=True, exist_ok=True)

        X_week = week_df[self._feature_columns]
        y_week = week_df[[self._id_column, "prdtypecode"]]

        X_path = week_dir / "X_week.csv"
        y_path = week_dir / "Y_week.csv"
        meta_path = week_dir / "metadata.json"

        X_week.to_csv(X_path, index=True)
        y_week.to_csv(y_path, index=True)

        metadata = {
            "week_name": week_name,
            "drift_intensity": drift_intensity,
            "sample_size": len(week_df),
            "n_classes": week_df["prdtypecode"].nunique(),
            "class_distribution": week_df["prdtypecode"].value_counts().sort_index().to_dict(),
            "sampled_indices": week_df.index.tolist(),
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"✅ {week_name} sauvegardée ({len(week_df)} lignes)\n")

    def generate_all(self, overwrite: bool = False) -> None:
        """Generate all configured weeks with progressive class distribution drift."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print("=" * 70)
        print("🔬 GÉNÉRATION DES SEMAINES SIMULÉES")
        print("=" * 70)
        
        weeks_data = self._sample_with_progressive_imbalance()
        
        print("💾 Sauvegarde:\n")
        for spec, week_df in zip(self.week_specs, weeks_data):
            self._save_week(spec["name"], week_df, spec.get("drift_intensity", 0.0), overwrite)
        
        print("=" * 70)
        print("✅ GÉNÉRATION TERMINÉE")
        print("=" * 70)


def list_generated_weeks(output_dir: Path | str) -> List[Path]:
    """Return ordered list of generated week directories."""
    base = Path(output_dir)
    if not base.exists():
        return []
    return sorted([p for p in base.iterdir() if p.is_dir()])


__all__ = ["DriftSimulator", "DEFAULT_WEEK_SPECS", "list_generated_weeks"]
