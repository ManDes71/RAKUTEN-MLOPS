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


DEFAULT_WEEK_SPECS: Sequence[Dict[str, float]] = (
    {"name": "week_00", "bias": 0.00},
    {"name": "week_01", "bias": 0.02},
    {"name": "week_02", "bias": 0.08},
    {"name": "week_03", "bias": 0.30},
)


@dataclass
class DriftSimulator:
    """Generate biased weekly datasets based on the historical training set."""

    baseline_dir: Path = Path("data/raw")
    output_dir: Path = Path("data/simulated_weeks")
    indices_file: str = "used_indices.json"
    week_specs: Sequence[Dict[str, float]] = DEFAULT_WEEK_SPECS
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

        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Impossible de charger les données de base. "
                f"Fichiers attendus: {x_path} et {y_path}"
            )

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
        
            # Filtrer le DataFrame pour exclure les index utilisés
            X_df = X_df[~X_df.index.isin(all_used_indices)].copy()
            y_df = y_df[~y_df.index.isin(all_used_indices)].copy()
        
            print(f"\n📊 Dataset original: {len(X_df) + len(all_used_indices)} échantillons")
            print(f"📊 Échantillons train/val exclus: {len(all_used_indices)}")
            print(f"📊 Dataset disponible pour semaines: {len(X_df)} échantillons")
        else:
            print(f"⚠️  Fichier {self.indices_file} introuvable, utilisation du dataset complet")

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

    def _sample_balanced_disjoint(self) -> List[pd.DataFrame]:
        """
        Sample balanced and non-overlapping weeks.
        Returns one DataFrame per week with equal samples per class.
        """
        # Calculer la taille max par classe (classe minoritaire / nombre de semaines)
        class_counts = self._baseline_df["prdtypecode"].value_counts()
        min_class_count = class_counts.min()
        n_weeks = len(self.week_specs)
        samples_per_class = min_class_count // n_weeks
        
        if samples_per_class < 1:
            raise ValueError(
                f"Pas assez d'échantillons dans la classe minoritaire ({min_class_count}) "
                f"pour générer {n_weeks} semaines équilibrées. "
                f"Minimum requis: {n_weeks} échantillons par classe."
            )
        
        n_classes = self._baseline_df["prdtypecode"].nunique()
        total_per_week = samples_per_class * n_classes
        
        print(f"\n📊 Configuration de l'échantillonnage:")
        print(f"   • Classes: {n_classes}")
        print(f"   • Classe minoritaire: {min_class_count} échantillons")
        print(f"   • Échantillons par classe et par semaine: {samples_per_class}")
        print(f"   • Total par semaine: {total_per_week}")
        print(f"   • Total sur {n_weeks} semaines: {total_per_week * n_weeks}\n")
        
        # Fixer le seed pour reproductibilité
        np.random.seed(self.random_seed)
        
        # Pour chaque classe, tirer tous les indices nécessaires d'un coup
        weeks_samples = [[] for _ in range(n_weeks)]
        
        for class_label in sorted(self._baseline_df["prdtypecode"].unique()):
            class_data = self._baseline_df[self._baseline_df["prdtypecode"] == class_label]
            
            # Tirer samples_per_class * n_weeks indices sans remise
            total_needed = samples_per_class * n_weeks
            sampled = class_data.sample(n=total_needed, replace=False, random_state=self.random_seed + int(class_label))
            
            # Répartir équitablement entre les semaines
            chunks = np.array_split(sampled, n_weeks)
            for week_idx, chunk in enumerate(chunks):
                weeks_samples[week_idx].append(chunk)
        
        # Concatener et mélanger chaque semaine
        weeks_dfs = []
        for week_idx, week_data in enumerate(weeks_samples):
            week_df = pd.concat(week_data, ignore_index=True)
            # Mélanger les lignes pour éviter un ordre par classe
            week_df = week_df.sample(frac=1, random_state=self.random_seed + week_idx).reset_index(drop=True)
            weeks_dfs.append(week_df)
        
        return weeks_dfs

    def _apply_target_permutation(self, df: pd.DataFrame, permutation_rate: float, week_idx: int) -> pd.DataFrame:
        """
        Apply balanced circular target permutation to simulate drift.
        Ensures class balance is preserved after permutation.
        
        Args:
            df: DataFrame with 'prdtypecode' column
            permutation_rate: Proportion of samples to permute (0.0 to 1.0)
            week_idx: Week index for reproducible randomness
        
        Returns:
            DataFrame with permuted targets
        """
        df = df.copy()
        
        if permutation_rate <= 0:
            return df
        
        num_classes = df["prdtypecode"].nunique()
        
        # Calculer combien d'échantillons permuter PAR CLASSE
        samples_per_class = len(df) // num_classes
        n_to_permute_per_class = int(samples_per_class * permutation_rate)
        
        if n_to_permute_per_class == 0:
            return df
        
        # Seed spécifique à cette semaine
        np.random.seed(self.random_seed + 1000 + week_idx)
        
        # Pour chaque classe, sélectionner exactement n_to_permute_per_class échantillons
        indices_to_permute = []
        for class_label in sorted(df["prdtypecode"].unique()):
            class_indices = df[df["prdtypecode"] == class_label].index.tolist()
            selected = np.random.choice(class_indices, size=n_to_permute_per_class, replace=False)
            indices_to_permute.extend(selected)
        
        # Rotation circulaire : classe k → classe (k+1) % num_classes
        original_targets = df.loc[indices_to_permute, "prdtypecode"].values
        df.loc[indices_to_permute, "prdtypecode"] = (original_targets + 1) % num_classes
        
        total_permuted = len(indices_to_permute)
        print(f"   🔄 Permutation équilibrée: {total_permuted}/{len(df)} échantillons ({total_permuted/len(df)*100:.1f}%)")
        print(f"      → {n_to_permute_per_class} échantillons par classe")
        
        return df

    def _save_week(self, week_name: str, week_df: pd.DataFrame, bias: float, overwrite: bool) -> None:
        """Save a week dataset to disk."""
        week_dir = self.output_dir / week_name
        
        if week_dir.exists() and not overwrite:
            print(f"⏭️  {week_name} existe déjà → passe (utilise --force pour régénérer).")
            return
        
        week_dir.mkdir(parents=True, exist_ok=True)

        X_week = week_df[self._feature_columns].copy()
        y_week = week_df[[self._id_column, "prdtypecode"]].copy()

        X_path = week_dir / "X_week.csv"
        y_path = week_dir / "Y_week.csv"
        meta_path = week_dir / "metadata.json"

        X_week.to_csv(X_path, index=False)
        y_week.to_csv(y_path, index=False)

        metadata = {
            "week_name": week_name,
            "permutation_rate": bias,
            "sample_size": len(week_df),
            "n_classes": week_df["prdtypecode"].nunique(),
            "class_distribution": week_df["prdtypecode"].value_counts().sort_index().to_dict(),
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"✅  {week_name} générée ({len(week_df)} lignes) → {week_dir}\n")

    def generate_all(self, overwrite: bool = False) -> None:
        """Generate all configured weeks with balanced, disjoint samples."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print("=" * 70)
        print("🔬 GÉNÉRATION DES SEMAINES SIMULÉES")
        print("=" * 70)
        
        # Échantillonner les semaines d'un coup (garantit non-chevauchement)
        weeks_data = self._sample_balanced_disjoint()
        
        print("🎯 Application du drift par permutation de targets:\n")
        
        for idx, (spec, week_df) in enumerate(zip(self.week_specs, weeks_data)):
            week_name = spec["name"]
            permutation_rate = float(spec.get("bias", 0.0))
            
            print(f"📅 {week_name} (drift={permutation_rate*100:.0f}%):")
            
            # Appliquer la permutation de targets avec le week_idx
            week_df_drifted = self._apply_target_permutation(week_df, permutation_rate, idx)            
            # Sauvegarder
            self._save_week(week_name, week_df_drifted, permutation_rate, overwrite)
        
        print("=" * 70)
        print("✅ GÉNÉRATION TERMINÉE")
        print("=" * 70)


def list_generated_weeks(output_dir: Path | str) -> List[Path]:
    """Return ordered list of generated week directories."""
    base = Path(output_dir)
    if not base.exists():
        return []
    weeks = sorted([p for p in base.iterdir() if p.is_dir()])
    return weeks


__all__ = ["DriftSimulator", "DEFAULT_WEEK_SPECS", "list_generated_weeks"]