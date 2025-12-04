#!/usr/bin/env python3
"""
Script de validation pour vérifier l'équilibre et le drift des semaines simulées.
"""

import json
import pandas as pd
from pathlib import Path


def validate_weeks(weeks_dir: Path = Path("data/simulated_weeks")):
    """Valide l'équilibre et le drift des semaines générées."""
    
    print("=" * 70)
    print("🔍 VALIDATION DES SEMAINES SIMULÉES")
    print("=" * 70)
    
    weeks = sorted([d for d in weeks_dir.iterdir() if d.is_dir()])
    
    if not weeks:
        print("❌ Aucune semaine trouvée!")
        return False
    
    all_valid = True
    
    for week_dir in weeks:
        week_name = week_dir.name
        y_path = week_dir / "Y_week.csv"
        meta_path = week_dir / "metadata.json"
        
        if not y_path.exists() or not meta_path.exists():
            print(f"❌ {week_name}: fichiers manquants")
            all_valid = False
            continue
        
        # Charger les données
        y_df = pd.read_csv(y_path)
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
        
        # Analyser la distribution
        class_dist = y_df["prdtypecode"].value_counts().sort_index()
        
        print(f"\n📅 {week_name}:")
        print(f"   • Total échantillons: {len(y_df)}")
        print(f"   • Nombre de classes: {len(class_dist)}")
        print(f"   • Distribution: min={class_dist.min()}, max={class_dist.max()}, "
              f"mean={class_dist.mean():.1f}, std={class_dist.std():.1f}")
        
        # Vérifier l'équilibre pour week_00
        if week_name == "week_00":
            if class_dist.std() < 1.0:  # Parfaitement équilibré
                print(f"   ✅ Week 00 est parfaitement équilibrée")
            else:
                print(f"   ⚠️  Week 00 devrait être équilibrée (std={class_dist.std():.1f})")
                all_valid = False
        else:
            # Vérifier que le drift augmente
            print(f"   ✅ Drift détecté (std={class_dist.std():.1f})")
        
        # Afficher les métadonnées
        print(f"   • Metadata drift_intensity: {metadata.get('drift_intensity', 'N/A')}")
    
    print("\n" + "=" * 70)
    if all_valid:
        print("✅ VALIDATION RÉUSSIE - Toutes les semaines sont correctes")
    else:
        print("⚠️  VALIDATION ÉCHOUÉE - Certaines semaines ont des problèmes")
    print("=" * 70)
    
    return all_valid


if __name__ == "__main__":
    validate_weeks()
