#!/usr/bin/env python3
"""
Visualise la distribution des classes pour chaque semaine simulée.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import os


def visualize_drift(weeks_dir: Path = Path("data/simulated_weeks"), output_path: Path = None):
    """Crée un graphique montrant le drift de distribution."""
    
    weeks = sorted([d for d in weeks_dir.iterdir() if d.is_dir()])
    
    if not weeks:
        print("❌ Aucune semaine trouvée!")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, week_dir in enumerate(weeks):
        week_name = week_dir.name
        y_path = week_dir / "Y_week.csv"
        meta_path = week_dir / "metadata.json"
        
        if not y_path.exists():
            continue
        
        # Charger les données
        y_df = pd.read_csv(y_path)
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
        
        # Créer le graphique
        ax = axes[idx]
        class_dist = y_df["prdtypecode"].value_counts().sort_index()
        
        ax.bar(range(len(class_dist)), class_dist.values, color='steelblue', alpha=0.7)
        ax.set_title(f"{week_name.upper()} - Drift intensity: {metadata.get('drift_intensity', 0)}", 
                     fontsize=12, fontweight='bold')
        ax.set_xlabel("Classe (index)")
        ax.set_ylabel("Nombre d'échantillons")
        ax.grid(axis='y', alpha=0.3)
        
        # Ajouter les statistiques
        stats_text = f"Min: {class_dist.min()}, Max: {class_dist.max()}, Std: {class_dist.std():.1f}"
        ax.text(0.98, 0.95, stats_text, transform=ax.transAxes,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                fontsize=9)
    
    plt.tight_layout()
    
    if output_path is None:
        output_path = Path("/home/ubuntu/.gemini/antigravity/brain/a5a96ca2-7c37-4df7-a66e-9f999e9a7c52/drift_visualization.png")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    os.system(f"cp {output_path} artifacts/drift_visualization.png")
    print(f"✅ Graphique sauvegardé: {output_path}")
    
    return output_path


if __name__ == "__main__":
    visualize_drift()
