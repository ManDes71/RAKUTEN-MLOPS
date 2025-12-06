"""
Module pour recréer les données d'entraînement historiques
à partir des indices utilisés lors du training initial.
"""

import pandas as pd
import json
import os
from pathlib import Path


class HistoricalDataReconstructor:
    """
    Reconstruit les données d'entraînement historiques à partir des indices
    sauvegardés dans used_indices.json
    """
    
    def __init__(self, data_dir="data/preprocessed", indices_file="data/simulated_weeks/used_indices.json"):
        """
        Initialise le reconstructeur.
        
        Args:
            data_dir: Répertoire contenant les données preprocessées
            indices_file: Chemin vers le fichier JSON contenant les indices utilisés
        """
        self.data_dir = data_dir
        self.indices_file = indices_file
    
    def load_data(self):
        """
        Charge les données complètes (similaire à DataImporter.load_data)
        
        Returns:
            DataFrame contenant toutes les données avec les colonnes:
            - description
            - productid
            - imageid
            - prdtypecode
        """
        print("📥 Chargement des données complètes...")
        
        # Charger X_train
        data = pd.read_csv(f"{self.data_dir}/X_train_update.csv")
        data["description"] = data["designation"] + str(data["description"])
        data = data.drop(["Unnamed: 0", "designation"], axis=1)
        
        # Charger Y_train
        target = pd.read_csv(f"{self.data_dir}/Y_train_CVw08PX.csv")
        target = target.drop(["Unnamed: 0"], axis=1)
        
        # Concaténer
        df = pd.concat([data, target], axis=1)
        
        print(f"  ✅ {len(df)} échantillons chargés")
        return df
    
    def load_used_indices(self):
        """
        Charge les indices utilisés depuis le fichier JSON.
        
        Returns:
            dict: Dictionnaire contenant 'train_indices' et 'val_indices'
        """
        print(f"📥 Chargement des indices depuis {self.indices_file}...")
        
        if not os.path.exists(self.indices_file):
            raise FileNotFoundError(f"Fichier d'indices non trouvé: {self.indices_file}")
        
        # Charger le fichier used_indices.json contenant les indices train et val
        with open(self.indices_file, 'r') as f:
            indices_data = json.load(f)
        
        train_indices = indices_data.get('train_indices', [])
        val_indices = indices_data.get('val_indices', [])
        
        print(f"  ✅ {len(train_indices)} indices train")
        print(f"  ✅ {len(val_indices)} indices val")
        print(f"  ✅ {len(train_indices) + len(val_indices)} indices total")
        
        return {
            'train_indices': train_indices,
            'val_indices': val_indices
        }
    
    def reconstruct_historical_data(self, output_path="data/historical/historical.csv"):
        """
        Reconstruit les données historiques en utilisant les indices sauvegardés.
        
        Args:
            output_path: Chemin de sortie pour le fichier CSV
        
        Returns:
            DataFrame contenant les données historiques
        """
        print("\n" + "="*60)
        print("RECONSTRUCTION DES DONNÉES HISTORIQUES")
        print("="*60)
        
        # Charger les données complètes
        df = self.load_data()
        
        # Charger les indices utilisés
        indices = self.load_used_indices()
        
        # Combiner les indices train et val
        all_used_indices = indices['train_indices'] + indices['val_indices']
        
        print(f"\n🔍 Extraction des données historiques...")
        print(f"  Indices à extraire: {len(all_used_indices)}")
        
        # Extraire les lignes correspondant aux indices
        historical_df = df.loc[all_used_indices].copy()
        
        print(f"  ✅ {len(historical_df)} lignes extraites")
        
        # Vérifier qu'on a bien récupéré toutes les lignes
        if len(historical_df) != len(all_used_indices):
            print(f"  ⚠️  Attention: {len(all_used_indices) - len(historical_df)} indices manquants")
        
        # Créer le répertoire de sortie si nécessaire
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Sauvegarder
        print(f"\n💾 Sauvegarde des données historiques...")
        historical_df.to_csv(output_path, index=False)
        print(f"  ✅ Fichier sauvegardé: {output_path}")
        
        # Afficher les statistiques
        print(f"\n📊 Statistiques des données historiques:")
        print(f"  Nombre total d'échantillons: {len(historical_df)}")
        print(f"  Nombre de classes: {historical_df['prdtypecode'].nunique()}")
        print(f"  Colonnes: {list(historical_df.columns)}")
        
        # Distribution par classe
        print(f"\n📈 Distribution par classe:")
        class_counts = historical_df['prdtypecode'].value_counts().sort_index()
        for class_label, count in class_counts.items():
            print(f"    Classe {class_label}: {count} échantillons")
        
        print("\n" + "="*60)
        print("✅ RECONSTRUCTION TERMINÉE")
        print("="*60)
        
        return historical_df


def main():
    """
    Fonction principale pour reconstruire les données historiques.
    """
    # Créer le reconstructeur
    reconstructor = HistoricalDataReconstructor()
    
    # Reconstruire les données historiques
    historical_df = reconstructor.reconstruct_historical_data()
    
    print(f"\n✅ Données historiques disponibles dans: data/historical/historical.csv")
    print(f"   Taille: {len(historical_df)} échantillons")


if __name__ == "__main__":
    main()
