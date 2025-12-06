# 🔄 DAG Retraining - Accumulation Progressive & Mode Retrain

Le DAG de réentraînement implémente l'**accumulation progressive** des données hebdomadaires et utilise le **mode retrain** pour optimiser l'utilisation des données.

---

## 📊 Accumulation Progressive des Données

### **Logique d'accumulation**

#### **Semaine 1**
```
S3: Ø (pas d'historique)
↓
Reconstruit S0 depuis used_indices.json (17,550 échantillons)
+ Ajoute S1 (nouvelles données)
= S0 + S1
↓
Upload S0+S1 vers S3:training/historical.csv
```

#### **Semaine 2**
```
S3: S0 + S1
↓
Télécharge S0+S1 depuis S3
+ Ajoute S2 (nouvelles données)
= S0 + S1 + S2
↓
Upload S0+S1+S2 vers S3:training/historical.csv
```

#### **Semaine N**
```
S3: S0 + S1 + ... + S(n-1)
↓
Télécharge depuis S3
+ Ajoute Sn
= S0 + S1 + ... + Sn
↓
Upload vers S3
```

---

## 📁 Structure S3

```
s3://mlops-dvc-s3store/
├── last-week/
│   ├── X_week.csv          # Nouvelles données (Sn)
│   └── Y_week.csv
│
├── simulated_weeks/
│   └── used_indices.json   # Indices S0 (première fois uniquement)
│
└── training/
    └── historical.csv      # S0 + S1 + ... + Sn (accumulé)
```

---

## 🔄 Workflow Complet

```
1. download_data
   ↓ Télécharge last-week/* + used_indices.json
   ↓ Vérifie et télécharge training/historical.csv si existe
   
2. reconstruct_historical
   ↓ Si S3 existe : utilise S3 (S0+S1+...+Sn)
   ↓ Sinon : reconstruit S0 depuis used_indices.json
   
3. concat_data
   ↓ historical + nouvelles données → combined_data.csv
   
4. train_model (MODE RETRAIN)
   ↓ Entraîne avec combined_data.csv
   ↓ Utilise tout le dataset disponible
   
5. compare_models
   ↓ Compare F1-score
   
6. version_with_dvc (si validé)
   ↓
7. git_commit
   ↓
8. update_historical
   ↓ Upload combined_data.csv → s3://training/historical.csv
   ✅ Devient la base pour semaine suivante
```

---

## 🎯 Mode Retrain - Split des Données

### **Principe**

#### **Validation : FIXE**
- ✅ **50 échantillons/classe** (constant)
- ✅ Total : 1,350 échantillons (50 × 27 classes)
- ✅ Permet une comparaison cohérente entre modèles

#### **Training : VARIABLE**
- **Mode initial** : 600 échantillons/classe (16,200 total)
- **Mode retrain** : Utilise tout le dataset disponible moins la validation

---

### **Calcul automatique (mode='retrain')**

```python
val_samples_per_class = 50  # TOUJOURS 50

if mode == 'retrain':
    min_samples_per_class = df['prdtypecode'].value_counts().min()
    samples_per_class = min_samples_per_class - val_samples_per_class
```

**Exemple** :
- Dataset combiné : 672 échantillons/classe (min)
- Validation : 50
- **Training : 672 - 50 = 622 échantillons/classe**

---

### **Évolution du dataset**

| Semaine | Historique S3 | Nouvelles | Combined | Train | Val |
|---------|---------------|-----------|----------|-------|-----|
| 1 | Ø | 100 | 17,650 | ~603×27 = 16,281 | 1,350 |
| 2 | 17,650 | 150 | 17,800 | ~609×27 = 16,443 | 1,350 |
| 3 | 17,800 | 120 | 17,920 | ~613×27 = 16,551 | 1,350 |
| 5 | 18,150 | 100 | 18,250 | ~622×27 = 16,794 | 1,350 |

---

## 💻 Implémentation

### **1. DAG Retraining**

```python
# Étape 3: Entraîner le modèle en mode retrain
train = BashOperator(
    task_id='train_model',
    bash_command=f'cd {PROJECT_DIR} && TRAIN_MODE=retrain make train-gpu',
    env={
        'PATH': '/usr/local/bin:/usr/bin:/bin',
        'TRAIN_MODE': 'retrain'  # Mode retrain pour split_train_test
    }
)
```

### **2. Pipeline Preprocess**

```python
def step_3_build_features_and_dump():
    # Lire le mode d'entraînement
    train_mode = os.environ.get("TRAIN_MODE", "initial")
    print(f"📊 Mode d'entraînement: {train_mode}")
    
    importer = DataImporter(filepath=PREPROC_DIR)
    df = importer.load_data()
    
    # Utiliser le mode approprié
    save_indices = (train_mode == 'initial')
    X_train, X_val, X_test, y_train, y_val, y_test = importer.split_train_test(
        df, 
        mode=train_mode,
        save_used_indices=save_indices
    )
```

### **3. Build Features**

```python
def split_train_test(self, df, samples_per_class=None, mode='initial', save_used_indices=True):
    val_samples_per_class = 50  # TOUJOURS 50
    
    # Calculer samples_per_class si non spécifié
    if samples_per_class is None:
        if mode == 'initial':
            samples_per_class = 600
        elif mode == 'retrain':
            min_samples_per_class = df['prdtypecode'].value_counts().min()
            samples_per_class = min_samples_per_class - val_samples_per_class
```

---

## ✅ Avantages

### **Accumulation Progressive**
1. ✅ **Pas de perte de données** : S1, S2, ... sont conservés
2. ✅ **Modèle renforcé** : Entraîné sur un dataset croissant
3. ✅ **Traçabilité** : Historique complet sur S3
4. ✅ **Flexible** : Reconstruction possible depuis S0 si besoin

### **Mode Retrain**
1. ✅ **Validation cohérente** : Toujours 50/classe pour comparer les modèles
2. ✅ **Training croissant** : Utilise toutes les nouvelles données
3. ✅ **Rétrocompatible** : Comportement par défaut inchangé
4. ✅ **Automatique** : Calcul intelligent du nombre d'échantillons

---

## 🔧 Fichiers Modifiés

- ✅ `dags/dag_retraining.py` : Passe TRAIN_MODE=retrain
- ✅ `pipelines/preprocess.py` : Lit TRAIN_MODE et l'utilise
- ✅ `src/features/build_features.py` : Support du mode retrain

---

**Date** : 2025-12-06  
**Version** : 2.0  
**Status** : ✅ Accumulation progressive + Mode retrain implémentés
