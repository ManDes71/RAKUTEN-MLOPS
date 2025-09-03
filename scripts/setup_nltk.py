#!/usr/bin/env python3
"""
Script pour installer et vérifier NLTK dans Docker
"""

import nltk
import os
import sys

def setup_nltk():
    """Télécharge et vérifie les packages NLTK"""
    
    # Créer le répertoire
    nltk_dir = '/usr/local/share/nltk_data'
    os.makedirs(nltk_dir, exist_ok=True)
    
    # Ajouter le chemin
    if nltk_dir not in nltk.data.path:
        nltk.data.path.insert(0, nltk_dir)
    
    # Packages à télécharger
    packages = ['wordnet', 'omw-1.4', 'stopwords', 'punkt']
    
    print(f"📁 NLTK data directory: {nltk_dir}")
    print(f"📦 Téléchargement de {len(packages)} packages...")
    
    # Téléchargement
    for package in packages:
        try:
            result = nltk.download(package, download_dir=nltk_dir, quiet=False)
            if result:
                print(f"✅ {package}: OK")
            else:
                print(f"❌ {package}: FAILED")
                return False
        except Exception as e:
            print(f"❌ {package}: ERROR - {e}")
            return False
    
    print("\n🔍 Vérification des packages...")
    
    # Vérification fonctionnelle
    try:
        from nltk.corpus import wordnet, stopwords
        from nltk.tokenize import word_tokenize
        
        # Test wordnet
        synsets = wordnet.synsets('dog')
        print(f"✅ WordNet: {len(synsets)} synsets")
        
        # Test stopwords
        stop_words = stopwords.words('english')
        print(f"✅ Stopwords: {len(stop_words)} mots")
        
        # Test tokenizer
        tokens = word_tokenize('Hello world')
        print(f"✅ Punkt: {tokens}")
        
        print("\n🎉 Configuration NLTK réussie!")
        return True
        
    except Exception as e:
        print(f"\n❌ Erreur de vérification: {e}")
        return False

if __name__ == "__main__":
    success = setup_nltk()
    sys.exit(0 if success else 1)
