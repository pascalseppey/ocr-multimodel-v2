# OCR Multi-Model V2 - Training with Gray Background Support

Système d'OCR multi-modèle optimisé pour reconnaître du texte sur documents scannés avec fonds grisés (typique lettres HMRC/Haynes).

## Architecture

**3 modèles CNN spécialisés en parallèle:**
- `model_lowercase_v2.pkl`: Minuscules (a-z) - 26 classes
- `model_uppercase_v2.pkl`: Majuscules (A-Z) - 26 classes
- `model_digits_v2.pkl`: Chiffres (0-9) - 10 classes

**Architecture réseau:** 1600 → 128 → (10 ou 26 classes)

## Innovation V2: Générateur de Données Réalistes

Le générateur V2 crée automatiquement **2 variants**:
- 50% fond normal: bg 245-255, texte 50-70 (contraste élevé)
- 50% fond grisé: bg 150-180, texte 70-100 (contraste faible - typique scans HMRC)

## Installation

```bash
pip install -r requirements.txt
```

## Entraînement

### Sur CPU (local)
```bash
# Lowercase (a-z) - 50 epochs
python3 train_lowercase_v2.py

# Uppercase (A-Z) - 50 epochs
python3 train_uppercase_v2.py

# Digits (0-9) - 50 epochs
python3 train_digits_v2.py
```

### Sur GPU (Google Colab avec A100)
```python
# Dans un notebook Colab
!git clone https://github.com/VOTRE_USERNAME/VOTRE_REPO.git
%cd VOTRE_REPO

# Installer dépendances
!pip install -r requirements.txt

# Entraîner les 3 modèles (parallèle)
!python3 train_lowercase_v2.py &
!python3 train_uppercase_v2.py &
!python3 train_digits_v2.py &
```

## Configuration Entraînement

- **Epochs:** 50
- **Batch size:** 32
- **Learning rate:** 0.01
- **Batches/epoch train:** 2000
- **Batches/epoch val:** 500
- **Total images/epoch:** 80,000 (64k train + 16k val)
- **Total images (50 epochs):** 4 millions par modèle

## Données d'Entraînement

**Génération synthétique à la volée:**
- Aucune donnée stockée sur disque (économie: ~23.86 GB)
- Génération en temps réel pendant l'entraînement
- Mémoire active: ~0.2 MB (1 batch)

**Augmentations appliquées:**
- Rotation aléatoire
- Distorsion élastique
- Bruit gaussien
- Flou variable
- Contraste automatique (2 modes)

## Utilisation Multi-Model OCR

```python
from fast_ocr_multimodel import MultiModelOCR

# Initialiser OCR avec les 3 modèles
ocr = MultiModelOCR(
    lowercase_model='model_lowercase_v2.pkl',
    uppercase_model='model_uppercase_v2.pkl',
    digits_model='model_digits_v2.pkl'
)

# Traiter un PDF
text, confidence, num_chars = ocr.process_pdf(
    'document.pdf',
    preprocessing=True,
    max_pages=None
)

print(f"Texte extrait: {text[:100]}...")
print(f"Confiance: {confidence:.1f}%")
print(f"Caractères: {num_chars}")
```

## Fichiers Principaux

### Entraînement
- `realistic_scan_generator_v2.py`: Générateur de données V2 (fond grisé)
- `train_lowercase_v2.py`: Entraînement minuscules (a-z)
- `train_uppercase_v2.py`: Entraînement majuscules (A-Z)
- `train_digits_v2.py`: Entraînement chiffres (0-9)

### Inférence
- `fast_ocr_multimodel.py`: OCR multi-modèle avec exécution parallèle
- `compare_v1_v2.py`: Comparaison V1 (sans fond grisé) vs V2

## Performance Attendue

Après 50 epochs:
- **Lowercase:** ~85-90% accuracy
- **Uppercase:** ~85-90% accuracy
- **Digits:** ~90-95% accuracy (moins de classes)

## Temps d'Entraînement Estimé

- **CPU (M1/M2):** ~2-3 heures par modèle
- **GPU A100:** ~15-30 minutes par modèle

## License

MIT
