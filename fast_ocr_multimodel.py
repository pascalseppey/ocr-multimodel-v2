#!/usr/bin/env python3
"""
OCR Multi-Modèle Ultra Rapide
Utilise 4 modèles spécialisés en parallèle: a-z, A-Z, 0-9, caractères spéciaux
"""

import pickle
import numpy as np
from PIL import Image, ImageEnhance
import sys
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

try:
    import fitz  # PyMuPDF
except ImportError:
    print("❌ PyMuPDF requis: pip install pymupdf")
    sys.exit(1)


class SimpleCNN:
    """CNN simple en NumPy"""

    def __init__(self, num_classes):
        self.params = {}
        self.num_classes = num_classes

    def forward(self, X):
        """Forward pass"""
        Z1 = self.params['W1'].dot(X) + self.params['b1']
        A1 = np.maximum(0, Z1)
        Z2 = self.params['W2'].dot(A1) + self.params['b2']
        exp_scores = np.exp(Z2 - np.max(Z2, axis=0, keepdims=True))
        A2 = exp_scores / np.sum(exp_scores, axis=0, keepdims=True)
        return A2


class MultiModelOCR:
    """OCR avec 4 modèles spécialisés en parallèle"""

    def __init__(self,
                 lowercase_model='model_lowercase_v2.pkl',
                 uppercase_model='model_uppercase_v2.pkl',
                 digits_model='model_digits_v2.pkl',
                 special_model='model_special_v2.pkl'):

        print("="*70)
        print("🚀 CHARGEMENT OCR MULTI-MODÈLE")
        print("="*70)

        # Initialiser modèles
        self.models = {}
        self.chars = {}

        # Lowercase (a-z)
        if os.path.exists(lowercase_model):
            model = SimpleCNN(num_classes=26)
            with open(lowercase_model, 'rb') as f:
                model.params = pickle.load(f)
            self.models['lowercase'] = model
            self.chars['lowercase'] = list('abcdefghijklmnopqrstuvwxyz')
            print(f"✅ Modèle minuscules chargé: {lowercase_model}")
        else:
            print(f"⚠️  Modèle minuscules manquant: {lowercase_model}")

        # Uppercase (A-Z)
        if os.path.exists(uppercase_model):
            model = SimpleCNN(num_classes=26)
            with open(uppercase_model, 'rb') as f:
                model.params = pickle.load(f)
            self.models['uppercase'] = model
            self.chars['uppercase'] = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
            print(f"✅ Modèle majuscules chargé: {uppercase_model}")
        else:
            print(f"⚠️  Modèle majuscules manquant: {uppercase_model}")

        # Digits (0-9)
        if os.path.exists(digits_model):
            model = SimpleCNN(num_classes=10)
            with open(digits_model, 'rb') as f:
                model.params = pickle.load(f)
            self.models['digits'] = model
            self.chars['digits'] = list('0123456789')
            print(f"✅ Modèle chiffres chargé: {digits_model}")
        else:
            print(f"⚠️  Modèle chiffres manquant: {digits_model}")

        # Special characters (18 caractères: .,:;!?'"()-/&£$%@#)
        if os.path.exists(special_model):
            model = SimpleCNN(num_classes=18)
            with open(special_model, 'rb') as f:
                model.params = pickle.load(f)
            self.models['special'] = model
            self.chars['special'] = list('.,:;!?\'"()-/&£$%@#')
            print(f"✅ Modèle caractères spéciaux chargé: {special_model}")
        else:
            print(f"⚠️  Modèle caractères spéciaux manquant: {special_model}")

        if not self.models:
            print("❌ Aucun modèle chargé!")
            sys.exit(1)

        print(f"\n📊 Total: {len(self.models)} modèles actifs")
        print("="*70)
        print()

    def preprocess_image(self, img):
        """Prétraitement d'une image de caractère"""
        if img.mode != 'L':
            img = img.convert('L')
        img = img.resize((40, 40), Image.LANCZOS)
        img_array = np.array(img).astype(np.float32) / 255.0
        img_flat = img_array.flatten().reshape(-1, 1)
        return img_flat

    def predict_character_parallel(self, img):
        """
        Prédit un caractère avec tous les modèles en parallèle
        Retourne le meilleur résultat basé sur la confiance
        """
        img_vector = self.preprocess_image(img)

        def predict_with_model(model_name):
            model = self.models[model_name]
            probs = model.forward(img_vector)
            idx = np.argmax(probs)
            conf = probs[idx, 0]
            char = self.chars[model_name][idx]
            return (char, conf, model_name)

        # Exécuter tous les modèles en parallèle
        with ThreadPoolExecutor(max_workers=len(self.models)) as executor:
            futures = {executor.submit(predict_with_model, name): name
                      for name in self.models.keys()}

            results = []
            for future in as_completed(futures):
                results.append(future.result())

        # Sélectionner le meilleur résultat
        best_result = max(results, key=lambda x: x[1])
        return best_result[0], best_result[1]

    def extract_character_regions(self, img, threshold=200):
        """Extraction des régions de caractères par flood fill"""
        if img.mode != 'L':
            img_gray = img.convert('L')
        else:
            img_gray = img

        img_array = np.array(img_gray)
        binary = (img_array < threshold).astype(np.uint8)

        regions = []
        visited = np.zeros_like(binary)
        h, w = binary.shape

        def flood_fill(start_y, start_x):
            stack = [(start_y, start_x)]
            points = []

            while stack:
                y, x = stack.pop()
                if y < 0 or y >= h or x < 0 or x >= w:
                    continue
                if visited[y, x] or binary[y, x] == 0:
                    continue

                visited[y, x] = 1
                points.append((x, y))

                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        if dy == 0 and dx == 0:
                            continue
                        stack.append((y + dy, x + dx))

            return points

        for y in range(h):
            for x in range(w):
                if binary[y, x] and not visited[y, x]:
                    points = flood_fill(y, x)

                    if len(points) > 0:
                        xs = [p[0] for p in points]
                        ys = [p[1] for p in points]

                        x_min, x_max = min(xs), max(xs)
                        y_min, y_max = min(ys), max(ys)

                        width = x_max - x_min + 1
                        height = y_max - y_min + 1

                        if 8 <= width <= 200 and 10 <= height <= 200:
                            regions.append((x_min, y_min, width, height))

        regions.sort(key=lambda r: (r[1] // 40, r[0]))
        return regions

    def process_image(self, img, max_chars=500, preprocessing=True):
        """
        Traite une image complète avec preprocessing optionnel
        Retourne texte, confiance moyenne, nombre de caractères
        """
        # Preprocessing si demandé
        if preprocessing:
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.5)
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(1.1)

        # Extraire régions
        regions = self.extract_character_regions(img)

        if len(regions) == 0:
            return "", 0, 0

        regions = regions[:max_chars]

        # Traiter batch par batch (pour optimisation future)
        recognized_text = []
        confidences = []

        for x, y, w, h in regions:
            char_img = img.crop((x, y, x + w, y + h))
            char, conf = self.predict_character_parallel(char_img)
            recognized_text.append(char)
            confidences.append(conf)

        text = ''.join(recognized_text)
        avg_conf = np.mean(confidences) * 100 if confidences else 0

        return text, avg_conf, len(regions)

    def process_pdf_page(self, page, preprocessing=True, max_chars=500):
        """Traite une page PDF"""
        # Convertir en image haute résolution
        mat = fitz.Matrix(200/72, 200/72)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        # Redimensionner si trop large
        max_width = 1600
        if img.width > max_width:
            ratio = max_width / img.width
            new_size = (max_width, int(img.height * ratio))
            img = img.resize(new_size, Image.LANCZOS)

        return self.process_image(img, max_chars=max_chars, preprocessing=preprocessing)

    def process_pdf(self, pdf_path, preprocessing=True, max_pages=None):
        """
        Traite un PDF entier avec multi-processing des pages
        """
        print(f"📄 Traitement: {os.path.basename(pdf_path)}")

        doc = fitz.open(pdf_path)
        num_pages = min(len(doc), max_pages) if max_pages else len(doc)

        start_time = time.time()
        all_text = []
        total_chars = 0
        all_confidences = []

        for page_num in range(num_pages):
            page = doc[page_num]
            text, conf, num_chars = self.process_pdf_page(page, preprocessing=preprocessing)

            all_text.append(text)
            total_chars += num_chars
            if conf > 0:
                all_confidences.append(conf)

            print(f"  Page {page_num+1}/{num_pages}: {num_chars} chars, confiance {conf:.1f}%")

        doc.close()
        elapsed = time.time() - start_time

        avg_conf = np.mean(all_confidences) if all_confidences else 0

        print(f"\n✅ Terminé en {elapsed:.2f}s")
        print(f"   Total caractères: {total_chars}")
        print(f"   Confiance moyenne: {avg_conf:.1f}%")
        print(f"   Vitesse: {num_pages/elapsed:.1f} pages/sec")

        return '\n'.join(all_text), avg_conf, total_chars


def main():
    """Test du système multi-modèle"""

    # Initialiser OCR
    ocr = MultiModelOCR(
        lowercase_model='model_lowercase_v2.pkl',
        uppercase_model='model_uppercase_v2.pkl',
        digits_model='model_digits_v2.pkl',
        special_model='model_special_v2.pkl'
    )

    # PDFs de test
    test_pdfs = [
        '/Users/pascalseppey/Documents/PDF_BUNDLE_CREATOR_FROM_LAYOUR_v01/sources/Haynes letter 2023.pdf',
        '/Users/pascalseppey/Documents/PDF_BUNDLE_CREATOR_FROM_LAYOUR_v01/sources/Universal Credit Notice -.pdf',
        '/Users/pascalseppey/Documents/PDF_BUNDLE_CREATOR_FROM_LAYOUR_v01/sources/HMRC Penalties Refund-Medical .pdf'
    ]

    print("="*70)
    print("🧪 TEST SUR PDFs RÉELS")
    print("="*70)
    print()

    for pdf_path in test_pdfs:
        if not os.path.exists(pdf_path):
            continue

        text, conf, num_chars = ocr.process_pdf(
            pdf_path,
            preprocessing=True,
            max_pages=1
        )

        print(f"\n📝 Extrait (100 premiers caractères):")
        print(f"   {text[:100]}")
        print()
        print("-"*70)
        print()


if __name__ == "__main__":
    main()
