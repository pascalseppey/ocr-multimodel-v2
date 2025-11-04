#!/usr/bin/env python3
"""
Générateur V2: Ajoute variants avec fond grisé (comme scans réels Haynes/HMRC)
Double les données en générant 50% avec fond gris + texte plus clair
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import random

class RealisticScanGeneratorV2:
    """Version 2: Génère aussi des variants avec fond grisé typique des scans"""

    def __init__(self, img_size=40, difficulty=0):
        self.img_size = img_size
        self.difficulty = difficulty

        # Polices disponibles (macOS)
        self.fonts = [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Times.ttc",
            "/System/Library/Fonts/Courier.dfont",
            "/System/Library/Fonts/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Verdana.ttf",
            "/System/Library/Fonts/Supplemental/Georgia.ttf",
            "/System/Library/Fonts/Supplemental/Tahoma.ttf",
        ]

    def apply_print_edge_artifact(self, img):
        """Simule l'effet d'impression/scan: bords plus marqués"""
        img_array = np.array(img).astype(np.float32)
        h, w = img_array.shape

        # Calculer gradients pour détecter bords
        grad_x = np.zeros_like(img_array)
        grad_y = np.zeros_like(img_array)
        grad_x[:, 1:] = np.abs(np.diff(img_array, axis=1))
        grad_y[1:, :] = np.abs(np.diff(img_array, axis=0))
        gradient_magnitude = grad_x + grad_y

        # Exacerber les bords
        edge_strength = 0.2 + (self.difficulty * 0.15)
        edge_mask = gradient_magnitude > 30
        img_array[edge_mask] = img_array[edge_mask] * (1 - edge_strength)

        # Dilater légèrement les zones noires (étalement d'encre)
        if random.random() < 0.4:
            binary = (img_array < 200).astype(np.uint8)
            dilated = binary.copy()
            for i in range(1, h-1):
                for j in range(1, w-1):
                    if binary[i, j] == 1 and random.random() < 0.3:
                        dilated[i-1:i+2, j-1:j+2] = np.maximum(
                            dilated[i-1:i+2, j-1:j+2],
                            binary[i-1:i+2, j-1:j+2]
                        )
            img_array = np.where(dilated, img_array * 0.7, img_array)

        return Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8))

    def apply_uneven_tone(self, img):
        """Simule les variations de teinte"""
        img_array = np.array(img).astype(np.float32)
        h, w = img_array.shape

        # Vagues sinusoïdales
        freq_x = random.uniform(0.5, 2.0)
        freq_y = random.uniform(0.5, 2.0)
        x = np.linspace(0, 2*np.pi*freq_x, w)
        y = np.linspace(0, 2*np.pi*freq_y, h)
        X, Y = np.meshgrid(x, y)

        tone_variation = np.sin(X) * 0.5 + np.cos(Y) * 0.5
        tone_variation += np.sin(X*1.5 + Y*1.3) * 0.3
        tone_variation = tone_variation / np.max(np.abs(tone_variation))

        variation_strength = 5 + (self.difficulty * 5)

        # Appliquer variation plus forte sur le fond
        img_array += tone_variation * (variation_strength * 0.3)

        # Variation plus forte sur le texte
        text_mask = img_array < 200
        img_array[text_mask] += tone_variation[text_mask] * variation_strength

        return Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8))

    def apply_aspect_ratio_stretch(self, img):
        """Étirement des proportions"""
        if random.random() < 0.3:
            stretch_x = random.uniform(0.85, 1.15)
            stretch_y = random.uniform(0.85, 1.15)

            new_w = int(self.img_size * stretch_x)
            new_h = int(self.img_size * stretch_y)

            img_stretched = img.resize((new_w, new_h), Image.LANCZOS)

            result = Image.new('L', (self.img_size, self.img_size), color=255)
            paste_x = (self.img_size - new_w) // 2
            paste_y = (self.img_size - new_h) // 2
            result.paste(img_stretched, (paste_x, paste_y))

            return result

        return img

    def apply_blur_realistic(self, img):
        """Flou réaliste selon difficulté"""
        if self.difficulty == 0:
            blur_radius = random.uniform(0, 0.3)
        elif self.difficulty == 1:
            blur_radius = random.uniform(0.2, 0.8)
        elif self.difficulty == 2:
            blur_radius = random.uniform(0.5, 1.2)
        else:
            blur_radius = random.uniform(0.8, 1.8)

        if blur_radius > 0.1:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

        return img

    def apply_rotation_skew(self, img):
        """Rotation (document pas droit)"""
        if self.difficulty == 0:
            angle = random.uniform(-2, 2)
        elif self.difficulty == 1:
            angle = random.uniform(-5, 5)
        elif self.difficulty == 2:
            angle = random.uniform(-8, 8)
        else:
            angle = random.uniform(-12, 12)

        return img.rotate(angle, fillcolor=255, expand=False, resample=Image.BICUBIC)

    def apply_noise_realistic(self, img):
        """Bruit réaliste (scanner + poussière)"""
        img_array = np.array(img).astype(np.float32)

        # Bruit gaussien
        noise_strength = 2 + (self.difficulty * 3)
        gaussian_noise = np.random.normal(0, noise_strength, img_array.shape)
        img_array += gaussian_noise

        # Salt & pepper (poussière)
        if random.random() < 0.3:
            salt_pepper_ratio = 0.001 + (self.difficulty * 0.001)
            num_pixels = int(salt_pepper_ratio * img_array.size)

            # Salt (pixels blancs)
            coords = [np.random.randint(0, i, num_pixels) for i in img_array.shape]
            img_array[coords[0], coords[1]] = 255

            # Pepper (pixels noirs)
            coords = [np.random.randint(0, i, num_pixels) for i in img_array.shape]
            img_array[coords[0], coords[1]] = 0

        return Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8))

    def apply_contrast_adjustment(self, img, use_gray_background=False):
        """
        Ajuste contraste pour simuler scan

        Si use_gray_background=True: Simule scans comme Haynes/HMRC
        - Fond grisé (150-180 au lieu de 245-255)
        - Texte plus clair (70-100 au lieu de 50-70)
        - Contraste réduit mais réaliste
        """
        img_array = np.array(img).astype(np.float32)

        # Analyser noir et blanc actuels
        text_pixels = img_array[img_array < 150]
        background_pixels = img_array[img_array > 200]

        if len(text_pixels) > 0 and len(background_pixels) > 0:
            current_black = np.mean(text_pixels)
            current_white = np.mean(background_pixels)
            current_contrast = current_white - current_black

            if use_gray_background:
                # VARIANT FOND GRISÉ (typique Haynes/HMRC)
                target_black = random.uniform(70, 100)    # Texte plus clair
                target_white = random.uniform(150, 180)   # Fond grisé
                # Contraste résultant: ~50-110 (faible, typique scan réel)
            else:
                # VARIANT NORMAL (bon contraste)
                target_black = random.uniform(50, 70)     # Noir pas complètement noir
                target_white = random.uniform(245, 255)   # Blanc cassé
                # Contraste résultant: ~175-205 (bon)

            target_contrast = target_white - target_black

            # Ajuster linéairement
            if current_contrast > 0:
                scale = target_contrast / current_contrast
                img_array = (img_array - current_black) * scale + target_black

        return Image.fromarray(np.clip(img_array, 0, 255).astype(np.uint8))

    def generate_character(self, char, force_gray_background=None):
        """
        Génère un caractère avec tous les artefacts réalistes

        force_gray_background:
        - None: décide aléatoirement (50% normal, 50% fond gris)
        - True: force fond gris
        - False: force fond normal
        """
        # Décider du variant (50/50 par défaut)
        if force_gray_background is None:
            use_gray_bg = random.random() < 0.5
        else:
            use_gray_bg = force_gray_background

        # 1. Créer image de base avec caractère
        img = Image.new('L', (self.img_size, self.img_size), color=255)
        draw = ImageDraw.Draw(img)

        # Taille de police variable
        if self.difficulty == 0:
            font_size = random.randint(24, 30)
        elif self.difficulty == 1:
            font_size = random.randint(20, 32)
        elif self.difficulty == 2:
            font_size = random.randint(16, 34)
        else:
            font_size = random.randint(14, 36)

        # Charger font
        font_path = random.choice(self.fonts)
        font = None
        try:
            font = ImageFont.truetype(font_path, font_size)
        except:
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
            except:
                font = ImageFont.load_default()

        # Position avec offset léger
        offset_x = random.randint(-3, 3)
        offset_y = random.randint(-3, 3)

        bbox = draw.textbbox((0, 0), char, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        x = (self.img_size - text_width) // 2 + offset_x
        y = (self.img_size - text_height) // 2 + offset_y

        draw.text((x, y), char, fill=0, font=font)

        # 2. Appliquer artefacts dans l'ordre réaliste
        img = self.apply_aspect_ratio_stretch(img)
        img = self.apply_rotation_skew(img)
        img = self.apply_print_edge_artifact(img)
        img = self.apply_uneven_tone(img)
        img = self.apply_blur_realistic(img)

        # 3. Ajuster contraste (AVEC OU SANS FOND GRIS)
        img = self.apply_contrast_adjustment(img, use_gray_background=use_gray_bg)

        img = self.apply_noise_realistic(img)

        return img

    def generate_batch(self, characters, batch_size):
        """
        Génère un batch de caractères
        Automatiquement 50% avec fond normal, 50% avec fond grisé
        """
        X = np.zeros((batch_size, self.img_size, self.img_size), dtype=np.float32)
        Y = np.zeros(batch_size, dtype=np.int32)

        for i in range(batch_size):
            # Choisir caractère aléatoire
            char_idx = random.randint(0, len(characters) - 1)
            char = characters[char_idx]

            # Générer (50% normal, 50% fond gris automatiquement)
            img = self.generate_character(char, force_gray_background=None)

            # Convertir en array normalisé
            img_array = np.array(img).astype(np.float32) / 255.0

            X[i] = img_array
            Y[i] = char_idx

        return X, Y


if __name__ == "__main__":
    # Test rapide
    import string

    print("="*70)
    print("TEST Générateur V2 - Variants avec fond grisé")
    print("="*70)

    gen = RealisticScanGeneratorV2(img_size=40, difficulty=1)

    # Test: générer 10 'a' avec fond normal et 10 'a' avec fond gris
    print("\nGénération de 20 caractères 'a':")
    print("  - 10 avec fond normal (blanc)")
    print("  - 10 avec fond grisé (typique Haynes/HMRC)")

    for i in range(20):
        use_gray = i >= 10
        img = gen.generate_character('a', force_gray_background=use_gray)

        # Analyser
        img_array = np.array(img)
        text_pixels = img_array[img_array < 150]
        bg_pixels = img_array[img_array > 150]

        if len(text_pixels) > 0 and len(bg_pixels) > 0:
            avg_text = np.mean(text_pixels)
            avg_bg = np.mean(bg_pixels)
            contrast = avg_bg - avg_text

            variant = "FOND GRISÉ" if use_gray else "FOND NORMAL"
            print(f"  #{i+1:2d} [{variant:11s}] - Texte: {avg_text:5.1f}, Fond: {avg_bg:5.1f}, Contraste: {contrast:5.1f}")

    print("\n✅ Test terminé")
    print("   Le générateur V2 produit automatiquement 50% de chaque variant")
