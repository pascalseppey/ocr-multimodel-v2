#!/usr/bin/env python3
"""
Entraînement modèle SPECIAL CHARACTERS avec générateur V2 (fond grisé)
Caractères: . , ; : ! ? ' " - ( ) / & £ $ % @ #
"""

import numpy as np
import pickle
from tqdm import tqdm
from realistic_scan_generator_v2 import RealisticScanGeneratorV2

# Configuration
IMG_SIZE = 40
BATCH_SIZE = 32
NUM_EPOCHS = 50  # Assez d'epochs pour être performant
LEARNING_RATE = 0.01
NUM_CLASSES = 18  # 18 caractères spéciaux

# Données massives
BATCHES_PER_EPOCH_TRAIN = 2000
BATCHES_PER_EPOCH_VAL = 500

class SimpleCNN:
    """CNN simple en NumPy"""

    def __init__(self, learning_rate=0.01, num_classes=18):
        self.lr = learning_rate
        self.params = {}
        self.num_classes = num_classes

        # Architecture: 1600 → 128 → 18
        self.params['W1'] = np.random.randn(128, 1600) * 0.01
        self.params['b1'] = np.zeros((128, 1))
        self.params['W2'] = np.random.randn(num_classes, 128) * 0.01
        self.params['b2'] = np.zeros((num_classes, 1))

        self.cache = {}

    def forward(self, X):
        """Forward pass"""
        batch_size = X.shape[0]
        X_flat = X.reshape(batch_size, -1).T  # (1600, batch_size)

        # Hidden layer
        Z1 = self.params['W1'] @ X_flat + self.params['b1']
        A1 = np.maximum(0, Z1)  # ReLU

        # Output layer
        Z2 = self.params['W2'] @ A1 + self.params['b2']

        # Softmax
        exp_Z2 = np.exp(Z2 - np.max(Z2, axis=0, keepdims=True))
        A2 = exp_Z2 / np.sum(exp_Z2, axis=0, keepdims=True)

        self.cache = {'X': X_flat, 'Z1': Z1, 'A1': A1, 'Z2': Z2, 'A2': A2}
        return A2

    def compute_loss(self, Y_pred, Y_true):
        """Cross-entropy loss"""
        m = Y_true.shape[0]
        Y_one_hot = np.zeros((self.num_classes, m))
        Y_one_hot[Y_true, np.arange(m)] = 1

        loss = -np.sum(Y_one_hot * np.log(Y_pred + 1e-8)) / m
        return loss

    def compute_accuracy(self, Y_pred, Y_true):
        """Accuracy"""
        predictions = np.argmax(Y_pred, axis=0)
        return np.mean(predictions == Y_true) * 100

    def train_step(self, X, Y):
        """Training step avec backprop"""
        m = X.shape[0]

        # Forward
        Y_pred = self.forward(X)
        loss = self.compute_loss(Y_pred, Y)
        acc = self.compute_accuracy(Y_pred, Y)

        # Backward
        Y_one_hot = np.zeros((self.num_classes, m))
        Y_one_hot[Y, np.arange(m)] = 1

        dZ2 = Y_pred - Y_one_hot
        dW2 = (1/m) * (dZ2 @ self.cache['A1'].T)
        db2 = (1/m) * np.sum(dZ2, axis=1, keepdims=True)

        dA1 = self.params['W2'].T @ dZ2
        dZ1 = dA1 * (self.cache['Z1'] > 0)
        dW1 = (1/m) * (dZ1 @ self.cache['X'].T)
        db1 = (1/m) * np.sum(dZ1, axis=1, keepdims=True)

        # Update
        self.params['W2'] -= self.lr * dW2
        self.params['b2'] -= self.lr * db2
        self.params['W1'] -= self.lr * dW1
        self.params['b1'] -= self.lr * db1

        return loss, acc


def train_special_v2():
    """Entraînement modèle SPECIAL avec générateur V2"""

    print("="*70)
    print("🚀 ENTRAÎNEMENT SPECIAL CHARACTERS - GÉNÉRATEUR V2")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  • Architecture: 1600 → 128 → 18")
    print(f"  • Epochs: {NUM_EPOCHS}")
    print(f"  • Batch size: {BATCH_SIZE}")
    print(f"  • Learning rate: {LEARNING_RATE}")
    print(f"  • Batches/epoch (train): {BATCHES_PER_EPOCH_TRAIN}")
    print(f"  • Batches/epoch (val): {BATCHES_PER_EPOCH_VAL}")
    print(f"  • Total images/epoch: {BATCHES_PER_EPOCH_TRAIN * BATCH_SIZE:,} train + {BATCHES_PER_EPOCH_VAL * BATCH_SIZE:,} val")
    print(f"\n  🆕 GÉNÉRATEUR V2 - DOUBLE VARIANTS:")
    print(f"      → 50% fond normal (bg 245-255, text 50-70)")
    print(f"      → 50% fond grisé (bg 150-180, text 70-100) [TYPIQUE HAYNES/HMRC]")
    print()

    # Caractères SPÉCIAUX (18 caractères)
    characters = list('.,:;!?\'"()-/&£$%@#')
    print(f"  📝 Caractères spéciaux ({len(characters)}): {' '.join(characters)}")
    print()

    # Nouveau modèle
    model = SimpleCNN(learning_rate=LEARNING_RATE, num_classes=NUM_CLASSES)
    print("ℹ️  Nouveau modèle SPECIAL initialisé")
    print()

    # Historique
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
    }

    best_val_acc = 0
    current_difficulty = 1  # Commence avec difficulté moyenne

    # Entraînement
    for epoch in range(NUM_EPOCHS):
        # Créer générateur V2 avec fond grisé
        train_gen = RealisticScanGeneratorV2(img_size=IMG_SIZE, difficulty=current_difficulty)
        val_gen = RealisticScanGeneratorV2(img_size=IMG_SIZE, difficulty=current_difficulty)

        # Training
        train_losses = []
        train_accs = []

        pbar = tqdm(range(BATCHES_PER_EPOCH_TRAIN),
                   desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Special-Diff{current_difficulty}]")

        for batch_idx in pbar:
            X_batch, Y_batch = train_gen.generate_batch(characters, BATCH_SIZE)
            loss, acc = model.train_step(X_batch, Y_batch)
            train_losses.append(loss)
            train_accs.append(acc)

            # Update progress bar every 50 batches
            if batch_idx % 50 == 0:
                pbar.set_postfix({
                    'loss': f'{np.mean(train_losses[-50:]):.4f}',
                    'acc': f'{np.mean(train_accs[-50:]):.1f}%'
                })

        avg_train_loss = np.mean(train_losses)
        avg_train_acc = np.mean(train_accs)

        # Validation
        val_losses = []
        val_accs = []

        print(f"  Validation en cours...")
        for _ in range(BATCHES_PER_EPOCH_VAL):
            X_val, Y_val = val_gen.generate_batch(characters, BATCH_SIZE)
            Y_pred = model.forward(X_val)
            val_loss = model.compute_loss(Y_pred, Y_val)
            val_acc = model.compute_accuracy(Y_pred, Y_val)
            val_losses.append(val_loss)
            val_accs.append(val_acc)

        avg_val_loss = np.mean(val_losses)
        avg_val_acc = np.mean(val_accs)

        # Sauvegarder historique
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)

        # Affichage
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS} [Special - Difficulté {current_difficulty}]")
        print(f"  Train - Loss: {avg_train_loss:.4f}, Acc: {avg_train_acc:.2f}%")
        print(f"  Val   - Loss: {avg_val_loss:.4f}, Acc: {avg_val_acc:.2f}%")

        # Sauvegarder meilleur modèle
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            with open('model_special_v2.pkl', 'wb') as f:
                pickle.dump(model.params, f)
            print(f"  ✅ Meilleur modèle SPECIAL sauvegardé! (val_acc: {best_val_acc:.2f}%)")

        print()

        # Sauvegarder checkpoint régulier
        with open('model_special_v2_latest.pkl', 'wb') as f:
            pickle.dump(model.params, f)

        # Augmenter difficulté si performant
        if avg_val_acc > 85 and current_difficulty < 2:
            current_difficulty = 2
            print(f"  📈 Augmentation difficulté → Niveau {current_difficulty}")

    print("="*70)
    print("✅ ENTRAÎNEMENT SPECIAL TERMINÉ")
    print("="*70)
    print(f"Meilleure accuracy: {best_val_acc:.2f}%")
    print(f"Modèle sauvegardé: model_special_v2.pkl")
    print(f"Dernière version: model_special_v2_latest.pkl")
    print(f"Total images traitées: {NUM_EPOCHS * BATCHES_PER_EPOCH_TRAIN * BATCH_SIZE:,}")
    print("="*70)

    return history


if __name__ == "__main__":
    train_special_v2()
