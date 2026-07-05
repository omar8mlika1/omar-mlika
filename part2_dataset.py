"""
=============================================================================
PARTIE 2 — DATASET MULTI-PLANTES (générique)
=============================================================================
Objectif : Construire les DataLoaders PyTorch à partir d'un dataset organisé
           en un dossier par classe (n'importe quelle(s) plante(s)) :

    dataset/
      Tomato___Late_blight/
      Tomato___healthy/
      Potato___Early_blight/
      Pepper___Bacterial_spot/
      Apple___Scab/
      Olive___Peacock_spot/
      Olive___healthy/
      Onion___Purple_blotch/
      Onion___healthy/
      ...

Fonction principale : create_dataloaders(data_dir, batch_size, num_workers,
                                          use_weighted_sampler, pin_memory)
  → retourne (loaders, metadata) attendus par part3 (train()) :
      loaders  = {"train": DataLoader, "val": DataLoader, "test": DataLoader}
      metadata = {"classes": [...], "class_to_idx": {...},
                  "class_weights": tensor, "num_classes": int}

Le nombre de classes est détecté AUTOMATIQUEMENT depuis les sous-dossiers
présents dans data_dir — aucune modification de code nécessaire en
changeant de plante(s) ou en ajoutant des maladies.
=============================================================================
"""

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image

logger = logging.getLogger(__name__)

IMG_SIZE   = 224          # 224 pour limiter la VRAM (RTX 3050 4GB) ; monter à 380 si GPU plus gros
IMG_EXTS   = (".jpg", ".jpeg", ".png")
VAL_SPLIT  = 0.15
TEST_SPLIT = 0.15
SEED       = 42


# =============================================================================
# TRANSFORMATIONS
# =============================================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def build_transforms(img_size: int = IMG_SIZE):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


# =============================================================================
# DECOUVERTE DES CLASSES + CHARGEMENT DES CHEMINS D'IMAGES
# =============================================================================

def discover_classes(data_dir: str) -> list:
    """Sous-dossiers de data_dir contenant au moins une image → liste triée."""
    root = Path(data_dir)
    classes = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and any(p.suffix.lower() in IMG_EXTS for p in d.glob("*")):
            classes.append(d.name)
    return classes


def build_samples(data_dir: str, classes: list) -> list:
    """Retourne une liste de tuples (path_str, label_idx)."""
    root = Path(data_dir)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    samples = []
    for cls in classes:
        cls_dir = root / cls
        imgs = [p for p in cls_dir.glob("*") if p.suffix.lower() in IMG_EXTS]
        logger.info(f"  {cls:<45} → {len(imgs)} images")
        for p in imgs:
            samples.append((str(p), class_to_idx[cls]))
    return samples


def stratified_split(samples: list, num_classes: int,
                      val_split: float = VAL_SPLIT, test_split: float = TEST_SPLIT,
                      seed: int = SEED):
    """
    Split train/val/test STRATIFIÉ (même proportion de chaque classe dans
    chaque split), pour éviter qu'une classe rare ne se retrouve absente
    d'un split.
    """
    rng = np.random.default_rng(seed)
    by_class = {i: [] for i in range(num_classes)}
    for path, label in samples:
        by_class[label].append((path, label))

    train, val, test = [], [], []
    for label, items in by_class.items():
        items = items.copy()
        rng.shuffle(items)
        n = len(items)
        n_val  = max(1, int(n * val_split))  if n > 2 else 0
        n_test = max(1, int(n * test_split)) if n > 2 else 0
        val.extend(items[:n_val])
        test.extend(items[n_val:n_val + n_test])
        train.extend(items[n_val + n_test:])

    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test


# =============================================================================
# DATASET
# =============================================================================

class PlantDiseaseDataset(Dataset):
    """Dataset générique : liste de (chemin_image, label) + transform."""
    def __init__(self, samples: list, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            logger.warning(f"Image illisible ({path}) : {e} — remplacée par une image noire")
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE))
        if self.transform:
            img = self.transform(img)
        return img, label


# =============================================================================
# POIDS DE CLASSE (pour compenser le déséquilibre entre plantes/maladies)
# =============================================================================

def compute_class_weights(train_samples: list, num_classes: int) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.float64)
    for _, label in train_samples:
        counts[label] += 1
    counts = np.clip(counts, 1, None)  # évite division par zéro
    total = counts.sum()
    weights = total / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


# =============================================================================
# FONCTION PRINCIPALE — create_dataloaders
# =============================================================================

def create_dataloaders(data_dir: str,
                       batch_size: int = 32,
                       num_workers: int = 0,
                       use_weighted_sampler: bool = True,
                       pin_memory: bool = False,
                       img_size: int = IMG_SIZE,
                       save_classes_to: str = None) -> tuple:
    """
    Construit les DataLoaders train/val/test à partir de data_dir.

    Structure attendue : data_dir/NomClasse/*.jpg (n'importe quelles classes,
    n'importe quelles plantes — détection 100% automatique).

    Retourne
    --------
    loaders  : dict {"train": DataLoader, "val": DataLoader, "test": DataLoader}
    metadata : dict {"classes": list, "class_to_idx": dict,
                     "class_weights": torch.Tensor, "num_classes": int}
    """
    classes = discover_classes(data_dir)
    if not classes:
        raise ValueError(
            f"Aucune classe détectée dans {data_dir} — vérifie qu'il y a des "
            f"sous-dossiers contenant des .jpg/.jpeg/.png"
        )
    class_to_idx = {c: i for i, c in enumerate(classes)}
    num_classes = len(classes)

    logger.info(f"[DATASET] {num_classes} classes détectées dans {data_dir} :")
    samples = build_samples(data_dir, classes)

    if len(samples) == 0:
        raise ValueError(f"Aucune image trouvée dans {data_dir}")

    train_samples, val_samples, test_samples = stratified_split(samples, num_classes)
    logger.info(f"[DATASET] Split → train={len(train_samples)} "
                f"val={len(val_samples)} test={len(test_samples)}")

    train_tf, eval_tf = build_transforms(img_size)

    train_ds = PlantDiseaseDataset(train_samples, transform=train_tf)
    val_ds   = PlantDiseaseDataset(val_samples,   transform=eval_tf)
    test_ds  = PlantDiseaseDataset(test_samples,  transform=eval_tf)

    class_weights = compute_class_weights(train_samples, num_classes)

    # ── Sampler pondéré (rééquilibre les classes rares) ────────────────────────
    if use_weighted_sampler:
        train_labels = [label for _, label in train_samples]
        sample_weights = [class_weights[label].item() for label in train_labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights),
                                        replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                                  num_workers=num_workers, pin_memory=pin_memory)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin_memory)

    val_loader  = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)

    loaders = {"train": train_loader, "val": val_loader, "test": test_loader}
    metadata = {
        "classes": classes,
        "class_to_idx": class_to_idx,
        "class_weights": class_weights,
        "num_classes": num_classes,
    }

    if save_classes_to:
        Path(save_classes_to).write_text(
            json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info(f"  ✅ classes.json sauvegardé : {save_classes_to}")

    return loaders, metadata


# =============================================================================
# TEST RAPIDE EN DIRECT
# =============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "./dataset"
    loaders, metadata = create_dataloaders(data_dir=data_dir, batch_size=8,
                                           save_classes_to="./classes.json")
    print(f"\nClasses ({metadata['num_classes']}) :")
    for c in metadata["classes"]:
        print(f"  {c}")
    print(f"\nPoids de classes : {metadata['class_weights']}")
    xb, yb = next(iter(loaders["train"]))
    print(f"\nBatch train : images {xb.shape}  labels {yb.shape}")