"""
=============================================================================
PARTIE 2 — DATASET, TRANSFORMS ET DATALOADER
=============================================================================
Objectif : Charger les images segmentées avec les transformations correctes
           pour EfficientNet-B4 (transfer learning depuis ImageNet)

Références :
  - Tan & Le (2019) EfficientNet : https://arxiv.org/abs/1905.11946
  - Torchvision EfficientNet-B4 : https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b4.html
  - PyTorch DataLoader : https://pytorch.org/docs/stable/data.html

Installation :
  pip install torch torchvision Pillow scikit-learn
=============================================================================
"""

import os
import json
from pathlib import Path
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# TRANSFORMATIONS — EfficientNet-B4 (input: 380×380, ImageNet normalization)
# Référence officielle : torchvision docs EfficientNet_B4_Weights
# =============================================================================

# Statistiques ImageNet (obligatoires pour transfer learning)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def get_transforms(phase: str) -> transforms.Compose:
    """
    Retourne les transformations adaptées à chaque phase.

    Paramètres
    ----------
    phase : str — "train", "val", ou "test"

    Notes
    -----
    EfficientNet-B4 : resize 384 → crop 380 (standard officiel torchvision)
    Augmentations train : spécifiques aux images de feuilles en champ
    """
    if phase == "train":
        return transforms.Compose([
            # --- Resize + Crop standard EfficientNet-B4 ---
            transforms.Resize(384, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(380),

            # --- Augmentations géométriques (feuilles en champ) ---
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=45),

            # --- Augmentations couleur (variation lumière/terrain) ---
            transforms.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.3,
                hue=0.05        # Hue faible : préserver la couleur des lésions
            ),

            # --- Augmentations avancées ---
            transforms.RandomGrayscale(p=0.05),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))],
                p=0.2
            ),

            # --- Conversion + Normalisation ImageNet ---
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    else:  # "val" ou "test" — pas d'augmentation aléatoire
        return transforms.Compose([
            transforms.Resize(384, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(380),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


# =============================================================================
# DATASET PERSONNALISÉ
# =============================================================================

class TomatoDiseaseDataset(Dataset):
    """
    Dataset PyTorch pour la classification de maladies de feuilles de tomate.

    Structure attendue du répertoire :
        data_dir/
            Tomato_Healthy/
                img001.jpg, img002.jpg, ...
            Tomato_EarlyBlight/
                img010.jpg, ...
            Tomato_LateBlight/
                ...

    Attributs publics
    -----------------
    classes     : list[str]  — liste des noms de classes
    class_to_idx: dict       — {nom_classe: indice}
    class_counts: dict       — {nom_classe: nb_images}
    """

    VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

    def __init__(self,
                 data_dir: str,
                 phase: str = "train",
                 transform: transforms.Compose = None,
                 file_list: list = None):
        """
        Paramètres
        ----------
        data_dir  : str   — chemin vers le dossier des images segmentées
        phase     : str   — "train", "val", "test"
        transform : Compose — si None, utilise get_transforms(phase)
        file_list : list  — liste de (chemin, label) si split manuel
        """
        self.data_dir = Path(data_dir)
        self.phase = phase
        self.transform = transform if transform else get_transforms(phase)

        if file_list is not None:
            # Mode split manuel (train/val/test pré-calculé)
            self.samples = file_list
            all_labels = [lbl for _, lbl in file_list]
            classes_set = sorted(set(all_labels))
        else:
            # Chargement automatique depuis la structure de dossiers
            self.samples, classes_set = self._load_from_dir()

        # Mapping classe → index
        self.classes = sorted(classes_set)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}

        # Convertir les labels string → int
        self.samples = [(path, self.class_to_idx[lbl]) for path, lbl in self.samples]

        # Distribution des classes
        label_counts = Counter([lbl for _, lbl in self.samples])
        self.class_counts = {self.idx_to_class[i]: label_counts[i] for i in range(len(self.classes))}

        logger.info(f"[{phase.upper()}] {len(self.samples)} images | {len(self.classes)} classes")
        for cls, cnt in self.class_counts.items():
            logger.info(f"  {cls:<35} : {cnt} images")

    def _load_from_dir(self):
        """Scanne le répertoire et collecte tous les (chemin, classe)."""
        samples = []
        classes_found = set()

        for class_dir in sorted(self.data_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            class_name = class_dir.name
            classes_found.add(class_name)

            for img_path in class_dir.rglob("*"):
                if img_path.suffix.lower() in self.VALID_EXTENSIONS:
                    samples.append((str(img_path), class_name))

        if not samples:
            raise RuntimeError(f"Aucune image trouvée dans : {self.data_dir}")

        return samples, classes_found

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Chargement en RGB (EfficientNet attend 3 canaux)
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            logger.error(f"Erreur lecture {img_path}: {e}")
            # Image de substitution noire en cas d'erreur
            image = Image.new("RGB", (380, 380), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        return image, label

    def get_class_weights(self) -> torch.Tensor:
        """
        Calcule les poids inverses de fréquence pour gérer le déséquilibre de classes.
        Utilisé dans la loss WeightedCrossEntropy ou WeightedRandomSampler.
        """
        counts = [self.class_counts[cls] for cls in self.classes]
        total = sum(counts)
        weights = [total / (len(counts) * c) for c in counts]
        return torch.FloatTensor(weights)


# =============================================================================
# SPLIT TRAIN / VAL / TEST + CRÉATION DES DATALOADERS
# =============================================================================

def create_dataloaders(data_dir: str,
                       batch_size: int = 16,
                       val_size: float = 0.15,
                       test_size: float = 0.15,
                       num_workers: int = 4,
                       use_weighted_sampler: bool = True,
                       seed: int = 42):
    """
    Crée les DataLoaders train/val/test avec split stratifié.

    Paramètres
    ----------
    data_dir              : str   — dossier des images segmentées
    batch_size            : int   — 16 recommandé pour EfficientNet-B4 sur GPU 8GB
    val_size              : float — proportion validation (défaut: 15%)
    test_size             : float — proportion test (défaut: 15%)
    num_workers           : int   — threads de chargement
    use_weighted_sampler  : bool  — équilibre les classes pendant l'entraînement
    seed                  : int   — reproductibilité

    Retourne
    --------
    dict avec clés "train", "val", "test" → DataLoader
    dict avec les métadonnées (classes, class_to_idx, class_weights)
    """
    data_path = Path(data_dir)

    # --- Collecte de tous les fichiers ---
    all_samples = []
    all_labels_str = []
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

    for class_dir in sorted(data_path.iterdir()):
        if not class_dir.is_dir():
            continue
        for img_path in class_dir.rglob("*"):
            if img_path.suffix.lower() in extensions:
                all_samples.append((str(img_path), class_dir.name))
                all_labels_str.append(class_dir.name)

    logger.info(f"Total images : {len(all_samples)}")

    # --- Split stratifié (préserve les proportions de classes) ---
    train_val, test_data, lbl_tv, lbl_test = train_test_split(
        all_samples, all_labels_str,
        test_size=test_size,
        stratify=all_labels_str,
        random_state=seed
    )

    val_ratio_adjusted = val_size / (1 - test_size)
    train_data, val_data, _, _ = train_test_split(
        train_val, lbl_tv,
        test_size=val_ratio_adjusted,
        stratify=lbl_tv,
        random_state=seed
    )

    logger.info(f"Split → Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")

    # --- Création des datasets ---
    train_dataset = TomatoDiseaseDataset(data_dir, phase="train",  file_list=train_data)
    val_dataset   = TomatoDiseaseDataset(data_dir, phase="val",    file_list=val_data)
    test_dataset  = TomatoDiseaseDataset(data_dir, phase="test",   file_list=test_data)

    # --- Sampler pondéré pour équilibrer les classes (train seulement) ---
    if use_weighted_sampler:
        labels = [lbl for _, lbl in train_dataset.samples]
        class_weights = train_dataset.get_class_weights()
        sample_weights = [class_weights[lbl].item() for lbl in labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        shuffle_train = False
    else:
        sampler = None
        shuffle_train = True

    # --- DataLoaders ---
    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle_train,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True       # Évite les batches de taille 1 (BatchNorm)
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    }

    metadata = {
        "classes":       train_dataset.classes,
        "class_to_idx":  train_dataset.class_to_idx,
        "idx_to_class":  train_dataset.idx_to_class,
        "num_classes":   len(train_dataset.classes),
        "class_weights": train_dataset.get_class_weights(),
    }

    # Sauvegarde du mapping des classes
    mapping_path = Path(data_dir).parent / "class_mapping.json"
    with open(mapping_path, "w") as f:
        json.dump(train_dataset.class_to_idx, f, indent=2)
    logger.info(f"Mapping des classes sauvegardé : {mapping_path}")

    return loaders, metadata


# =============================================================================
# USAGE DIRECT / TEST
# =============================================================================

if __name__ == "__main__":
    data_dir = " C:/Users/omarm/Desktop/pfe/dataset/segmented"  # ← sortie de la Partie 1

    loaders, meta = create_dataloaders(
        data_dir=data_dir,
        batch_size=16,
        val_size=0.15,
        test_size=0.15,
        num_workers=4,
        use_weighted_sampler=True
    )

    print(f"\nClasses ({meta['num_classes']}) :")
    for cls, idx in meta["class_to_idx"].items():
        print(f"  [{idx}] {cls}")

    # Vérification d'un batch
    images, labels = next(iter(loaders["train"]))
    print(f"\nBatch shape  : {images.shape}")   # [16, 3, 380, 380]
    print(f"Labels shape : {labels.shape}")     # [16]
    print(f"Pixel range  : [{images.min():.3f}, {images.max():.3f}]")
