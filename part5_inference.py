"""
=============================================================================
PARTIE 5 — INFÉRENCE SUR NOUVELLES IMAGES
=============================================================================
Objectif : Utiliser le modèle entraîné pour prédire la maladie d'une
           nouvelle feuille de tomate (image seule ou dossier entier)

Pipeline inférence :
  1. Chargement de l'image
  2. Segmentation (suppression fond)
  3. Prétraitement EfficientNet-B4
  4. Prédiction + top-3 avec probabilités
  5. Visualisation optionnelle

Installation :
  pip install torch torchvision rembg opencv-python Pillow
=============================================================================
"""

import json
import logging
from pathlib import Path
from typing import Union

import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Statistiques ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# =============================================================================
# CHARGEMENT DU MODÈLE
# =============================================================================

def load_model(checkpoint_path: str,
               num_classes: int,
               device: torch.device = None) -> torch.nn.Module:
    """
    Charge EfficientNet-B4 depuis un checkpoint sauvegardé.

    Paramètres
    ----------
    checkpoint_path : str  — chemin vers best_model.pth
    num_classes     : int  — doit correspondre à l'entraînement
    device          : torch.device

    Retourne
    --------
    model : nn.Module en mode eval()
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Architecture identique à l'entraînement
    model = models.efficientnet_b4(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=0.3, inplace=True),
        torch.nn.Linear(in_features, 512),
        torch.nn.SiLU(),
        torch.nn.Dropout(p=0.15),
        torch.nn.Linear(512, num_classes)
    )

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    logger.info(f"Modèle chargé : {checkpoint_path} | Device : {device}")
    return model


# =============================================================================
# PIPELINE D'INFÉRENCE COMPLET
# =============================================================================

class TomatoDiseasePredictor:
    """
    Prédicteur clé-en-main pour la détection de maladies de tomate.

    Exemple d'utilisation :
        predictor = TomatoDiseasePredictor(
            checkpoint_path="runs/efficientnet_b4/best_model.pth",
            class_mapping_path="dataset/class_mapping.json"
        )
        result = predictor.predict("ma_feuille.jpg")
        print(result["top1_class"], result["top1_confidence"])
    """

    def __init__(self,
                 checkpoint_path: str,
                 class_mapping_path: str,
                 device: torch.device = None,
                 use_segmentation: bool = True):
        """
        Paramètres
        ----------
        checkpoint_path   : str  — chemin best_model.pth
        class_mapping_path: str  — chemin class_mapping.json (généré à l'entraînement)
        device            : torch.device
        use_segmentation  : bool — appliquer la segmentation avant prédiction
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # Chargement du mapping des classes
        with open(class_mapping_path) as f:
            self.class_to_idx = json.load(f)
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.num_classes = len(self.class_to_idx)

        # Modèle
        self.model = load_model(checkpoint_path, self.num_classes, self.device)

        # Transformations d'inférence (identiques à val/test)
        self.transform = transforms.Compose([
            transforms.Resize(384, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(380),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        self.use_segmentation = use_segmentation

        # Tentative de chargement de rembg
        if use_segmentation:
            try:
                from rembg import remove
                self._remove_bg = remove
                logger.info("Segmentation rembg activée ✓")
            except ImportError:
                logger.warning("rembg non disponible — segmentation désactivée")
                self.use_segmentation = False

    def _segment(self, pil_image: Image.Image) -> Image.Image:
        """Supprime le fond et retourne une image RGB sur fond blanc."""
        output = self._remove_bg(pil_image)  # RGBA
        background = Image.new("RGB", output.size, (255, 255, 255))
        background.paste(output, mask=output.split()[3])
        return background

    @torch.no_grad()
    def predict(self, image_input: Union[str, Image.Image],
                top_k: int = 3) -> dict:
        """
        Prédit la maladie d'une feuille de tomate.

        Paramètres
        ----------
        image_input : str ou PIL.Image
        top_k       : int — nombre de prédictions à retourner (défaut: 3)

        Retourne
        --------
        dict avec les champs :
            top1_class      : str   — classe prédite
            top1_confidence : float — probabilité [0, 1]
            top_k           : list  — [(classe, probabilité), ...] top-k
            is_healthy      : bool  — True si feuille saine détectée
        """
        # Chargement
        if isinstance(image_input, str):
            pil_img = Image.open(image_input).convert("RGB")
        else:
            pil_img = image_input.convert("RGB")

        # Segmentation optionnelle
        if self.use_segmentation:
            try:
                pil_img = self._segment(pil_img)
            except Exception as e:
                logger.warning(f"Segmentation échouée : {e} — image utilisée telle quelle")

        # Prétraitement
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        # Inférence
        with torch.cuda.amp.autocast():
            logits = self.model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)

        # Top-K résultats
        top_probs, top_indices = probs.topk(min(top_k, self.num_classes))
        top_results = [
            (self.idx_to_class[idx.item()], prob.item())
            for idx, prob in zip(top_indices, top_probs)
        ]

        top1_class = top_results[0][0]
        top1_conf  = top_results[0][1]
        is_healthy = "healthy" in top1_class.lower() or "sain" in top1_class.lower()

        return {
            "top1_class":      top1_class,
            "top1_confidence": top1_conf,
            "top_k":           top_results,
            "is_healthy":      is_healthy,
            "all_probs":       {self.idx_to_class[i]: probs[i].item()
                                for i in range(self.num_classes)}
        }

    def predict_batch(self, image_paths: list) -> list:
        """
        Prédit pour une liste de chemins d'images.
        Retourne une liste de résultats dans le même ordre.
        """
        results = []
        for path in image_paths:
            try:
                result = self.predict(path)
                result["image_path"] = str(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Erreur sur {path} : {e}")
                results.append({"image_path": str(path), "error": str(e)})
        return results

    def predict_and_visualize(self,
                               image_input: Union[str, Image.Image],
                               output_path: str = None) -> dict:
        """
        Prédit et génère une visualisation avec barres de probabilité.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        result = self.predict(image_input, top_k=self.num_classes)

        if isinstance(image_input, str):
            img_display = Image.open(image_input).convert("RGB")
        else:
            img_display = image_input.convert("RGB")

        # Tri par probabilité décroissante
        sorted_probs = sorted(result["all_probs"].items(), key=lambda x: x[1], reverse=True)
        classes_plot = [c.replace("Tomato_", "").replace("_", " ") for c, _ in sorted_probs]
        probs_plot   = [p for _, p in sorted_probs]
        colors       = ["#2ecc71" if "healthy" in c.lower() else "#e74c3c"
                        for c in [c for c, _ in sorted_probs]]

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Image
        axes[0].imshow(img_display)
        color_title = "#2ecc71" if result["is_healthy"] else "#e74c3c"
        axes[0].set_title(
            f"Prédiction : {result['top1_class'].replace('Tomato_', '').replace('_', ' ')}\n"
            f"Confiance : {100*result['top1_confidence']:.1f}%",
            fontsize=12, color=color_title, fontweight="bold"
        )
        axes[0].axis("off")

        # Barres de probabilité
        bars = axes[1].barh(classes_plot[::-1], probs_plot[::-1], color=colors[::-1])
        axes[1].set_xlabel("Probabilité", fontsize=11)
        axes[1].set_title("Distribution des probabilités", fontsize=12, fontweight="bold")
        axes[1].set_xlim(0, 1)

        # Annotations
        for bar, prob in zip(bars, probs_plot[::-1]):
            axes[1].text(
                min(prob + 0.01, 0.95), bar.get_y() + bar.get_height() / 2,
                f"{100*prob:.1f}%", va="center", fontsize=9
            )

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Visualisation sauvegardée : {output_path}")
        else:
            plt.savefig("prediction_result.png", dpi=150, bbox_inches="tight")

        plt.close()
        return result


# =============================================================================
# USAGE DIRECT
# =============================================================================

if __name__ == "__main__":
    import sys

    # --- Initialisation du prédicteur ---
    predictor = TomatoDiseasePredictor(
        checkpoint_path="runs/efficientnet_b4/best_model.pth",
        class_mapping_path="dataset/class_mapping.json",
        use_segmentation=True      # True = segmentation automatique avant prédiction
    )

    # --- Prédiction sur une seule image ---
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = "test_leaf.jpg"  # Remplacer par votre image

    if Path(image_path).exists():
        print(f"\nAnalyse de : {image_path}")
        print("-" * 50)

        result = predictor.predict_and_visualize(
            image_input=image_path,
            output_path="prediction_result.png"
        )

        print(f"Maladie détectée : {result['top1_class']}")
        print(f"Confiance        : {100*result['top1_confidence']:.1f}%")
        print(f"Feuille saine    : {'✓ Oui' if result['is_healthy'] else '✗ Non'}")
        print(f"\nTop-3 prédictions :")
        for rank, (cls, prob) in enumerate(result["top_k"], 1):
            print(f"  {rank}. {cls:<40} {100*prob:.1f}%")

        print("\nVisualisation sauvegardée : prediction_result.png")

    else:
        print(f"Usage : python part5_inference.py <chemin_image.jpg>")
        print("\nOu directement dans votre code Python :")
        print("""
from part5_inference import TomatoDiseasePredictor

predictor = TomatoDiseasePredictor(
    checkpoint_path="runs/efficientnet_b4/best_model.pth",
    class_mapping_path="dataset/class_mapping.json"
)
result = predictor.predict("feuille.jpg")
print(result["top1_class"], result["top1_confidence"])
        """)
