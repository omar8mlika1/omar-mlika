"""
=============================================================================
PARTIE 4 — ÉVALUATION COMPLÈTE + GRAD-CAM
=============================================================================
Objectif : Évaluer le modèle entraîné sur le jeu de test et visualiser
           les zones de décision via Grad-CAM

Métriques : Accuracy, Precision, Recall, F1-Score, Matrice de confusion
Visualisation : Grad-CAM (Gradient-weighted Class Activation Mapping)

Références :
  - Selvaraju et al. (2017) Grad-CAM : https://arxiv.org/abs/1610.02391
  - Scikit-learn Metrics : https://scikit-learn.org/stable/modules/model_evaluation.html

Installation :
  pip install scikit-learn matplotlib seaborn torch torchvision
=============================================================================
"""

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

import matplotlib
matplotlib.use("Agg")  # Backend sans interface graphique
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# =============================================================================
# ÉVALUATION COMPLÈTE SUR LE JEU DE TEST
# =============================================================================

@torch.no_grad()
def evaluate_test_set(model: nn.Module,
                      test_loader,
                      class_names: list,
                      device: torch.device,
                      output_dir: str = "runs/efficientnet_b4"):
    """
    Évaluation complète : accuracy, F1, rapport de classification,
    matrice de confusion.

    Paramètres
    ----------
    model       : nn.Module — modèle chargé avec les meilleurs poids
    test_loader : DataLoader
    class_names : list[str]
    device      : torch.device
    output_dir  : str — dossier de sauvegarde des figures

    Retourne
    --------
    dict avec toutes les métriques
    """
    model.eval()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_preds = []
    all_labels = []
    all_probs = []

    for images, labels in tqdm(test_loader, desc="Évaluation test"):
        images = images.to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            logits = model(images)
            probs = F.softmax(logits, dim=1)

        _, preds = logits.max(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    # --- Métriques globales ---
    acc     = accuracy_score(all_labels, all_preds)
    f1_w    = f1_score(all_labels, all_preds, average="weighted")
    f1_mac  = f1_score(all_labels, all_preds, average="macro")

    logger.info(f"\n{'='*60}")
    logger.info(f"RÉSULTATS SUR LE JEU DE TEST")
    logger.info(f"{'='*60}")
    logger.info(f"Accuracy          : {100*acc:.2f}%")
    logger.info(f"F1 (weighted)     : {f1_w:.4f}")
    logger.info(f"F1 (macro)        : {f1_mac:.4f}")
    logger.info(f"\nRapport par classe :")
    logger.info(classification_report(all_labels, all_preds, target_names=class_names))

    # Sauvegarde du rapport texte
    report = classification_report(all_labels, all_preds, target_names=class_names)
    with open(output_path / "classification_report.txt", "w") as f:
        f.write(f"Accuracy : {100*acc:.2f}%\n")
        f.write(f"F1 weighted : {f1_w:.4f}\n\n")
        f.write(report)

    # --- Matrice de confusion ---
    _plot_confusion_matrix(all_labels, all_preds, class_names, output_path)

    # --- Courbes d'apprentissage (si history.json existe) ---
    history_path = output_path / "history.json"
    if history_path.exists():
        with open(history_path) as f:
            history = json.load(f)
        _plot_training_curves(history, output_path)

    metrics = {
        "accuracy":    acc,
        "f1_weighted": f1_w,
        "f1_macro":    f1_mac,
    }
    with open(output_path / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def _plot_confusion_matrix(y_true, y_pred, class_names, output_path):
    """Génère et sauvegarde la matrice de confusion normalisée."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ["Matrice de Confusion (comptage)", "Matrice de Confusion (normalisée)"],
        ["d", ".2f"]
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
            ax=ax, linewidths=0.5
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Prédit", fontsize=11)
        ax.set_ylabel("Réel", fontsize=11)
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    path = output_path / "confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Matrice de confusion sauvegardée : {path}")


def _plot_training_curves(history: dict, output_path: Path):
    """Génère les courbes loss et accuracy d'entraînement."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train", markersize=3)
    axes[0].plot(epochs, history["val_loss"],   "r-o", label="Val",   markersize=3)
    axes[0].set_title("Loss", fontweight="bold")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    train_acc_pct = [a * 100 for a in history["train_acc"]]
    val_acc_pct   = [a * 100 for a in history["val_acc"]]
    axes[1].plot(epochs, train_acc_pct, "b-o", label="Train", markersize=3)
    axes[1].plot(epochs, val_acc_pct,   "r-o", label="Val",   markersize=3)
    axes[1].set_title("Accuracy (%)", fontweight="bold")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Learning rate
    axes[2].semilogy(epochs, history["lr"], "g-o", markersize=3)
    axes[2].set_title("Learning Rate", fontweight="bold")
    axes[2].set_xlabel("Époque")
    axes[2].set_ylabel("LR (log scale)")
    axes[2].grid(True, alpha=0.3)

    # Séparation Phase A / Phase B (ligne verticale)
    phase_a_end = next(
        (i for i, lr in enumerate(history["lr"]) if lr < history["lr"][0] * 0.5),
        None
    )
    if phase_a_end:
        for ax in axes:
            ax.axvline(x=phase_a_end, color="gray", linestyle="--",
                       alpha=0.7, label="Phase A→B")

    plt.suptitle("Courbes d'Entraînement — EfficientNet-B4", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = output_path / "training_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Courbes d'entraînement sauvegardées : {path}")


# =============================================================================
# GRAD-CAM — Visualisation des zones de décision
# Référence : Selvaraju et al. (2017) https://arxiv.org/abs/1610.02391
# =============================================================================

class GradCAM:
    """
    Implémentation de Grad-CAM pour EfficientNet-B4.
    Visualise quelles régions de la feuille ont influencé la décision du modèle.

    Utilisation :
        gradcam = GradCAM(model, target_layer=model.features[-1])
        heatmap = gradcam(image_tensor, class_idx)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, input_tensor: torch.Tensor, class_idx: int = None) -> np.ndarray:
        """
        Calcule la carte de chaleur Grad-CAM.

        Paramètres
        ----------
        input_tensor : Tensor [1, 3, H, W]
        class_idx    : int — classe cible (None = classe prédite)

        Retourne
        --------
        heatmap : np.ndarray [H, W] normalisé [0, 1]
        """
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Backward sur la classe cible
        score = output[0, class_idx]
        score.backward()

        # Grad-CAM : moyenne des gradients sur les canaux
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # [1, C, 1, 1]
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [1, 1, h, w]
        cam = F.relu(cam)

        # Redimensionnement + normalisation
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam, class_idx


def visualize_gradcam(model: nn.Module,
                      image_paths: list,
                      class_names: list,
                      class_to_idx: dict,
                      device: torch.device,
                      output_dir: str = "runs/efficientnet_b4",
                      n_images: int = 12):
    """
    Génère et sauvegarde des visualisations Grad-CAM pour n_images exemples.

    Les zones rouges = régions ayant le plus influencé la décision du modèle.
    Utile pour valider que le modèle se concentre sur les lésions foliaires
    et non sur le fond résiduel.
    """
    from part2_dataset import get_transforms

    output_path = Path(output_dir) / "gradcam"
    output_path.mkdir(parents=True, exist_ok=True)

    # Layer cible : dernière couche convolutionnelle de EfficientNet-B4
    target_layer = model.features[-1]
    gradcam = GradCAM(model, target_layer)

    val_transform = get_transforms("val")

    fig, axes = plt.subplots(
        min(n_images, len(image_paths)),
        3,
        figsize=(15, 5 * min(n_images, len(image_paths)))
    )
    if min(n_images, len(image_paths)) == 1:
        axes = [axes]

    idx_to_class = {v: k for k, v in class_to_idx.items()}

    for i, (img_path, true_label_idx) in enumerate(image_paths[:n_images]):
        img_pil = Image.open(img_path).convert("RGB")
        img_np  = np.array(img_pil)

        # Prétraitement
        tensor = val_transform(img_pil).unsqueeze(0).to(device)
        tensor.requires_grad_(True)

        # Grad-CAM
        heatmap, pred_idx = gradcam(tensor)
        pred_label  = idx_to_class.get(pred_idx, f"classe_{pred_idx}")
        true_label  = idx_to_class.get(true_label_idx, f"classe_{true_label_idx}")
        is_correct  = pred_idx == true_label_idx

        # Superposition heatmap sur image originale
        h, w = img_np.shape[:2]
        heatmap_resized = np.uint8(255 * heatmap)
        heatmap_color   = cv2_applyColorMap_fallback(heatmap_resized)
        img_resized     = np.array(img_pil.resize((380, 380)))
        overlay         = (0.6 * img_resized + 0.4 * heatmap_color).astype(np.uint8)

        # Affichage
        row = axes[i]
        row[0].imshow(img_resized)
        row[0].set_title(f"Original\n[Vrai: {true_label}]", fontsize=9)
        row[0].axis("off")

        row[1].imshow(heatmap, cmap="jet")
        row[1].set_title("Grad-CAM Heatmap", fontsize=9)
        row[1].axis("off")

        color = "green" if is_correct else "red"
        row[2].imshow(overlay)
        row[2].set_title(
            f"Superposition\n[Prédit: {pred_label}] {'✓' if is_correct else '✗'}",
            fontsize=9, color=color
        )
        row[2].axis("off")

    plt.suptitle("Grad-CAM — Zones de Décision EfficientNet-B4", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = output_path / "gradcam_visualization.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Grad-CAM sauvegardé : {path}")


def cv2_applyColorMap_fallback(heatmap_uint8: np.ndarray) -> np.ndarray:
    """Applique une colormap jet sans dépendance stricte à cv2."""
    try:
        import cv2
        return cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)[:, :, ::-1]
    except ImportError:
        colormap = cm.get_cmap("jet")
        rgba = colormap(heatmap_uint8 / 255.0)
        return (rgba[:, :, :3] * 255).astype(np.uint8)


# =============================================================================
# USAGE DIRECT
# =============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from part2_dataset import create_dataloaders
    from part3_training import build_model, CONFIG

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Chargement des données
    loaders, metadata = create_dataloaders(
        data_dir=CONFIG["data_dir"],
        batch_size=CONFIG["batch_size"],
        num_workers=4
    )

    # Chargement du meilleur modèle
    model = build_model(
        num_classes=metadata["num_classes"],
        pretrained=False
    ).to(device)

    checkpoint_path = Path(CONFIG["output_dir"]) / "best_model.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    logger.info(f"Modèle chargé depuis : {checkpoint_path}")

    # --- Évaluation test ---
    metrics = evaluate_test_set(
        model=model,
        test_loader=loaders["test"],
        class_names=metadata["classes"],
        device=device,
        output_dir=CONFIG["output_dir"]
    )

    # --- Grad-CAM sur quelques exemples ---
    test_samples = loaders["test"].dataset.samples[:12]
    visualize_gradcam(
        model=model,
        image_paths=test_samples,
        class_names=metadata["classes"],
        class_to_idx=metadata["class_to_idx"],
        device=device,
        output_dir=CONFIG["output_dir"],
        n_images=12
    )

    print(f"\n✓ Accuracy finale sur test : {100*metrics['accuracy']:.2f}%")
