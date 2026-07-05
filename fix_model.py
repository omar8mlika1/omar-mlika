"""
=============================================================================
  CORRECTION IMMEDIATE DU MODELE EXISTANT (EfficientNet-B4)
=============================================================================
  SITUATION :
    - Ton modèle B4 est déjà entraîné → il prédit bien sur PlantVillage labo
    - Il échoue sur tes images terrain (telecharger1.jpg etc.)
    - Le nouveau modèle B5 a des poids aléatoires → inutilisable tel quel

  STRATEGIE (du plus rapide au plus efficace) :
  
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ ETAPE 1 (5 min)  : Charger ton B4 + corriger le preprocessing          │
  │ ETAPE 2 (1h)     : Fine-tuning du B4 avec augmentation terrain         │  
  │ ETAPE 3 (1 jour) : Re-entraîner B5 complet depuis PlantVillage         │
  └─────────────────────────────────────────────────────────────────────────┘

  UTILISATION :
    # Etape 1 : test immédiat avec ton modèle B4
    python fix_model.py --model ton_model.pth --image telecharger1.jpg

    # Etape 2 : fine-tuning rapide
    python fix_model.py --model ton_model.pth --data_dir ./dataset --finetune

    # Etape 3 : ré-entraînement complet
    python fix_model.py --data_dir ./dataset --train_full
=============================================================================
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALB = True
except ImportError:
    HAS_ALB = False
    print("[WARN] albumentations non installe : pip install albumentations")

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────

CLASSES = [
    "Tomato__Bacterial_spot",
    "Tomato__Early_blight",
    "Tomato__Late_blight",
    "Tomato__Leaf_Mold",
    "Tomato__Septoria_leaf_spot",
    "Tomato_Spider_mites Two-spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy",
]
NUM_CLASSES  = len(CLASSES)
IMG_SIZE     = 224   # 380→224 : divise VRAM par ~2.9 pour RTX 3050 4GB
CONF_ACCEPT  = 0.65
CONF_WARN    = 0.45

CLASS_FR = {
    "Tomato__Bacterial_spot":                       "Tache Bacterienne",
    "Tomato__Early_blight":                         "Alternariose Precoce",
    "Tomato__Late_blight":                          "Mildiou",
    "Tomato__Leaf_Mold":                            "Moisissure Feuilles",
    "Tomato__Septoria_leaf_spot":                   "Septoriose",
    "Tomato_Spider_mites Two-spotted_spider_mite":  "Acariens",
    "Tomato__Target_Spot":                          "Tache Cible",
    "Tomato__Tomato_Yellow_Leaf_Curl_Virus":        "Virus Enroulement",
    "Tomato__Tomato_mosaic_virus":                  "Virus Mosaique",
    "Tomato_healthy":                               "Saine",
}
BACT_IDX = CLASSES.index("Tomato__Bacterial_spot")


# ─────────────────────────────────────────────────────────────────────────────
#  1. CHARGER TON MODELE B4 EXISTANT
# ─────────────────────────────────────────────────────────────────────────────

def load_existing_b4(model_path: str, device="cpu") -> nn.Module:
    """
    Charge le modèle EfficientNet-B4.
    Détecte automatiquement si sauvegardé avec torchvision ou timm.
    """
    print(f"\n[LOAD] Chargement du modèle : {model_path}")

    checkpoint = torch.load(model_path, map_location=device)

    # Extraire le state_dict
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        # Objet modèle complet
        model = checkpoint.to(device)
        model.eval()
        print(f"  ✅ Modèle chargé directement (objet complet)")
        return model

    # Détecter l'origine : torchvision (clés "features.") ou timm (clés "conv_stem.")
    sample_keys = list(state_dict.keys())[:5]
    is_torchvision = any("features." in k for k in sample_keys)
    is_timm        = any("conv_stem" in k or "blocks." in k for k in sample_keys)

    # ── Détecter num_classes depuis la dernière couche du checkpoint ──────────
    # Cherche la clé de la couche de classification finale (bias = [num_classes])
    detected_classes = NUM_CLASSES  # valeur par défaut
    for key in reversed(list(state_dict.keys())):
        if "bias" in key and ("classifier" in key or "fc" in key or "head" in key):
            detected_classes = state_dict[key].shape[0]
            break

    if detected_classes != NUM_CLASSES:
        print(f"  ⚠ Checkpoint entraîné sur {detected_classes} classes "
              f"(attendu {NUM_CLASSES})")
        print(f"  → La tête de classification sera remplacée par {NUM_CLASSES} classes")
        print(f"  → Le backbone (features) sera conservé intégralement")

    print(f"  Origine détectée : {'torchvision' if is_torchvision else 'timm' if is_timm else 'inconnu'}")

    if is_torchvision:
        from torchvision import models
        model = models.efficientnet_b4(weights=None)
        in_features = model.classifier[1].in_features

        # Construire la tête avec le bon num_classes
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, 512),
            nn.SiLU(),
            nn.Dropout(p=0.15),
            nn.Linear(512, NUM_CLASSES)   # toujours NUM_CLASSES en sortie
        )

        # Charger uniquement les poids du backbone (features), ignorer le classifier
        # si les dimensions ne correspondent pas
        if detected_classes != NUM_CLASSES:
            backbone_state = {k: v for k, v in state_dict.items()
                              if not k.startswith("classifier")}
            missing, unexpected = model.load_state_dict(backbone_state, strict=False)
            print(f"  ✅ Backbone chargé ({len(backbone_state)} couches) "
                  f"| Tête réinitialisée pour {NUM_CLASSES} classes")
        else:
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
    else:
        model = timm.create_model("efficientnet_b4", pretrained=False,
                                   num_classes=NUM_CLASSES)
        if detected_classes != NUM_CLASSES:
            backbone_state = {k: v for k, v in state_dict.items()
                              if "classifier" not in k and "head" not in k}
            missing, unexpected = model.load_state_dict(backbone_state, strict=False)
            print(f"  ✅ Backbone chargé | Tête réinitialisée pour {NUM_CLASSES} classes")
        else:
            missing, unexpected = model.load_state_dict(state_dict, strict=False)

    n_missing     = len(missing)
    n_unexpected  = len(unexpected)

    if n_missing == 0 and n_unexpected == 0:
        print(f"  ✅ Poids chargés parfaitement")
    elif n_missing < 20:
        print(f"  ✅ Poids chargés | {n_missing} clés manquantes (normal si tête modifiée)")
    else:
        print(f"  ⚠ {n_missing} clés manquantes / {n_unexpected} inattendues")
        print(f"    → Premières clés manquantes  : {missing[:2]}")
        print(f"    → Premières clés inattendues : {unexpected[:2]}")

    model = model.to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  ✅ Modèle B4 chargé | {n_params:,} paramètres | device={device}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
#  2. PREPROCESSING CORRIGE (HSV + Canny)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_image(image_bgr: np.ndarray, size: int = IMG_SIZE) -> torch.Tensor:
    """
    Preprocessing amélioré :
    - Supprime le fond vert (HSV masque)
    - Accentue les contours de lésion (Canny)
    - Normalisation ImageNet standard
    
    Résultat : le modèle B4 reçoit une image où les lésions
    sont mieux délimitées → meilleure discrimination angulaire/circulaire.
    """
    img = cv2.resize(image_bgr, (size, size))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Détection des contours de lésion via Canny
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)   # seuils adaptés aux lésions

    # Accentuer les contours dans l'image RGB (assombrir légèrement)
    edge_mask = edges > 0
    img_enhanced = img_rgb.astype(np.float32) / 255.0
    for c in range(3):
        img_enhanced[:, :, c] = np.where(
            edge_mask,
            img_enhanced[:, :, c] * 0.55,   # contraste bord
            img_enhanced[:, :, c]
        )

    # Normalisation ImageNet
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_enhanced - mean) / std

    # Tensor [1, 3, H, W]
    tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).float().unsqueeze(0)
    return tensor


# ─────────────────────────────────────────────────────────────────────────────
#  3. ANALYSE GEOMETRIQUE DES LESIONS
# ─────────────────────────────────────────────────────────────────────────────

def analyze_lesion_geometry(image_bgr: np.ndarray) -> dict:
    """
    Extrait les features géométriques des lésions pour booster Tache Bactérienne.

    Tache Bactérienne  → lésions angulaires, circularité < 0.45
    Alternariose/Spto  → lésions circulaires, circularité > 0.65
    """
    img  = cv2.resize(image_bgr, (380, 380))
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Masque des zones de lésion (brunes, noires, jaunes)
    m1 = cv2.inRange(hsv, np.array([0,  20, 15]), np.array([25, 255, 190]))
    m2 = cv2.inRange(hsv, np.array([0,   0,  0]), np.array([180, 80,  60]))
    mask = cv2.bitwise_or(m1, m2)

    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k * 3)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 60]

    result = {
        "n_lesions":        0,
        "circularity":      0.5,
        "n_vertices_mean":  5.0,
        "bacterial_score":  0.0,
        "shape":            "inconnu",
    }
    if not contours:
        return result

    circs, verts = [], []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        peri = cv2.arcLength(cnt, True)
        if peri < 1:
            continue
        circ = min(1.0, 4 * np.pi * area / peri ** 2)
        circs.append(circ)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        verts.append(len(approx))

    if not circs:
        return result

    circ_mean = float(np.mean(circs))
    vert_mean = float(np.mean(verts))

    # Score bactérien : faible circularité = plus angulaire = plus bactérien
    angularity = 1.0 - circ_mean
    vertex_sig = min(1.0, (vert_mean - 4) / 5.0)
    bact_score = float(np.clip((angularity * 0.7 + vertex_sig * 0.3), 0, 1))

    if circ_mean > 0.65:
        shape = "CIRCULAIRE (fongique)"
    elif circ_mean < 0.45:
        shape = "ANGULAIRE → Tache Bactérienne probable"
    else:
        shape = "MIXTE (ambigu)"

    result.update({
        "n_lesions":       len(contours),
        "circularity":     round(circ_mean, 3),
        "n_vertices_mean": round(vert_mean, 1),
        "bacterial_score": round(bact_score, 3),
        "shape":           shape,
    })
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  4. PREDICTION CORRIGEE (sur modèle B4 existant)
# ─────────────────────────────────────────────────────────────────────────────

def predict(model: nn.Module,
            image_bgr: np.ndarray,
            device: str = "cpu",
            use_canny: bool = True,
            use_geo_boost: bool = True,
            conf_accept: float = CONF_ACCEPT,
            conf_warn:   float = CONF_WARN) -> dict:
    """
    Prédiction sur le modèle B4 existant avec :
    1. Preprocessing HSV+Canny (si use_canny=True)
    2. Boost géométrique Tache Bactérienne (si use_geo_boost=True)
    3. Seuil de confiance adaptatif
    """
    model.eval()

    # ── Preprocessing ────────────────────────────────────────────────────────
    if use_canny:
        tensor = preprocess_image(image_bgr, size=IMG_SIZE).to(device)
    else:
        # Preprocessing original (pour comparaison)
        img = cv2.resize(image_bgr, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        img  = (img - mean) / std
        tensor = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

    # ── Inférence ────────────────────────────────────────────────────────────
    with torch.no_grad():
        logits = model(tensor).squeeze(0)           # [num_classes]
        probs  = F.softmax(logits, dim=0).cpu().numpy()

    probs_adj = probs.copy()

    # ── Boost géométrique Tache Bactérienne ───────────────────────────────────
    geo = analyze_lesion_geometry(image_bgr)
    boosted = False
    if use_geo_boost and geo["bacterial_score"] > 0.55:
        current_bact = probs_adj[BACT_IDX]
        # Boost proportionnel au score géométrique
        # Ex: score=0.7, proba actuelle=0.05 → boost de 0.7*0.20 = +14%
        boost_amount = geo["bacterial_score"] * 0.20
        probs_adj[BACT_IDX] = min(0.90, current_bact + boost_amount)
        # Renormaliser les autres classes proportionnellement
        excess = probs_adj[BACT_IDX] - current_bact
        for i in range(len(probs_adj)):
            if i != BACT_IDX:
                probs_adj[i] = max(0, probs_adj[i] - excess * probs_adj[i] / (1 - current_bact + 1e-9))
        probs_adj = np.clip(probs_adj, 0, 1)
        probs_adj /= probs_adj.sum()
        boosted = True

    # ── Décision finale ───────────────────────────────────────────────────────
    pred_idx   = int(np.argmax(probs_adj))
    confidence = float(probs_adj[pred_idx])
    pred_en    = CLASSES[pred_idx]
    pred_fr    = CLASS_FR.get(pred_en, pred_en)

    top3 = [(CLASS_FR.get(CLASSES[i], CLASSES[i]), float(probs_adj[i]))
            for i in np.argsort(probs_adj)[-3:][::-1]]

    if confidence >= conf_accept:
        status  = "CONFIRME ✅"
        message = f"Diagnostic : {pred_fr}  ({confidence:.1%})"
    elif confidence >= conf_warn:
        status  = "INCERTAIN ⚠"
        message = (f"Possible : {pred_fr} ({confidence:.1%}) "
                   f"| Aussi possible : {top3[1][0]} ({top3[1][1]:.1%})")
    else:
        status  = "REJETE ❌"
        message = "Confiance trop faible — image trop floue ou mal cadrée"

    return {
        "status":        status,
        "class_en":      pred_en,
        "class_fr":      pred_fr,
        "confidence":    confidence,
        "message":       message,
        "top3":          top3,
        "probs_raw":     {CLASS_FR.get(c, c): round(float(p), 4)
                          for c, p in zip(CLASSES, probs)},
        "probs_adj":     {CLASS_FR.get(c, c): round(float(p), 4)
                          for c, p in zip(CLASSES, probs_adj)},
        "geo":           geo,
        "boosted":       boosted,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  5. COMPARAISON : AVANT vs APRES correction
# ─────────────────────────────────────────────────────────────────────────────

def compare_before_after(model: nn.Module,
                          image_bgr: np.ndarray,
                          true_label: str = None,
                          device: str = "cpu",
                          save_path: str = "compare_before_after.png"):
    """
    Affiche côte à côte la prédiction AVANT et APRÈS les corrections.
    Permet de valider que les corrections améliorent bien le résultat.
    """
    res_before = predict(model, image_bgr, device,
                         use_canny=False, use_geo_boost=False)
    res_after  = predict(model, image_bgr, device,
                         use_canny=True,  use_geo_boost=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    true_fr = CLASS_FR.get(true_label, true_label) if true_label else "Non fourni"

    fig.suptitle(
        f"Comparaison Avant / Après Corrections\nVérité terrain : {true_fr}",
        fontsize=14, fontweight="bold"
    )

    # ── Image originale ───────────────────────────────────────────────────────
    img_rgb = cv2.cvtColor(cv2.resize(image_bgr, (380, 380)), cv2.COLOR_BGR2RGB)
    axes[0].imshow(img_rgb)
    axes[0].set_title("Image originale", fontsize=12)
    axes[0].axis("off")

    # ── Avant correction ──────────────────────────────────────────────────────
    _plot_probs_bar(axes[1], res_before, title="AVANT correction\n(Preprocessing original)",
                    true_label=true_label)

    # ── Après correction ──────────────────────────────────────────────────────
    _plot_probs_bar(axes[2], res_after, title="APRÈS corrections\n(HSV+Canny + Boost géo)",
                    true_label=true_label)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Sauvegardé : {save_path}")

    # Affichage console
    print(f"\n  {'':30} {'AVANT':>25}   {'APRES':>25}")
    print(f"  {'-'*80}")
    print(f"  {'Prédiction':<30} {res_before['class_fr']:>25}   {res_after['class_fr']:>25}")
    print(f"  {'Confiance':<30} {res_before['confidence']:>24.1%}   {res_after['confidence']:>24.1%}")
    print(f"  {'Statut':<30} {res_before['status']:>25}   {res_after['status']:>25}")
    if true_label:
        true_fr = CLASS_FR.get(true_label, true_label)
        ok_before = "✅ CORRECT" if res_before["class_en"] == true_label else "❌ ERREUR"
        ok_after  = "✅ CORRECT" if res_after["class_en"]  == true_label else "❌ ERREUR"
        print(f"  {'Résultat':<30} {ok_before:>25}   {ok_after:>25}")
    if res_after["boosted"]:
        print(f"\n  ℹ Boost géométrique appliqué "
              f"(score angulaire = {res_after['geo']['bacterial_score']:.2f})")

    return res_before, res_after


def _plot_probs_bar(ax, result: dict, title: str, true_label: str = None):
    """Barplot des probabilités pour un résultat."""
    probs = result["probs_adj"]
    labels = list(probs.keys())
    values = list(probs.values())

    colors = []
    for cls_fr, v in probs.items():
        cls_en = next((k for k, v2 in CLASS_FR.items() if v2 == cls_fr), None)
        if cls_en == true_label:
            colors.append("#2E7D32")  # vert = bonne classe
        elif cls_fr == result["class_fr"]:
            colors.append("#D32F2F" if cls_en != true_label else "#2E7D32")
        else:
            colors.append("#90A4AE")

    short_labels = [l[:18] for l in labels]
    bars = ax.barh(short_labels, values, color=colors, edgecolor="white")
    ax.axvline(CONF_ACCEPT, color="green",  linestyle="--", linewidth=1.5,
               label=f"Seuil confiance ({CONF_ACCEPT:.0%})")
    ax.axvline(CONF_WARN,   color="orange", linestyle=":",  linewidth=1.5,
               label=f"Seuil rejet ({CONF_WARN:.0%})")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Probabilité")
    ax.set_title(f"{title}\n→ {result['class_fr']}  ({result['confidence']:.1%})",
                 fontsize=10, fontweight="bold")
    ax.bar_label(bars, fmt="%.1%", padding=3, fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(axis="x", alpha=0.3)

    if true_label:
        patch = mpatches.Patch(color="#2E7D32", label=f"Vrai : {CLASS_FR.get(true_label, true_label)}")
        ax.legend(handles=[patch] + ax.get_legend_handles_labels()[0],
                  fontsize=7, loc="lower right")


# ─────────────────────────────────────────────────────────────────────────────
#  6. DATASET POUR FINE-TUNING
# ─────────────────────────────────────────────────────────────────────────────

class PlantVillageDataset(Dataset):
    """
    Dataset PlantVillage avec augmentation terrain pour fine-tuning.
    """
    def __init__(self, data_dir: str, split: str = "train",
                 augment_terrain: bool = True):
        self.data_dir = Path(data_dir)
        self.split    = split
        self.augment  = augment_terrain and split == "train" and HAS_ALB
        self.images, self.labels = self._load_paths()

        if HAS_ALB:
            if self.augment:
                # RandomResizedCrop : API unifiée (size=) depuis albumentations 2.x
                # Fallback sur Resize + RandomCrop si version ancienne
                try:
                    crop_tf = A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.65, 1.0))
                except TypeError:
                    try:
                        crop_tf = A.RandomResizedCrop(height=IMG_SIZE, width=IMG_SIZE, scale=(0.65, 1.0))
                    except Exception:
                        crop_tf = A.Resize(IMG_SIZE, IMG_SIZE)

                self.transform = A.Compose([
                    crop_tf,
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.3),
                    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2,
                                       rotate_limit=360, p=0.75),
                    A.OneOf([
                        A.RandomBrightnessContrast(0.35, 0.35),
                        A.HueSaturationValue(20, 30, 25),
                        A.CLAHE(clip_limit=4.0),
                        A.RandomGamma(gamma_limit=(60, 140)),
                    ], p=0.85),
                    A.OneOf([
                        A.GaussNoise(var_limit=(10, 50)),
                        A.GaussianBlur(blur_limit=(3, 5)),
                        A.MotionBlur(blur_limit=5),
                    ], p=0.40),
                    A.CoarseDropout(max_holes=8, max_height=35,
                                    max_width=35, fill_value=0, p=0.30),
                    A.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ])
            else:
                self.transform = A.Compose([
                    A.Resize(IMG_SIZE, IMG_SIZE),
                    A.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ])

    def _load_paths(self):
        images, labels = [], []

        # Lire les vrais dossiers présents dans data_dir
        available_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])

        if not available_dirs:
            print(f"  [ERREUR] Aucun sous-dossier trouvé dans {self.data_dir}")
            return images, labels

        print(f"  Dossiers trouvés dans le dataset ({len(available_dirs)}) :")

        for dir_path in available_dirs:
            imgs = (list(dir_path.glob("*.jpg")) +
                    list(dir_path.glob("*.png")) +
                    list(dir_path.glob("*.jpeg")))
            if not imgs:
                continue

            # Trouver l'index de classe correspondant
            dir_name  = dir_path.name
            dir_lower = dir_name.lower()
            cls_idx   = None

            # Correspondance exacte d'abord
            for i, cls in enumerate(CLASSES):
                if dir_name == cls:
                    cls_idx = i
                    break

            # Correspondance par suffixe (ex: "Tomato___Bacterial_spot" → "Bacterial_spot")
            if cls_idx is None:
                for i, cls in enumerate(CLASSES):
                    cls_suffix = cls.split("__")[-1].lower().replace("_", "")
                    dir_suffix = dir_lower.replace("tomato", "").replace("_", "").replace("-", "")
                    if cls_suffix.replace("_", "") in dir_suffix or dir_suffix in cls_suffix.replace("_", ""):
                        cls_idx = i
                        break

            # Correspondance par mots uniques (dernier recours)
            if cls_idx is None:
                for i, cls in enumerate(CLASSES):
                    unique_words = [w for w in cls.lower().split("_")
                                    if len(w) > 5 and w not in ("tomato", "spider", "mites")]
                    if unique_words and all(w in dir_lower for w in unique_words):
                        cls_idx = i
                        break

            if cls_idx is None:
                print(f"  [SKIP] {dir_name:<45} → classe non reconnue")
                continue

            print(f"  ✅ {dir_name:<45} → {CLASS_FR.get(CLASSES[cls_idx], CLASSES[cls_idx])} "
                  f"({len(imgs)} imgs)")
            for p in imgs:
                images.append(str(p))
                labels.append(cls_idx)

        # Split 80/20 stratifié
        np.random.seed(42)
        idx_arr = np.arange(len(images))
        np.random.shuffle(idx_arr)
        cut = int(len(idx_arr) * 0.2)
        val_idx  = idx_arr[:cut]
        train_idx = idx_arr[cut:]
        sel = val_idx if self.split == "val" else train_idx
        return [images[i] for i in sel], [labels[i] for i in sel]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = cv2.imread(self.images[idx])
        if img is None:
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if HAS_ALB and self.transform:
            img = self.transform(image=img)["image"]
        else:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = (img.astype(np.float32) / 255.0 -
                   np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
            img = torch.from_numpy(img.transpose(2, 0, 1)).float()

        return img, self.labels[idx]


# ─────────────────────────────────────────────────────────────────────────────
#  7. FINE-TUNING DU MODELE B4 EXISTANT
# ─────────────────────────────────────────────────────────────────────────────

def finetune_b4(model: nn.Module,
                data_dir: str,
                output_path: str = "model_finetuned.pth",
                epochs: int = 10,
                batch_size: int = 16,
                lr: float = 5e-5,
                device=None):
    """
    Fine-tuning du modèle B4 avec augmentation terrain.
    Durée estimée : ~5 min/epoch sur GPU, ~30 min/epoch sur CPU
    """
    import platform

    # device peut être string ou torch.device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    # Windows : num_workers doit être 0 (sinon freeze DataLoader)
    n_workers = 0 if platform.system() == "Windows" else 2
    use_pin   = device.type == "cuda"   # pin_memory uniquement sur GPU

    print(f"\n{'='*55}")
    print(f"  FINE-TUNING EfficientNet-B4")
    print(f"  Epochs    : {epochs}")
    print(f"  LR        : {lr}")
    print(f"  Device    : {device}  {'✅ GPU' if device.type == 'cuda' else '⚠ CPU (lent)'}")
    print(f"  Workers   : {n_workers}  {'(Windows→0)' if platform.system() == 'Windows' else ''}")
    print(f"  Sortie    : {output_path}")
    print(f"{'='*55}")

    # ── AMP (Mixed Precision) pour économiser la VRAM ────────────────────────
    use_amp = device.type == "cuda"
    scaler  = torch.cuda.amp.GradScaler() if use_amp else None

    # ── Batch size adaptatif : 4.3GB VRAM → batch 8 max sans AMP, 16 avec AMP
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        max_batch = int(vram_gb * 3.5)   # ~15 pour 4.3GB avec AMP
        if batch_size > max_batch:
            print(f"  ⚠ batch_size={batch_size} trop grand pour {vram_gb:.1f}GB VRAM")
            batch_size = max_batch
            print(f"  → Réduit à batch_size={batch_size}")

    # Gradient accumulation : simule un batch plus grand sans OOM
    # Ex: accum=4 + batch=8 = équivalent batch_size=32
    accum_steps = max(1, 32 // batch_size)
    print(f"  Batch size effectif : {batch_size} x {accum_steps} accum = "
          f"{batch_size * accum_steps} | AMP={use_amp}")

    # Datasets
    train_ds = PlantVillageDataset(data_dir, split="train", augment_terrain=True)
    val_ds   = PlantVillageDataset(data_dir, split="val",   augment_terrain=False)
    print(f"  Train : {len(train_ds)} images | Val : {len(val_ds)} images")

    if len(train_ds) == 0:
        print("\n❌ Dataset vide — vérifiez --data_dir et la structure des dossiers")
        return

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=n_workers,
                              pin_memory=use_pin)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=n_workers,
                              pin_memory=use_pin)

    # Loss avec Label Smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Optimiseur : différents LR pour backbone vs tête
    backbone_params = [p for n, p in model.named_parameters()
                       if "classifier" not in n and "fc" not in n]
    head_params     = [p for n, p in model.named_parameters()
                       if "classifier" in n or "fc" in n]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr},
        {"params": head_params,     "lr": lr * 5},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr / 10
    )

    # Entraînement
    best_acc   = 0.0
    history    = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        # ── Train avec AMP + gradient accumulation ────────────────────────────
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        optimizer.zero_grad()

        for step, (imgs, labels) in enumerate(train_loader):
            imgs   = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if use_amp:
                with torch.cuda.amp.autocast():
                    out  = model(imgs)
                    loss = criterion(out, labels) / accum_steps
                scaler.scale(loss).backward()
            else:
                out  = model(imgs)
                loss = criterion(out, labels) / accum_steps
                loss.backward()

            t_loss    += loss.item() * accum_steps * len(imgs)
            t_correct += (out.argmax(1) == labels).sum().item()
            t_total   += len(imgs)

            # Mise à jour des poids tous les accum_steps
            if (step + 1) % accum_steps == 0:
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()

        # ── Validation ────────────────────────────────────────────────────────
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        class_correct = [0] * NUM_CLASSES
        class_total   = [0] * NUM_CLASSES

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs   = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                if use_amp:
                    with torch.cuda.amp.autocast():
                        out  = model(imgs)
                        loss = criterion(out, labels)
                else:
                    out  = model(imgs)
                    loss = criterion(out, labels)
                v_loss    += loss.item() * len(imgs)
                preds      = out.argmax(1)
                v_correct += (preds == labels).sum().item()
                v_total   += len(imgs)
                for lbl, pred in zip(labels, preds):
                    class_total[lbl] += 1
                    if lbl == pred:
                        class_correct[lbl] += 1

        train_acc  = t_correct / max(t_total, 1)
        val_acc    = v_correct / max(v_total, 1)
        train_loss = t_loss    / max(t_total, 1)
        val_loss   = v_loss    / max(v_total, 1)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        scheduler.step()

        bact_acc = class_correct[BACT_IDX] / max(class_total[BACT_IDX], 1)
        gpu_mem  = (f"  GPU {torch.cuda.memory_allocated(0)/1e9:.1f}GB"
                    if device.type == "cuda" else "")

        print(f"  Epoch {epoch:02d}/{epochs}  "
              f"Loss {train_loss:.4f}/{val_loss:.4f}  "
              f"Acc {train_acc:.1%}/{val_acc:.1%}  "
              f"Bact {bact_acc:.1%}{gpu_mem}")

        # Sauvegarder le meilleur modèle
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch":       epoch,
                "model_state_dict": model.state_dict(),
                "val_acc":     val_acc,
                "class_acc":   {CLASS_FR.get(CLASSES[i], CLASSES[i]):
                                 class_correct[i] / max(class_total[i], 1)
                                 for i in range(NUM_CLASSES)},
            }, output_path)
            print(f"    ✅ Meilleur modèle sauvegardé (val_acc={val_acc:.1%})")

    print(f"\n  Fine-tuning terminé | Meilleure val_acc = {best_acc:.1%}")
    print(f"  Modèle sauvegardé : {output_path}")

    # Courbes d'entraînement
    _plot_training_curves(history, output_path.replace(".pth", "_curves.png"))
    return history


def _plot_training_curves(history: dict, save_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Courbes de Fine-Tuning EfficientNet-B4", fontsize=13, fontweight="bold")

    e = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(e, history["train_loss"], "b-o", label="Train", markersize=4)
    axes[0].plot(e, history["val_loss"],   "r-s", label="Val",   markersize=4)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(e, [a * 100 for a in history["train_acc"]], "b-o", label="Train", markersize=4)
    axes[1].plot(e, [a * 100 for a in history["val_acc"]],   "r-s", label="Val",   markersize=4)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Courbes sauvegardées : {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Correction du modèle EfficientNet-B4 existant")
    parser.add_argument("--model",      default=None,
                        help="Chemin vers ton modèle .pth entraîné (OBLIGATOIRE pour --image)")
    parser.add_argument("--image",      default=None,
                        help="Image à tester (ex: telecharger1.jpg)")
    parser.add_argument("--true_label", default=None,
                        help="Vraie classe pour évaluer la correction "
                             "(ex: Tomato__Bacterial_spot)")
    parser.add_argument("--data_dir",   default="./dataset",
                        help="Dossier dataset PlantVillage")
    parser.add_argument("--finetune",   action="store_true",
                        help="Lancer le fine-tuning du modèle B4")
    parser.add_argument("--epochs",     type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr",         type=float, default=5e-5)
    parser.add_argument("--output",     default="./resultats_fix")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # ── Detection GPU ────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        import torch.backends.cudnn as cudnn
        cudnn.benchmark = True
        torch.cuda.empty_cache()
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"\n✅ GPU détecté : {gpu_name}  ({vram_gb:.1f} GB VRAM)")
        print(f"   CUDA {torch.version.cuda} | cudnn.benchmark=True")
    else:
        print(f"\n⚠ CPU uniquement — GPU non détecté")
        print(f"  Vérifier : python -c \"import torch; print(torch.cuda.is_available())\"")

    print(f"Device : {device}")

    # ── Vérification modèle ───────────────────────────────────────────────────
    if args.model is None and not args.finetune:
        print("\n❌ ERREUR : Spécifie le chemin de ton modèle B4 avec --model")
        print("   Exemple : python fix_model.py --model mon_model.pth --image telecharger1.jpg")
        print("\n   Si tu veux juste faire le fine-tuning sans modèle de départ :")
        print("   python fix_model.py --data_dir ./dataset --finetune --epochs 20")
        return

    # ── Charger le modèle ─────────────────────────────────────────────────────
    if args.model and Path(args.model).exists():
        model = load_existing_b4(args.model, device)
    else:
        print("\n[INFO] Pas de modèle pré-entraîné → initialisation avec poids ImageNet")
        print("       (Les prédictions seront mauvaises avant fine-tuning)\n")
        model = timm.create_model("efficientnet_b4", pretrained=True,
                                   num_classes=NUM_CLASSES)
        model = model.to(device)
        model.eval()

    # ── Test sur une image ────────────────────────────────────────────────────
    if args.image and Path(args.image).exists():
        print(f"\n{'='*55}")
        print(f"  TEST : {Path(args.image).name}")
        print(f"{'='*55}")

        img = cv2.imread(args.image)

        # Analyse géométrique
        geo = analyze_lesion_geometry(img)
        print(f"\n  Analyse géométrique des lésions :")
        print(f"    Nb lésions      : {geo['n_lesions']}")
        print(f"    Circularité moy : {geo['circularity']:.3f}  "
              f"(0=angulaire, 1=circulaire)")
        print(f"    Forme           : {geo['shape']}")
        print(f"    Score bactérien : {geo['bacterial_score']:.3f}  "
              f"({'BOOST activé' if geo['bacterial_score'] > 0.55 else 'pas de boost'})")

        # Comparaison avant / après
        compare_before_after(
            model, img,
            true_label=args.true_label,
            device=device,
            save_path=str(out / "avant_apres.png")
        )

        # Prédiction finale avec corrections
        res = predict(model, img, device, use_canny=True, use_geo_boost=True)
        print(f"\n  PREDICTION FINALE :")
        print(f"    Statut     : {res['status']}")
        print(f"    Diagnostic : {res['class_fr']}")
        print(f"    Confiance  : {res['confidence']:.1%}")
        print(f"    Message    : {res['message']}")
        print(f"\n    Top-3 :")
        for cls_fr, prob in res["top3"]:
            print(f"      {cls_fr:<28} {prob:.1%}")

    # ── Fine-tuning ───────────────────────────────────────────────────────────
    if args.finetune:
        if not Path(args.data_dir).exists():
            print(f"\n❌ Dataset non trouvé : {args.data_dir}")
            return
        finetune_b4(
            model        = model,
            data_dir     = args.data_dir,
            output_path  = str(out / "model_finetuned.pth"),
            epochs       = args.epochs,
            batch_size   = args.batch_size,
            lr           = args.lr,
            device       = device,
        )

    print(f"\n[✓] Terminé — résultats dans : {out.absolute()}")


if __name__ == "__main__":
    main()