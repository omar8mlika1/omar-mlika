"""
=============================================================================
  CORRECTION DU MODELE EfficientNet-B4 — MULTI-PLANTES (générique)
=============================================================================
  Ce script détecte automatiquement les classes (plante + maladie) à partir
  des noms de dossiers de ton dataset. Tu peux donc l'utiliser pour :
  Tomate, Pomme de terre, Poivron/Piment, Pomme, Olive, Oignon, Maïs, Vigne,
  Cerise, Pêche, Orange, Fraise, Courge, Soja, Framboise, Myrtille... ou
  n'importe quelle autre plante, du moment que ton dataset est organisé en
  un dossier par classe :

      dataset/
        Olive___Peacock_spot/
        Olive___healthy/
        Onion___Purple_blotch/
        Onion___healthy/
        Apple___Scab/
        Apple___Black_rot/
        Pepper___Bacterial_spot/
        Tomato___Late_blight/
        Potato___Early_blight/
        ...

  UTILISATION :
    # Construire la liste des classes + tester une image
    python fix_model_universal.py --model ton_model.pth --data_dir ./dataset --image telecharger1.jpg

    # Fine-tuning
    python fix_model_universal.py --model ton_model.pth --data_dir ./dataset --finetune

    # Réutiliser un classes.json déjà généré (sans redonner --data_dir)
    python fix_model_universal.py --model ton_model.pth --classes_file ./resultats_fix/classes.json --image test.jpg

  IMPORTANT :
    - L'ORDRE des classes doit être identique entre l'entraînement et
      l'inférence. Ce script trie toujours les dossiers par ordre
      alphabétique et sauvegarde cet ordre dans classes.json — utilise
      toujours le même classes.json pour un modèle donné.
    - Si tu changes de dataset (ajoutes/retires une plante), le nombre de
      classes change → la tête de classification devra être ré-entraînée
      (le backbone, lui, reste réutilisable).
=============================================================================
"""

import argparse
import json
import re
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
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALB = True
except ImportError:
    HAS_ALB = False
    print("[WARN] albumentations non installe : pip install albumentations")

IMG_SIZE     = 224
CONF_ACCEPT  = 0.65
CONF_WARN    = 0.45
IMG_EXTS     = ("*.jpg", "*.jpeg", "*.png")

# Ces trois variables sont fixées dynamiquement par setup_classes() une fois
# que le dataset (ou classes.json) a été lu — voir main().
CLASSES      = []
CLASS_FR     = {}
NUM_CLASSES  = 0


# ─────────────────────────────────────────────────────────────────────────────
#  0. DECOUVERTE AUTOMATIQUE DES CLASSES + TRADUCTION FR HEURISTIQUE
# ─────────────────────────────────────────────────────────────────────────────

CROP_FR = {
    "apple": "Pomme", "pepper": "Poivron", "bell": "Poivron",
    "potato": "Pomme de terre", "tomato": "Tomate", "olive": "Olive",
    "onion": "Oignon", "corn": "Mais", "maize": "Mais",
    "grape": "Vigne", "cherry": "Cerise", "peach": "Peche",
    "orange": "Orange", "strawberry": "Fraise", "squash": "Courge",
    "soybean": "Soja", "raspberry": "Framboise", "blueberry": "Myrtille",
    "cucumber": "Concombre", "cabbage": "Chou", "cotton": "Coton",
    "rice": "Riz", "wheat": "Ble", "banana": "Banane", "mango": "Mangue",
    "citrus": "Agrume", "coffee": "Cafe", "sugarcane": "Canne a sucre",
    "watermelon": "Pasteque", "carrot": "Carotte", "garlic": "Ail",
}

DISEASE_FR = {
    "healthy": "Saine",
    "early_blight": "Alternariose Precoce",
    "late_blight": "Mildiou",
    "bacterial_spot": "Tache Bacterienne",
    "leaf_mold": "Moisissure des Feuilles",
    "septoria_leaf_spot": "Septoriose",
    "two_spotted_spider_mite": "Acariens",
    "spider_mites": "Acariens",
    "target_spot": "Tache Cible",
    "yellow_leaf_curl_virus": "Virus Enroulement Jaune",
    "mosaic_virus": "Virus Mosaique",
    "mosaic": "Mosaique",
    "scab": "Tavelure",
    "black_rot": "Pourriture Noire",
    "cedar_apple_rust": "Rouille du Genevrier",
    "rust": "Rouille",
    "common_rust": "Rouille Commune",
    "powdery_mildew": "Oidium",
    "downy_mildew": "Mildiou Duveteux",
    "gray_leaf_spot": "Tache Grise",
    "cercospora_leaf_spot": "Cercosporiose",
    "northern_leaf_blight": "Helminthosporiose",
    "esca": "Esca (Black Measles)",
    "leaf_blight": "Brulure des Feuilles",
    "haunglongbing": "Huanglongbing (Greening)",
    "citrus_greening": "Huanglongbing (Greening)",
    "leaf_scorch": "Brulure des Feuilles",
    "peacock_spot": "Oeil de Paon",
    "anthracnose": "Anthracnose",
    "canker": "Chancre",
    "purple_blotch": "Tache Pourpre",
    "smut": "Charbon",
    "wilt": "Fletrissement",
    "leaf_curl": "Enroulement des Feuilles",
    "botrytis": "Pourriture Grise (Botrytis)",
    "sooty_mold": "Fumagine",
}


def discover_classes(data_dir: str) -> list:
    """
    Liste les dossiers de data_dir contenant au moins une image.
    Retourne une liste TRIEE (ordre alphabétique) = ordre stable des classes.
    """
    root = Path(data_dir)
    classes = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if any(d.glob(ext) for ext in IMG_EXTS):
            classes.append(d.name)
    return classes


def auto_translate(cls_en: str) -> str:
    """
    Traduit un nom de dossier/classe (ex: 'Olive___Peacock_spot',
    'Potato___Early_blight') en libellé français lisible, par mots-clés.
    Si aucun mot n'est reconnu, renvoie le nom nettoyé (underscores → espaces).
    """
    norm = re.sub(r"_+", "_", cls_en.strip("_")).lower()
    parts = re.split(r"_{2,}", cls_en.strip("_"))  # sépare Plante / Maladie sur "__" ou "___"
    crop_raw = parts[0].lower() if parts else ""
    disease_raw = "_".join(parts[1:]).lower() if len(parts) > 1 else ""

    crop_fr = None
    for key, val in CROP_FR.items():
        if key in crop_raw:
            crop_fr = val
            break
    if crop_fr is None:
        crop_fr = parts[0].replace("_", " ").strip().title() if parts else ""

    disease_fr = None
    if disease_raw:
        for key, val in DISEASE_FR.items():
            if key in disease_raw:
                disease_fr = val
                break
        if disease_fr is None:
            disease_fr = disease_raw.replace("_", " ").strip().title()

    if disease_fr:
        return f"{crop_fr} - {disease_fr}"
    return crop_fr or cls_en.replace("_", " ")


def setup_classes(classes: list):
    """Fixe les variables globales CLASSES / CLASS_FR / NUM_CLASSES."""
    global CLASSES, CLASS_FR, NUM_CLASSES
    CLASSES = list(classes)
    CLASS_FR = {c: auto_translate(c) for c in CLASSES}
    NUM_CLASSES = len(CLASSES)
    print(f"\n[CLASSES] {NUM_CLASSES} classes détectées :")
    for c in CLASSES:
        print(f"    {c:<45} → {CLASS_FR[c]}")


def save_classes(path: str):
    Path(path).write_text(json.dumps(CLASSES, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  ✅ Liste des classes sauvegardée : {path}")


def load_classes(path: str) -> list:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ─────────────────────────────────────────────────────────────────────────────
#  1. CHARGER TON MODELE B4 EXISTANT
# ─────────────────────────────────────────────────────────────────────────────

def load_existing_b4(model_path: str, device="cpu") -> nn.Module:
    """
    Charge le modèle EfficientNet-B4.
    Détecte automatiquement si sauvegardé avec torchvision ou timm.
    Adapte la tête de classification à NUM_CLASSES (variable globale,
    fixée par setup_classes() avant l'appel à cette fonction).
    """
    print(f"\n[LOAD] Chargement du modèle : {model_path}")

    checkpoint = torch.load(model_path, map_location=device)

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        model = checkpoint.to(device)
        model.eval()
        print(f"  ✅ Modèle chargé directement (objet complet)")
        return model

    sample_keys = list(state_dict.keys())[:5]
    is_torchvision = any("features." in k for k in sample_keys)
    is_timm        = any("conv_stem" in k or "blocks." in k for k in sample_keys)

    detected_classes = NUM_CLASSES
    for key in reversed(list(state_dict.keys())):
        if "bias" in key and ("classifier" in key or "fc" in key or "head" in key):
            detected_classes = state_dict[key].shape[0]
            break

    if detected_classes != NUM_CLASSES:
        print(f"  ⚠ Checkpoint entraîné sur {detected_classes} classes "
              f"(attendu {NUM_CLASSES} avec ton dataset actuel)")
        print(f"  → Le backbone (features génériques) sera réutilisé, "
              f"la tête sera réinitialisée pour {NUM_CLASSES} classes")
        print(f"  ⚠ Il faudra fine-tuner (--finetune) avant que les prédictions "
              f"soient fiables sur les nouvelles classes.")

    print(f"  Origine détectée : {'torchvision' if is_torchvision else 'timm' if is_timm else 'inconnu'}")

    if is_torchvision:
        from torchvision import models
        model = models.efficientnet_b4(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, 512),
            nn.SiLU(),
            nn.Dropout(p=0.15),
            nn.Linear(512, NUM_CLASSES)
        )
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

    n_missing, n_unexpected = len(missing), len(unexpected)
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
#  2. PREPROCESSING CORRIGE (HSV + Canny) — générique, indépendant de la plante
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_image(image_bgr: np.ndarray, size: int = IMG_SIZE) -> torch.Tensor:
    img = cv2.resize(image_bgr, (size, size))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)

    edge_mask = edges > 0
    img_enhanced = img_rgb.astype(np.float32) / 255.0
    for c in range(3):
        img_enhanced[:, :, c] = np.where(
            edge_mask, img_enhanced[:, :, c] * 0.55, img_enhanced[:, :, c]
        )

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_norm = (img_enhanced - mean) / std
    tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).float().unsqueeze(0)
    return tensor


# ─────────────────────────────────────────────────────────────────────────────
#  3. ANALYSE GEOMETRIQUE DES LESIONS (informative uniquement, toutes plantes)
# ─────────────────────────────────────────────────────────────────────────────

def analyze_lesion_geometry(image_bgr: np.ndarray) -> dict:
    """
    Extrait des features géométriques génériques des lésions (nombre,
    circularité, nombre de sommets). PUREMENT INFORMATIF : aucun boost
    automatique n'est appliqué sur une classe précise, car avec un nombre
    de plantes/maladies arbitraire il n'y a pas de règle universelle valable.
    Utilise ces valeurs toi-même dans predict() si tu veux ajouter une règle
    spécifique à une paire plante/maladie que tu connais bien.
    """
    img  = cv2.resize(image_bgr, (380, 380))
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    m1 = cv2.inRange(hsv, np.array([0,  20, 15]), np.array([25, 255, 190]))
    m2 = cv2.inRange(hsv, np.array([0,   0,  0]), np.array([180, 80,  60]))
    mask = cv2.bitwise_or(m1, m2)

    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k * 3)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 60]

    result = {"n_lesions": 0, "circularity": 0.5, "n_vertices_mean": 5.0, "shape": "inconnu"}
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
    shape = ("CIRCULAIRE" if circ_mean > 0.65
             else "ANGULAIRE/IRREGULIER" if circ_mean < 0.45
             else "MIXTE")

    result.update({
        "n_lesions": len(contours),
        "circularity": round(circ_mean, 3),
        "n_vertices_mean": round(vert_mean, 1),
        "shape": shape,
    })
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  4. PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

def predict(model: nn.Module, image_bgr: np.ndarray, device: str = "cpu",
            use_canny: bool = True,
            conf_accept: float = CONF_ACCEPT, conf_warn: float = CONF_WARN) -> dict:
    model.eval()

    if use_canny:
        tensor = preprocess_image(image_bgr, size=IMG_SIZE).to(device)
    else:
        img = cv2.resize(image_bgr, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])
        img = (img - mean) / std
        tensor = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor).squeeze(0)
        probs = F.softmax(logits, dim=0).cpu().numpy()

    geo = analyze_lesion_geometry(image_bgr)

    pred_idx   = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    pred_en    = CLASSES[pred_idx]
    pred_fr    = CLASS_FR.get(pred_en, pred_en)

    top3 = [(CLASS_FR.get(CLASSES[i], CLASSES[i]), float(probs[i]))
            for i in np.argsort(probs)[-3:][::-1]]

    if confidence >= conf_accept:
        status, message = "CONFIRME ✅", f"Diagnostic : {pred_fr}  ({confidence:.1%})"
    elif confidence >= conf_warn:
        status = "INCERTAIN ⚠"
        message = (f"Possible : {pred_fr} ({confidence:.1%}) "
                   f"| Aussi possible : {top3[1][0]} ({top3[1][1]:.1%})")
    else:
        status, message = "REJETE ❌", "Confiance trop faible — image trop floue ou mal cadrée"

    return {
        "status": status, "class_en": pred_en, "class_fr": pred_fr,
        "confidence": confidence, "message": message, "top3": top3,
        "probs": {CLASS_FR.get(c, c): round(float(p), 4) for c, p in zip(CLASSES, probs)},
        "geo": geo,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  5. COMPARAISON AVANT / APRES
# ─────────────────────────────────────────────────────────────────────────────

def compare_before_after(model, image_bgr, true_label=None, device="cpu",
                          save_path="compare_before_after.png"):
    res_before = predict(model, image_bgr, device, use_canny=False)
    res_after  = predict(model, image_bgr, device, use_canny=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    true_fr = CLASS_FR.get(true_label, true_label) if true_label else "Non fourni"
    fig.suptitle(f"Comparaison Avant / Après\nVérité terrain : {true_fr}",
                 fontsize=14, fontweight="bold")

    img_rgb = cv2.cvtColor(cv2.resize(image_bgr, (380, 380)), cv2.COLOR_BGR2RGB)
    axes[0].imshow(img_rgb); axes[0].set_title("Image originale", fontsize=12); axes[0].axis("off")

    _plot_probs_bar(axes[1], res_before, "AVANT (preprocessing original)", true_label)
    _plot_probs_bar(axes[2], res_after,  "APRES (HSV+Canny)", true_label)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Sauvegardé : {save_path}")

    print(f"\n  {'':30} {'AVANT':>25}   {'APRES':>25}")
    print(f"  {'-'*80}")
    print(f"  {'Prédiction':<30} {res_before['class_fr']:>25}   {res_after['class_fr']:>25}")
    print(f"  {'Confiance':<30} {res_before['confidence']:>24.1%}   {res_after['confidence']:>24.1%}")
    print(f"  {'Statut':<30} {res_before['status']:>25}   {res_after['status']:>25}")
    if true_label:
        ok_before = "✅ CORRECT" if res_before["class_en"] == true_label else "❌ ERREUR"
        ok_after  = "✅ CORRECT" if res_after["class_en"]  == true_label else "❌ ERREUR"
        print(f"  {'Résultat':<30} {ok_before:>25}   {ok_after:>25}")
    return res_before, res_after


def _plot_probs_bar(ax, result, title, true_label=None):
    probs = result["probs"]
    # n'affiche que le top 10 pour rester lisible avec beaucoup de classes
    items = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:10]
    labels = [k[:22] for k, _ in items]
    values = [v for _, v in items]

    colors = []
    for cls_fr, _ in items:
        cls_en = next((k for k, v2 in CLASS_FR.items() if v2 == cls_fr), None)
        if cls_en == true_label:
            colors.append("#2E7D32")
        elif cls_fr == result["class_fr"]:
            colors.append("#D32F2F" if cls_en != true_label else "#2E7D32")
        else:
            colors.append("#90A4AE")

    bars = ax.barh(labels, values, color=colors, edgecolor="white")
    ax.axvline(CONF_ACCEPT, color="green", linestyle="--", linewidth=1.5,
               label=f"Seuil confiance ({CONF_ACCEPT:.0%})")
    ax.axvline(CONF_WARN, color="orange", linestyle=":", linewidth=1.5,
               label=f"Seuil rejet ({CONF_WARN:.0%})")
    ax.set_xlim(0, 1.05); ax.set_xlabel("Probabilité")
    ax.set_title(f"{title}\n→ {result['class_fr']}  ({result['confidence']:.1%})",
                 fontsize=10, fontweight="bold")
    ax.bar_label(bars, fmt="%.1%", padding=3, fontsize=7)
    ax.legend(fontsize=7); ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()


# ─────────────────────────────────────────────────────────────────────────────
#  6. DATASET (multi-plantes, correspondance directe dossier == classe)
# ─────────────────────────────────────────────────────────────────────────────

class MultiPlantDataset(Dataset):
    def __init__(self, data_dir: str, split: str = "train", augment_terrain: bool = True):
        self.data_dir = Path(data_dir)
        self.split = split
        self.augment = augment_terrain and split == "train" and HAS_ALB
        self.class_to_idx = {c: i for i, c in enumerate(CLASSES)}
        self.images, self.labels = self._load_paths()

        if HAS_ALB:
            if self.augment:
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
                    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=360, p=0.75),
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
                    A.CoarseDropout(max_holes=8, max_height=35, max_width=35, fill_value=0, p=0.30),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ])
            else:
                self.transform = A.Compose([
                    A.Resize(IMG_SIZE, IMG_SIZE),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ])

    def _load_paths(self):
        images, labels = [], []
        for cls_name, cls_idx in self.class_to_idx.items():
            dir_path = self.data_dir / cls_name
            if not dir_path.is_dir():
                print(f"  [SKIP] Dossier manquant pour la classe : {cls_name}")
                continue
            imgs = []
            for ext in IMG_EXTS:
                imgs.extend(dir_path.glob(ext))
            print(f"  ✅ {cls_name:<45} → {CLASS_FR.get(cls_name, cls_name)} ({len(imgs)} imgs)")
            for p in imgs:
                images.append(str(p))
                labels.append(cls_idx)

        np.random.seed(42)
        idx_arr = np.arange(len(images))
        np.random.shuffle(idx_arr)
        cut = int(len(idx_arr) * 0.2)
        val_idx, train_idx = idx_arr[:cut], idx_arr[cut:]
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
#  7. FINE-TUNING
# ─────────────────────────────────────────────────────────────────────────────

def finetune_b4(model, data_dir, output_path="model_finetuned.pth",
                 epochs=10, batch_size=16, lr=5e-5, device=None):
    import platform
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    n_workers = 0 if platform.system() == "Windows" else 2
    use_pin = device.type == "cuda"

    print(f"\n{'='*55}\n  FINE-TUNING EfficientNet-B4 ({NUM_CLASSES} classes)")
    print(f"  Epochs {epochs} | LR {lr} | Device {device} "
          f"{'✅ GPU' if device.type=='cuda' else '⚠ CPU (lent)'}")
    print(f"{'='*55}")

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        max_batch = int(vram_gb * 3.5)
        if batch_size > max_batch:
            print(f"  ⚠ batch_size={batch_size} trop grand pour {vram_gb:.1f}GB VRAM → {max_batch}")
            batch_size = max_batch

    accum_steps = max(1, 32 // batch_size)
    print(f"  Batch effectif : {batch_size} x {accum_steps} accum | AMP={use_amp}")

    train_ds = MultiPlantDataset(data_dir, split="train", augment_terrain=True)
    val_ds   = MultiPlantDataset(data_dir, split="val",   augment_terrain=False)
    print(f"  Train : {len(train_ds)} images | Val : {len(val_ds)} images")

    if len(train_ds) == 0:
        print("\n❌ Dataset vide — vérifiez --data_dir et la structure des dossiers")
        return

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=n_workers, pin_memory=use_pin)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                               num_workers=n_workers, pin_memory=use_pin)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    backbone_params = [p for n, p in model.named_parameters() if "classifier" not in n and "fc" not in n]
    head_params     = [p for n, p in model.named_parameters() if "classifier" in n or "fc" in n]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr},
        {"params": head_params, "lr": lr * 5},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr / 10)

    best_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        optimizer.zero_grad()

        for step, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if use_amp:
                with torch.cuda.amp.autocast():
                    out = model(imgs); loss = criterion(out, labels) / accum_steps
                scaler.scale(loss).backward()
            else:
                out = model(imgs); loss = criterion(out, labels) / accum_steps
                loss.backward()

            t_loss += loss.item() * accum_steps * len(imgs)
            t_correct += (out.argmax(1) == labels).sum().item()
            t_total += len(imgs)

            if (step + 1) % accum_steps == 0:
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer); scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()

        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                if use_amp:
                    with torch.cuda.amp.autocast():
                        out = model(imgs); loss = criterion(out, labels)
                else:
                    out = model(imgs); loss = criterion(out, labels)
                v_loss += loss.item() * len(imgs)
                v_correct += (out.argmax(1) == labels).sum().item()
                v_total += len(imgs)

        train_acc, val_acc = t_correct / max(t_total, 1), v_correct / max(v_total, 1)
        train_loss, val_loss = t_loss / max(t_total, 1), v_loss / max(v_total, 1)
        history["train_loss"].append(train_loss); history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss); history["val_acc"].append(val_acc)
        scheduler.step()

        print(f"  Epoch {epoch:02d}/{epochs}  Loss {train_loss:.4f}/{val_loss:.4f}  "
              f"Acc {train_acc:.1%}/{val_acc:.1%}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "val_acc": val_acc, "classes": CLASSES}, output_path)
            print(f"    ✅ Meilleur modèle sauvegardé (val_acc={val_acc:.1%})")

    print(f"\n  Fine-tuning terminé | Meilleure val_acc = {best_acc:.1%}")
    _plot_training_curves(history, output_path.replace(".pth", "_curves.png"))
    return history


def _plot_training_curves(history, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Courbes de Fine-Tuning EfficientNet-B4", fontsize=13, fontweight="bold")
    e = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(e, history["train_loss"], "b-o", label="Train", markersize=4)
    axes[0].plot(e, history["val_loss"], "r-s", label="Val", markersize=4)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(e, [a*100 for a in history["train_acc"]], "b-o", label="Train", markersize=4)
    axes[1].plot(e, [a*100 for a in history["val_acc"]], "r-s", label="Val", markersize=4)
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=130, bbox_inches="tight"); plt.close()
    print(f"  Courbes sauvegardées : {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Correction B4 — multi-plantes générique")
    parser.add_argument("--model", default=None, help="Chemin vers ton modèle .pth")
    parser.add_argument("--image", default=None, help="Image à tester")
    parser.add_argument("--true_label", default=None, help="Vraie classe (nom exact du dossier)")
    parser.add_argument("--data_dir", default=None,
                        help="Dossier dataset (un sous-dossier par classe, ex: Olive___healthy)")
    parser.add_argument("--classes_file", default=None,
                        help="classes.json déjà généré (pour ré-utiliser l'ordre exact des classes)")
    parser.add_argument("--finetune", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--output", default="./resultats_fix")
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        import torch.backends.cudnn as cudnn
        cudnn.benchmark = True
        torch.cuda.empty_cache()
        print(f"\n✅ GPU détecté : {torch.cuda.get_device_name(0)}")
    else:
        print(f"\n⚠ CPU uniquement — GPU non détecté")
    print(f"Device : {device}")

    # ── Etablir la liste des classes ─────────────────────────────────────────
    if args.classes_file and Path(args.classes_file).exists():
        setup_classes(load_classes(args.classes_file))
    elif args.data_dir and Path(args.data_dir).exists():
        discovered = discover_classes(args.data_dir)
        if not discovered:
            print(f"\n❌ Aucune classe détectée dans {args.data_dir} "
                  f"(vérifie qu'il y a des sous-dossiers avec des .jpg/.png)")
            return
        setup_classes(discovered)
        save_classes(str(out / "classes.json"))
    else:
        print("\n❌ ERREUR : fournis --data_dir (pour détecter les classes) "
              "ou --classes_file (classes.json existant)")
        return

    if args.model is None and not args.finetune:
        print("\n❌ ERREUR : Spécifie --model pour tester une image, "
              "ou utilise --finetune pour entraîner.")
        return

    if args.model and Path(args.model).exists():
        model = load_existing_b4(args.model, device)
    else:
        print("\n[INFO] Pas de modèle pré-entraîné → poids ImageNet (prédictions"
              " mauvaises avant fine-tuning)\n")
        model = timm.create_model("efficientnet_b4", pretrained=True, num_classes=NUM_CLASSES)
        model = model.to(device); model.eval()

    if args.image and Path(args.image).exists():
        print(f"\n{'='*55}\n  TEST : {Path(args.image).name}\n{'='*55}")
        img = cv2.imread(args.image)

        geo = analyze_lesion_geometry(img)
        print(f"\n  Analyse géométrique (informative) :")
        print(f"    Nb lésions      : {geo['n_lesions']}")
        print(f"    Circularité moy : {geo['circularity']:.3f}")
        print(f"    Forme           : {geo['shape']}")

        compare_before_after(model, img, true_label=args.true_label, device=device,
                              save_path=str(out / "avant_apres.png"))

        res = predict(model, img, device, use_canny=True)
        print(f"\n  PREDICTION FINALE :")
        print(f"    Statut     : {res['status']}")
        print(f"    Diagnostic : {res['class_fr']}")
        print(f"    Confiance  : {res['confidence']:.1%}")
        print(f"    Message    : {res['message']}")
        print(f"\n    Top-3 :")
        for cls_fr, prob in res["top3"]:
            print(f"      {cls_fr:<28} {prob:.1%}")

    if args.finetune:
        if not args.data_dir:
            print("\n❌ --finetune nécessite --data_dir")
            return
        finetune_b4(model=model, data_dir=args.data_dir,
                    output_path=str(out / "model_finetuned.pth"),
                    epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=device)

    print(f"\n[✓] Terminé — résultats dans : {out.absolute()}")


if __name__ == "__main__":
    main()
