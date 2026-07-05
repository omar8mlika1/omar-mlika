"""
=============================================================================
PARTIE 1 — SEGMENTATION ET SUPPRESSION DE FOND (VERSION CORRIGEE WINDOWS)
=============================================================================
Corrections appliquees :
  - Fix Unicode Windows (cp1252) -> messages ASCII uniquement
  - Fix onnxruntime manquant -> fallback automatique vers HSV
  - GrabCut remplace par HSV (x30 plus rapide sur 11000 images)
  - Traitement multi-thread (4 workers par defaut)

Methodes :
  "hsv"     : Seuillage HSV  -- rapide (~15min/11000 imgs)
  "rembg"   : U2-Net DL     -- precis (~2h, necessite onnxruntime)
  "grabcut" : GrabCut OpenCV -- lent (~8h, deconseille)

Installation minimale :
  pip install opencv-python Pillow tqdm
Pour rembg :
  pip install onnxruntime rembg
=============================================================================
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import logging
from typing import Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---- Fix encodage Windows ----
if sys.platform == "win32":
    import io
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
    except AttributeError:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("segmentation.log", encoding="utf-8")
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# METHODE 1 : HSV (RECOMMANDEE - rapide, efficace sur PlantVillage)
# =============================================================================

def segment_with_hsv(image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segmentation par seuillage HSV.
    Capture vert sain, jaune/brun malade, necrose.
    Vitesse : ~5ms/image.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # Vert sain
    mask_green  = cv2.inRange(hsv, np.array([35, 20, 20]),  np.array([90, 255, 255]))
    # Jaune/brun (symptomes)
    mask_yellow = cv2.inRange(hsv, np.array([10, 20, 20]),  np.array([35, 255, 255]))
    # Necrose
    mask_brown  = cv2.inRange(hsv, np.array([0,  20, 30]),  np.array([20, 180, 180]))

    mask = cv2.bitwise_or(mask_green, mask_yellow)
    mask = cv2.bitwise_or(mask, mask_brown)

    # Nettoyage morphologique
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=3)
    mask    = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open,  iterations=1)

    # Garder le plus grand contour (feuille principale)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        clean = np.zeros_like(mask)
        cv2.drawContours(clean, [max(contours, key=cv2.contourArea)], -1, 255, -1)
        mask = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k_close, iterations=2)

    background = np.full_like(image_bgr, 255)
    mask_3ch   = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    result     = np.where(mask_3ch > 0, image_bgr, background).astype(np.uint8)
    return result, mask


# =============================================================================
# METHODE 2 : rembg / U2-Net
# =============================================================================

def segment_with_rembg(image_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segmentation U2-Net. Necessite : pip install onnxruntime rembg
    Fallback vers HSV si non disponible.
    """
    try:
        from rembg import remove
        from PIL import Image as PILImage

        pil_img    = PILImage.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        output_pil = remove(pil_img)
        output_np  = np.array(output_pil)
        alpha_mask = output_np[:, :, 3]
        background = np.full_like(image_bgr, 255)
        alpha_3ch  = cv2.cvtColor(alpha_mask, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
        foreground = cv2.cvtColor(output_np[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
        result     = (foreground * alpha_3ch + background.astype(np.float32) * (1 - alpha_3ch))
        return result.astype(np.uint8), alpha_mask

    except (ImportError, ModuleNotFoundError):
        logger.warning("rembg/onnxruntime non disponible -> fallback HSV")
        logger.warning("Pour installer rembg : pip install onnxruntime rembg")
        return segment_with_hsv(image_bgr)


# =============================================================================
# METHODE 3 : GrabCut (lent)
# =============================================================================

def segment_with_grabcut(image_bgr: np.ndarray, margin: int = 15) -> Tuple[np.ndarray, np.ndarray]:
    """GrabCut. LENT (~500ms/image). Utiliser HSV pour gros datasets."""
    h, w      = image_bgr.shape[:2]
    rect      = (margin, margin, w - 2 * margin, h - 2 * margin)
    mask      = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(image_bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  k, iterations=1)

    background = np.full_like(image_bgr, 255)
    result     = np.where(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR) > 0,
                          image_bgr, background).astype(np.uint8)
    return result, binary


# =============================================================================
# POST-TRAITEMENT : crop + resize letterbox
# =============================================================================

def crop_and_resize(image_bgr: np.ndarray,
                    mask: np.ndarray,
                    target_size: int = 384,
                    pad_color: int = 255) -> np.ndarray:
    """Extrait la bounding box de la feuille, resize sans distorsion."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return cv2.resize(image_bgr, (target_size, target_size))

    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    pad = int(max(w, h) * 0.05)
    x   = max(0, x - pad)
    y   = max(0, y - pad)
    w   = min(image_bgr.shape[1] - x, w + 2 * pad)
    h   = min(image_bgr.shape[0] - y, h + 2 * pad)

    roi   = image_bgr[y:y + h, x:x + w]
    scale = target_size / max(roi.shape[:2])
    nw, nh = int(roi.shape[1] * scale), int(roi.shape[0] * scale)
    resized = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.full((target_size, target_size, 3), pad_color, dtype=np.uint8)
    canvas[(target_size - nh) // 2:(target_size - nh) // 2 + nh,
           (target_size - nw) // 2:(target_size - nw) // 2 + nw] = resized
    return canvas


# =============================================================================
# WORKER : traitement d'une image
# =============================================================================

def _process_single(args):
    img_path, out_file, seg_fn, target_size = args
    try:
        image = cv2.imread(str(img_path))
        if image is None:
            return False, str(img_path), "Impossible de lire l'image"
        segmented, mask = seg_fn(image)
        final = crop_and_resize(segmented, mask, target_size=target_size)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_file), final)
        return True, str(img_path), None
    except Exception as e:
        return False, str(img_path), str(e)


# =============================================================================
# PIPELINE PRINCIPAL : multi-thread
# =============================================================================

def process_dataset(input_dir: str,
                    output_dir: str,
                    method: str = "hsv",
                    target_size: int = 384,
                    num_workers: int = 4,
                    skip_existing: bool = True):
    """
    Traitement en parallele de tout le dataset.

    Vitesse estimee sur 11000 images (4-core CPU) :
      hsv     : ~15 min
      rembg   : ~2h (GPU) / ~6h (CPU)
      grabcut : ~8h (deconseille)

    skip_existing=True : reprend ou le traitement s'est arrete.
    """
    input_path  = Path(input_dir)
    output_path = Path(output_dir)
    extensions  = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}

    # Verification rembg
    if method == "rembg":
        try:
            import onnxruntime
            from rembg import remove
            logger.info("rembg (U2-Net) disponible")
        except (ImportError, ModuleNotFoundError) as e:
            logger.warning(f"rembg/onnxruntime indisponible : {e}")
            logger.warning("Installer avec : pip install onnxruntime rembg")
            logger.warning("Basculement vers methode HSV")
            method = "hsv"

    seg_fn = {"hsv": segment_with_hsv,
              "rembg": segment_with_rembg,
              "grabcut": segment_with_grabcut}[method]

    all_images = [p for p in input_path.rglob("*") if p.suffix.lower() in extensions]
    logger.info(f"Images trouvees  : {len(all_images)}")
    logger.info(f"Methode          : {method}")
    logger.info(f"Workers          : {num_workers}")
    logger.info(f"Taille sortie    : {target_size}x{target_size}")

    # Filtrage des images deja traitees
    tasks = []
    skipped = 0
    for img_path in all_images:
        out_file = output_path / img_path.relative_to(input_path)
        if skip_existing and out_file.exists():
            skipped += 1
            continue
        tasks.append((img_path, out_file, seg_fn, target_size))

    if skipped:
        logger.info(f"Deja traitees    : {skipped} (ignorees)")
    if not tasks:
        logger.info("Toutes les images sont deja segmentees.")
        return len(all_images), 0

    logger.info(f"A traiter        : {len(tasks)}")

    success, errors = 0, 0
    error_log = []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_process_single, t): t for t in tasks}
        pbar = tqdm(as_completed(futures), total=len(tasks), desc="Segmentation",
                    unit="img", ncols=80)
        for future in pbar:
            ok, path, err = future.result()
            if ok:
                success += 1
            else:
                errors += 1
                error_log.append(f"{path}: {err}")
                if errors <= 3:
                    logger.error(f"Erreur: {err}")
            pbar.set_postfix(ok=success, err=errors, refresh=False)

    logger.info(f"Termine : {success+skipped}/{len(all_images)} traitees | {errors} erreurs")
    logger.info(f"Sortie  : {output_dir}")

    if error_log:
        err_path = Path(output_dir).parent / "segmentation_errors.txt"
        err_path.parent.mkdir(parents=True, exist_ok=True)
        with open(err_path, "w", encoding="utf-8") as f:
            f.write("\n".join(error_log))

    return success, errors


# =============================================================================
# USAGE DIRECT
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Segmentation feuilles de tomate")
    parser.add_argument("--input",   required=True,  help="Dossier images brutes")
    parser.add_argument("--output",  required=True,  help="Dossier images segmentees")
    parser.add_argument("--method",  default="hsv",
                        choices=["hsv", "rembg", "grabcut"],
                        help="Methode (hsv recommande, default: hsv)")
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--size",    default=384, type=int)
    args = parser.parse_args()

    process_dataset(
        input_dir=args.input,
        output_dir=args.output,
        method=args.method,
        target_size=args.size,
        num_workers=args.workers,
        skip_existing=True
    )