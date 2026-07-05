"""
=============================================================================
PARTIE 3 — MODÈLE EFFICIENTNET-B4 + ENTRAÎNEMENT COMPLET (MULTI-PLANTES)
=============================================================================
Objectif : Fine-tuning supervisé d'EfficientNet-B4 pré-entraîné ImageNet
           pour la classification des maladies de feuilles — dataset
           multi-plantes (tomate, pomme de terre, poivron, pomme, olive,
           oignon, ou toute autre plante ajoutée dans ./dataset).

Stratégie : Transfer learning en 2 phases
  Phase A : Entraîner seulement le classifieur (backbone gelé) — 5 époques
  Phase B : Dégeler et fine-tuner tout le réseau — 30 époques

Références :
  - Tan & Le (2019) EfficientNet : https://arxiv.org/abs/1905.11946
  - He et al. (2019) Bag of Tricks : https://arxiv.org/abs/1812.01187
  - Loshchilov & Hutter (2017) CosineAnnealingLR : https://arxiv.org/abs/1608.03983

Installation :
  pip install torch torchvision tqdm pillow

CHANGEMENT PAR RAPPORT A LA VERSION TOMATE :
  - CONFIG["data_dir"] pointe maintenant vers "./dataset" (structure
    Crop___Disease générique, voir part2_dataset.py)
  - CONFIG["num_classes"] n'est qu'une valeur d'AFFICHAGE par défaut : elle
    est de toute façon écrasée par metadata["num_classes"] (ligne
    `cfg["num_classes"] = metadata["num_classes"]` dans train()), qui vient
    du nombre de sous-dossiers réellement détectés dans data_dir. Donc si tu
    ajoutes/retires une plante, AUCUNE modification de code n'est requise ici.
=============================================================================
"""

import os
import time
import copy
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchvision import models
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# =============================================================================
# CONFIGURATION GÉNÉRALE
# =============================================================================

CONFIG = {
    # Données
    "data_dir":       "./dataset",          # ← structure Crop___Disease (multi-plantes)
    "output_dir":     "runs/efficientnet_b4_multiplantes",
    "num_classes":    None,                 # ← valeur réelle auto-détectée, voir note ci-dessus

    # Entraînement
    "batch_size":     32,           # 32 pour GPU 8GB / 64 pour GPU 16GB+
    "num_workers":    0,            # 0 sur Windows (évite les erreurs DataLoader)
    "seed":           42,

    # Phase A : classifieur seul
    "phase_a_epochs": 5,
    "phase_a_lr":     1e-3,

    # Phase B : fine-tuning complet
    "phase_b_epochs": 40,
    "phase_b_lr":     1e-4,
    "phase_b_lr_backbone": 1e-5,

    # Régularisation
    "weight_decay":   1e-4,
    "dropout":        0.3,
    "label_smoothing": 0.1,

    # Early stopping
    "patience":       10,
    "min_delta":      1e-4,

    # Précision mixte — activée automatiquement si GPU disponible
    "use_amp":        True,
}


# =============================================================================
# DÉFINITION DU MODÈLE
# =============================================================================

def build_model(num_classes: int,
                dropout: float = 0.3,
                pretrained: bool = True) -> nn.Module:
    """
    Construit EfficientNet-B4 avec une tête de classification personnalisée.

    Architecture de la tête :
        AdaptiveAvgPool2d → Dropout → Linear(1792, 512) → SiLU → Dropout → Linear(512, num_classes)

    Paramètres
    ----------
    num_classes : int   — nombre de maladies/plantes à classifier (auto-détecté par part2_dataset.py)
    dropout     : float — taux de dropout (défaut: 0.3)
    pretrained  : bool  — charger les poids ImageNet

    Retourne
    --------
    model : nn.Module
    """
    weights = models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b4(weights=weights)

    in_features = model.classifier[1].in_features  # 1792

    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, 512),
        nn.SiLU(),                           # Activation native d'EfficientNet
        nn.Dropout(p=dropout / 2),
        nn.Linear(512, num_classes)
    )

    logger.info(f"EfficientNet-B4 chargé | in_features={in_features} | classes={num_classes}")
    logger.info(f"Paramètres totaux : {count_parameters(model):,}")

    return model


def freeze_backbone(model: nn.Module):
    """Gèle toutes les couches sauf le classifieur (Phase A)."""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Phase A — Backbone gelé | Paramètres entraînables : {trainable:,}")


def unfreeze_all(model: nn.Module):
    """Dégèle tout le réseau (Phase B)."""
    for param in model.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Phase B — Backbone dégelé | Paramètres entraînables : {trainable:,}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# =============================================================================
# FONCTIONS D'ENTRAÎNEMENT ET VALIDATION
# =============================================================================

def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    """
    Une époque d'entraînement avec précision mixte optionnelle (AMP).
    Retourne : (loss_moyenne, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="  Train", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100.*correct/total:.1f}%")

    epoch_loss = running_loss / total
    epoch_acc  = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """
    Évaluation sur validation ou test.
    Retourne : (loss_moyenne, accuracy)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    use_amp = device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if use_amp:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


# =============================================================================
# BOUCLE D'ENTRAÎNEMENT PRINCIPALE
# =============================================================================

def train(loaders: dict,
          metadata: dict,
          config: dict = None) -> nn.Module:
    """
    Entraînement complet en 2 phases avec early stopping et sauvegarde du meilleur modèle.

    Paramètres
    ----------
    loaders  : dict  — {"train": DataLoader, "val": DataLoader, "test": DataLoader}
    metadata : dict  — classes, class_to_idx, class_weights, num_classes
    config   : dict  — hyperparamètres (utilise CONFIG global si None)

    Retourne
    --------
    best_model : nn.Module — meilleur modèle selon val accuracy
    """
    cfg = config or CONFIG
    cfg["num_classes"] = metadata["num_classes"]   # ← toujours la source de vérité

    torch.manual_seed(cfg["seed"])
    device = cfg.get("device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    if device.type == "cuda":
        import torch.backends.cudnn as cudnn
        cudnn.benchmark = True
        torch.cuda.empty_cache()

        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"✅ GPU : {gpu_name}  ({vram_gb:.1f} GB VRAM)")
        logger.info(f"   CUDA {torch.version.cuda} | AMP={cfg['use_amp']} | "
                    f"cudnn.benchmark=True")
        rec = 64 if vram_gb >= 16 else 32 if vram_gb >= 8 else 16
        if cfg["batch_size"] != rec:
            logger.info(f"   💡 batch_size={cfg['batch_size']} "
                        f"(recommandé pour {vram_gb:.0f}GB : {rec})")
    else:
        logger.warning("⚠ CPU détecté — entraînement très lent")
        logger.warning("  Vérifier : pip install torch --index-url "
                       "https://download.pytorch.org/whl/cu121")

    logger.info(f"Device : {device}")
    logger.info(f"Classes détectées ({metadata['num_classes']}) : "
                f"{', '.join(metadata['classes'][:8])}"
                f"{' ...' if metadata['num_classes'] > 8 else ''}")

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config.json", "w") as f:
        json.dump({k: str(v) if not isinstance(v, (int, float, bool, str)) else v
                   for k, v in cfg.items()}, f, indent=2)

    # Sauvegarde des classes à côté du modèle — indispensable pour l'inférence
    with open(output_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump(metadata["classes"], f, ensure_ascii=False, indent=2)

    model = build_model(
        num_classes=cfg["num_classes"],
        dropout=cfg["dropout"],
        pretrained=True
    ).to(device)

    class_weights = metadata["class_weights"].to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=cfg["label_smoothing"]
    )

    scaler = torch.amp.GradScaler('cuda') if cfg["use_amp"] and device.type == "cuda" else None

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0

    # =========================================================================
    # PHASE A : Entraînement du classifieur seul (backbone gelé)
    # =========================================================================
    logger.info("\n" + "="*60)
    logger.info("PHASE A — Classifieur seul (backbone gelé)")
    logger.info("="*60)

    freeze_backbone(model)

    optimizer_a = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["phase_a_lr"],
        weight_decay=cfg["weight_decay"]
    )
    scheduler_a = CosineAnnealingLR(optimizer_a, T_max=cfg["phase_a_epochs"])

    for epoch in range(cfg["phase_a_epochs"]):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer_a, device, scaler
        )
        val_loss, val_acc = evaluate(model, loaders["val"], criterion, device)
        scheduler_a.step()

        dt = time.time() - t0
        current_lr = optimizer_a.param_groups[0]["lr"]

        gpu_mem = (f" | GPU {torch.cuda.memory_allocated(0)/1e9:.1f}GB"
                   if device.type == "cuda" else "")

        logger.info(
            f"[Phase A] Epoch {epoch+1:02d}/{cfg['phase_a_epochs']} | "
            f"Train Loss={train_loss:.4f} Acc={100*train_acc:.2f}% | "
            f"Val Loss={val_loss:.4f} Acc={100*val_acc:.2f}% | "
            f"LR={current_lr:.2e} | {dt:.1f}s{gpu_mem}"
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        if val_acc > best_val_acc + cfg["min_delta"]:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())
            torch.save(best_model_state, output_dir / "best_model.pth")
            logger.info(f"  ✓ Meilleur modèle sauvegardé (val_acc={100*best_val_acc:.2f}%)")

    # =========================================================================
    # PHASE B : Fine-tuning complet (backbone dégelé, LR différencié)
    # =========================================================================
    logger.info("\n" + "="*60)
    logger.info("PHASE B — Fine-tuning complet (backbone dégelé)")
    logger.info("="*60)

    unfreeze_all(model)

    optimizer_b = optim.AdamW([
        {"params": model.features.parameters(), "lr": cfg["phase_b_lr_backbone"]},
        {"params": model.classifier.parameters(), "lr": cfg["phase_b_lr"]},
    ], weight_decay=cfg["weight_decay"])

    # warmup_epochs s'adapte à phase_b_epochs pour éviter T_max=0 (ZeroDivisionError)
    # quand on lance un test rapide avec peu d'époques (ex: --phase_b_epochs 5)
    warmup_epochs = min(5, max(1, cfg["phase_b_epochs"] - 1))
    scheduler_warmup = LinearLR(
        optimizer_b, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    scheduler_cosine = CosineAnnealingLR(
        optimizer_b, T_max=max(1, cfg["phase_b_epochs"] - warmup_epochs), eta_min=1e-7
    )
    scheduler_b = SequentialLR(
        optimizer_b,
        schedulers=[scheduler_warmup, scheduler_cosine],
        milestones=[warmup_epochs]
    )

    patience_counter = 0

    for epoch in range(cfg["phase_b_epochs"]):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer_b, device, scaler
        )
        val_loss, val_acc = evaluate(model, loaders["val"], criterion, device)
        scheduler_b.step()

        dt = time.time() - t0
        current_lr = optimizer_b.param_groups[1]["lr"]

        gpu_mem = (f" | GPU {torch.cuda.memory_allocated(0)/1e9:.1f}GB"
                   if device.type == "cuda" else "")

        logger.info(
            f"[Phase B] Epoch {epoch+1:02d}/{cfg['phase_b_epochs']} | "
            f"Train Loss={train_loss:.4f} Acc={100*train_acc:.2f}% | "
            f"Val Loss={val_loss:.4f} Acc={100*val_acc:.2f}% | "
            f"LR={current_lr:.2e} | {dt:.1f}s{gpu_mem}"
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        if val_acc > best_val_acc + cfg["min_delta"]:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())
            torch.save(best_model_state, output_dir / "best_model.pth")
            logger.info(f"  ✓ Meilleur modèle sauvegardé (val_acc={100*best_val_acc:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                logger.info(f"  Early stopping déclenché à l'époque {epoch+1}")
                break

    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"\n✓ Entraînement terminé | Meilleure val_acc : {100*best_val_acc:.2f}%")

    model.load_state_dict(best_model_state)
    return model


# =============================================================================
# USAGE DIRECT
# =============================================================================

if __name__ == "__main__":
    import sys
    import argparse
    import platform
    sys.path.insert(0, str(Path(__file__).parent))
    from part2_dataset import create_dataloaders

    # ── Arguments en ligne de commande (surchargent CONFIG) ──────────────────
    parser = argparse.ArgumentParser(description="Entraînement EfficientNet-B4 multi-plantes")
    parser.add_argument("--data_dir", default=CONFIG["data_dir"],
                        help="Chemin vers le dossier dataset (un sous-dossier par classe)")
    parser.add_argument("--output_dir", default=CONFIG["output_dir"],
                        help="Dossier où sauvegarder le modèle, classes.json, courbes, etc.")
    parser.add_argument("--batch_size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--phase_a_epochs", type=int, default=CONFIG["phase_a_epochs"])
    parser.add_argument("--phase_b_epochs", type=int, default=CONFIG["phase_b_epochs"])
    parser.add_argument("--phase_a_lr", type=float, default=CONFIG["phase_a_lr"])
    parser.add_argument("--phase_b_lr", type=float, default=CONFIG["phase_b_lr"])
    args = parser.parse_args()

    CONFIG["data_dir"]       = args.data_dir
    CONFIG["output_dir"]     = args.output_dir
    CONFIG["batch_size"]     = args.batch_size
    CONFIG["phase_a_epochs"] = args.phase_a_epochs
    CONFIG["phase_b_epochs"] = args.phase_b_epochs
    CONFIG["phase_a_lr"]     = args.phase_a_lr
    CONFIG["phase_b_lr"]     = args.phase_b_lr

    if not Path(CONFIG["data_dir"]).exists():
        print(f"\n❌ ERREUR : le dossier dataset n'existe pas : {CONFIG['data_dir']}")
        print("   Donne le chemin avec --data_dir \"C:\\chemin\\vers\\dataset\"")
        sys.exit(1)

    n_workers = 0 if platform.system() == "Windows" else CONFIG["num_workers"]
    use_gpu   = torch.cuda.is_available()

    loaders, metadata = create_dataloaders(
        data_dir=CONFIG["data_dir"],
        batch_size=CONFIG["batch_size"],
        num_workers=n_workers,
        use_weighted_sampler=True,
        pin_memory=use_gpu,
    )

    best_model = train(loaders, metadata, CONFIG)
    print("\nModèle sauvegardé dans :", CONFIG["output_dir"])
    print("Classes (classes.json) :", metadata["classes"])
