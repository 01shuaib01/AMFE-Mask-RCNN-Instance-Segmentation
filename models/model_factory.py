import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn
from .amfe_module import AMFE, AMFEBackbone


NUM_CLASSES = 81  # 80 COCO categories + background


def build_baseline(checkpoint_path=None, device="cpu"):
    model = maskrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=NUM_CLASSES
    )
    if checkpoint_path:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device)


def build_amfe(checkpoint_path=None, device="cpu"):
    """
    Reconstruct the experimental AMFE architecture.

    If checkpoint_path is supplied, it must be the original baseline
    initialization checkpoint used before AMFE was attached, not an AMFE
    checkpoint. Load AMFE checkpoints with load_amfe_checkpoint().
    """
    model = maskrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=NUM_CLASSES
    )
    if checkpoint_path:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)

    model.backbone = AMFEBackbone(
        model.backbone, AMFE(channels=256)
    )
    return model.to(device)


def load_amfe_checkpoint(model, checkpoint_path, device="cpu"):
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return checkpoint
