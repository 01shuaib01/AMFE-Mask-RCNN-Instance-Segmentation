import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class COCODataset(Dataset):
    """
    COCO instance-segmentation dataset.

    Mapping: sorted original COCO category IDs -> contiguous labels 1..80;
    label 0 is reserved for background. Crowd annotations are excluded,
    matching the experiment's dataset implementation.
    """

    def __init__(self, image_dir, annotation_file):
        from pycocotools.coco import COCO

        self.image_dir = image_dir
        self.coco = COCO(annotation_file)
        self.image_ids = sorted(self.coco.getImgIds())
        self.category_ids = sorted(self.coco.getCatIds())
        self.category_to_label = {
            category_id: index + 1
            for index, category_id in enumerate(self.category_ids)
        }
        if len(self.category_ids) != 80:
            raise ValueError(
                f"Expected 80 COCO categories, got {len(self.category_ids)}"
            )

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image_info = self.coco.loadImgs([image_id])[0]
        image_path = os.path.join(self.image_dir, image_info["file_name"])
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        ann_ids = self.coco.getAnnIds(imgIds=[image_id])
        annotations = self.coco.loadAnns(ann_ids)

        boxes, labels, masks, areas = [], [], [], []
        for ann in annotations:
            if ann.get("iscrowd", 0) == 1:
                continue
            category_id = ann["category_id"]
            if category_id not in self.category_to_label:
                continue

            x, y, w, h = ann["bbox"]
            x1 = max(0, min(x, width))
            y1 = max(0, min(y, height))
            x2 = max(0, min(x + w, width))
            y2 = max(0, min(y + h, height))
            if x2 <= x1 or y2 <= y1:
                continue

            mask = self.coco.annToMask(ann)
            if mask.sum() == 0:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.category_to_label[category_id])
            masks.append(mask)
            areas.append(float(ann["area"]))

        image_tensor = torch.from_numpy(
            np.array(image, copy=True)
        ).permute(2, 0, 1).float() / 255.0

        if boxes:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            masks = torch.as_tensor(np.stack(masks), dtype=torch.uint8)
            areas = torch.as_tensor(areas, dtype=torch.float32)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, height, width), dtype=torch.uint8)
            areas = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": areas,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }
        return image_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))
