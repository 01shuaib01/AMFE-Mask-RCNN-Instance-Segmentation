import argparse
import json
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from pycocotools import mask as mask_utils
from pycocotools.cocoeval import COCOeval

from datasets.coco_dataset import COCODataset, collate_fn
from models.model_factory import build_baseline, build_amfe, load_amfe_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "amfe"], required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = COCODataset(args.images, args.annotations)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, collate_fn=collate_fn,
        pin_memory=(device.type == "cuda")
    )

    if args.mode == "baseline":
        model = build_baseline(device=device)
        checkpoint = torch.load(args.checkpoint, map_location="cpu",
                                weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    else:
        # AMFE checkpoint state includes the wrapped backbone keys.
        model = build_amfe(device=device)
        load_amfe_checkpoint(model, args.checkpoint, device=device)

    model.eval()
    category_ids = dataset.category_ids
    label_to_category_id = {
        label: category_id
        for label, category_id in enumerate(category_ids, start=1)
    }

    bbox_results, segm_results, evaluated_ids = [], [], []
    start = time.time()

    with torch.inference_mode():
        for images, targets in tqdm(loader, desc=f"COCO {args.mode} evaluation"):
            images = [image.to(device, non_blocking=True) for image in images]
            outputs = model(images)

            for target, output in zip(targets, outputs):
                image_id = int(target["image_id"].item())
                evaluated_ids.append(image_id)

                boxes = output["boxes"].cpu().numpy()
                labels = output["labels"].cpu().numpy()
                scores = output["scores"].cpu().numpy()
                masks = output["masks"].cpu().numpy()

                for box, label, score, mask in zip(boxes, labels, scores, masks):
                    category_id = label_to_category_id.get(int(label))
                    if category_id is None:
                        continue
                    x1, y1, x2, y2 = box.tolist()
                    bbox_results.append({
                        "image_id": image_id,
                        "category_id": int(category_id),
                        "bbox": [float(x1), float(y1),
                                 float(x2-x1), float(y2-y1)],
                        "score": float(score)
                    })
                    binary_mask = (mask[0] >= 0.5).astype(np.uint8)
                    rle = mask_utils.encode(np.asfortranarray(binary_mask))
                    rle["counts"] = rle["counts"].decode("utf-8")
                    segm_results.append({
                        "image_id": image_id,
                        "category_id": int(category_id),
                        "segmentation": rle,
                        "score": float(score)
                    })

    inference_seconds = time.time() - start
    os.makedirs(args.output_dir, exist_ok=True)

    metrics = {
        "mode": args.mode,
        "images_evaluated": len(evaluated_ids),
        "inference_time_seconds": inference_seconds,
        "total_bbox_predictions": len(bbox_results),
        "total_mask_predictions": len(segm_results)
    }

    for metric_type, predictions in [("bbox", bbox_results), ("segm", segm_results)]:
        pred_path = os.path.join(args.output_dir, f"{args.mode}_{metric_type}_predictions.json")
        with open(pred_path, "w") as f:
            json.dump(predictions, f)

        if predictions:
            coco_dt = dataset.coco.loadRes(predictions)
            evaluator = COCOeval(dataset.coco, coco_dt, metric_type)
            evaluator.params.imgIds = evaluated_ids
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            metrics[metric_type] = {
                "AP": float(evaluator.stats[0]),
                "AP50": float(evaluator.stats[1]),
                "AP75": float(evaluator.stats[2]),
                "AP_small": float(evaluator.stats[3]),
                "AP_medium": float(evaluator.stats[4]),
                "AP_large": float(evaluator.stats[5]),
                "AR100": float(evaluator.stats[8])
            }

    metrics_path = os.path.join(args.output_dir, f"{args.mode}_coco_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
