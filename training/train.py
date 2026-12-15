import argparse
import json
import os
import time
import torch
from torch.utils.data import DataLoader

from datasets.coco_dataset import COCODataset, collate_fn
from models.model_factory import build_baseline, build_amfe


def train_one_epoch(model, loader, optimizer, device, epoch, log_every=500):
    model.train()
    total_loss = 0.0
    start = time.time()

    for batch_idx, (images, targets) in enumerate(loader):
        images = [image.to(device, non_blocking=True) for image in images]
        targets = [
            {key: value.to(device, non_blocking=True)
             if torch.is_tensor(value) else value
             for key, value in target.items()}
            for target in targets
        ]

        loss_dict = model(images, targets)
        loss = sum(loss_value for loss_value in loss_dict.values())
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at epoch {epoch}, batch {batch_idx}: "
                f"{loss_dict}"
            )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        if batch_idx % log_every == 0:
            print(
                f"Epoch {epoch} [{batch_idx}/{len(loader)}] "
                f"loss={loss.item():.5f}"
            )

    return total_loss / len(loader), time.time() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "amfe"], required=True)
    parser.add_argument("--train-images", required=True)
    parser.add_argument("--train-annotations", required=True)
    parser.add_argument("--initial-checkpoint", required=True,
                        help="Original 10-epoch Mask R-CNN checkpoint used "
                             "to initialize both matched experiments.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = COCODataset(args.train_images, args.train_annotations)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0)
    )

    if args.mode == "baseline":
        model = build_baseline(args.initial_checkpoint, device)
    else:
        model = build_amfe(args.initial_checkpoint, device)

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, momentum=args.momentum,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=3, gamma=0.1
    )

    os.makedirs(args.output_dir, exist_ok=True)
    history = []
    best_loss = float("inf")
    start_all = time.time()

    for epoch in range(1, args.epochs + 1):
        loss, epoch_seconds = train_one_epoch(
            model, loader, optimizer, device, epoch
        )
        scheduler.step()
        record = {
            "epoch": epoch,
            "training_loss": loss,
            "epoch_time_seconds": epoch_seconds,
            "learning_rate": optimizer.param_groups[0]["lr"]
        }
        history.append(record)

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "training_loss": loss,
            "training_history": history,
            "mode": args.mode
        }
        torch.save(checkpoint, os.path.join(args.output_dir, "latest_model.pth"))
        if loss < best_loss:
            best_loss = loss
            torch.save(checkpoint, os.path.join(args.output_dir, "best_model.pth"))

        with open(os.path.join(args.output_dir, "training_history.json"), "w") as f:
            json.dump(history, f, indent=2)

        print(f"Epoch {epoch}/{args.epochs}: loss={loss:.6f}; "
              f"time={epoch_seconds/3600:.2f} h")

    print(f"Training complete in {(time.time()-start_all)/3600:.2f} hours.")
    print(f"Best training loss: {best_loss:.6f}")


if __name__ == "__main__":
    main()
