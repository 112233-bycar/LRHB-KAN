"""Train LRHB-KAN with deep supervision on one benchmark."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from model.LRHB_KAN import build_model
from util.dataset_resize import TrainSetLoader_Re_Pad, TestSetLoader_Re_Pad
from util.utils import get_optimizer, seed_pytorch
from test import DATASETS, evaluate


def objective(outputs, y):
    assert len(outputs) == 6
    bce = sum(F.binary_cross_entropy_with_logits(z, y) for z in outputs)
    losses = []
    for z in outputs:
        p = z.sigmoid()
        intersection = (p * y).sum()
        union = p.sum() + y.sum() - intersection
        losses.append(1 - (intersection + 1) / (union + 1))
    return bce + sum(losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--monitor-test", action="store_true",
                        help="Historical test-IoU selection protocol. See README.")
    args = parser.parse_args()
    if args.epochs <= 10:
        parser.error("Use more than ten epochs for the warmup schedule")
    seed_pytorch(42)
    net = build_model(args.device)
    train = TrainSetLoader_Re_Pad("datasets", args.dataset, 512)
    if train.skipped or not len(train):
        raise ValueError("Check training images and masks")
    gen = torch.Generator()
    gen.set_state(torch.get_rng_state())
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=gen)
    optimizer, scheduler = get_optimizer(net, "Adam", "CosineAnnealingLR", {"lr": 0.001},
                                         {"epochs": args.epochs, "eta_min": 1e-5, "last_epoch": -1})
    if args.monitor_test:
        test = TestSetLoader_Re_Pad("datasets", args.dataset, args.dataset, 512)
        assert not set(train.train_list).intersection(test.test_list)
    args.output.mkdir(parents=True, exist_ok=False)
    best = -1
    for epoch in range(1, args.epochs + 1):
        net.train()
        total = 0.
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net(x.to(args.device), return_logits=True), y.to(args.device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()
        row = dict(epoch=epoch, loss=total / len(loader))
        ck = dict(epoch=epoch, dataset=args.dataset, state_dict=net.state_dict())
        torch.save(ck, args.output / "last.pt")
        if args.monitor_test and epoch >= 100 and epoch % 2 == 0:
            row.update(evaluate(net, test, args.device))
            if row["IoU"] > best:
                best = row["IoU"]
                torch.save(ck, args.output / "test_best.pt")
        print(json.dumps(row), flush=True)
        with (args.output / "history.jsonl").open("a") as f:
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    main()
