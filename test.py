"""Evaluate the final prediction at original mask resolution."""
import argparse
import json
import torch
from torch.nn import functional as F
from model.LRHB_KAN import build_model
from util.dataset_resize import TestSetLoader_Re_Pad
from util.metrics import Monitor

DATASETS = ("NUAA-SIRST", "NUDT-SIRST", "IRSTD-1K")


@torch.inference_mode()
def evaluate(net, dataset, device):
    net.eval()
    scores = Monitor()
    if dataset.skipped or not len(dataset):
        raise ValueError("Check dataset alignment and split files")
    for i in range(len(dataset)):
        x, mask, (h, w), size, _ = dataset[i]
        prob = net(x[None].to(device))[-1][..., :h, :w]
        prob = F.interpolate(prob, size, mode="bilinear", align_corners=False)
        scores.update(prob.cpu(), mask[None], 0.5)
    return scores.scores()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    net = build_model(args.device)
    ck = torch.load(args.weights, map_location="cpu", weights_only=True)
    if ck.get("dataset", args.dataset) != args.dataset:
        raise ValueError("Checkpoint dataset mismatch")
    state = ck.get("state_dict", ck)
    net.load_state_dict({k.removeprefix("module.").removeprefix("model."): v for k,v in state.items()})
    ds = TestSetLoader_Re_Pad("datasets", args.dataset, args.dataset, 512)
    print(json.dumps(evaluate(net, ds, args.device), indent=2))


if __name__ == "__main__":
    main()
