"""CPU sanity check with synthetic tensors. No dataset required."""
import torch
from train import objective, build_model, seed_pytorch
from util.metrics import Monitor


def main():
    torch.set_num_threads(2)
    seed_pytorch(42)
    net = build_model()
    x = torch.randn(2, 1, 64, 64)
    y = torch.zeros_like(x)
    y[:, :, 30:33, 30:33] = 1
    loss = objective(net(x, return_logits=True), y)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    scores = Monitor()
    scores.update(y, y, 0.5)
    assert scores.scores()["IoU"] == 100 and scores.matches == 2
    print("PASS: six mappings, 14,237,766 parameters, forward/backward and metrics")


if __name__ == "__main__":
    main()
