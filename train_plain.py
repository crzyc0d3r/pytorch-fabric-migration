"""Baseline: a plain PyTorch training loop with manual device handling."""

import torch

from model import MLP, make_dataloader


def main(epochs: int = 3) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MLP().to(device)                     # manual device placement
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    dataloader = make_dataloader()
    loss_fn = torch.nn.MSELoss()

    for epoch in range(epochs):
        total = 0.0
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)    # manual device placement
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()                      # plain backward
            optimizer.step()
            total += loss.item() * len(x)
        print(f"epoch {epoch}: loss {total / 2048:.4f}")


if __name__ == "__main__":
    main()
