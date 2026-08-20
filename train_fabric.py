"""The same training loop migrated to Lightning Fabric.

Exactly four changes versus train_plain.py:

1. Create a ``Fabric`` object and launch it (choose accelerator, number of
   devices, strategy such as DDP/FSDP/DeepSpeed, and precision here).
2. Configure the model + optimizer and the dataloader through Fabric.
3. Remove every ``.to(device)`` / ``.cuda()`` call — Fabric places tensors.
4. Replace ``loss.backward()`` with ``fabric.backward(loss)``.

The training loop itself stays yours, which is the point: full control of
the loop, with multi-device scaling handled for you. See the
Lightning Fabric docs (https://lightning.ai/docs/fabric/stable/) and
https://github.com/Lightning-AI/pytorch-lightning#lightning-fabric-expert-control
"""

import torch
from lightning.fabric import Fabric

from model import MLP, make_dataloader


def main(epochs: int = 3) -> None:
    fabric = Fabric(accelerator="auto", devices=1)   # change 1
    fabric.launch()                                  # change 1

    model = MLP()                                    # change 3: no .to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model, optimizer = fabric.setup(model, optimizer)          # change 2
    dataloader = fabric.setup_dataloaders(make_dataloader())   # change 2
    loss_fn = torch.nn.MSELoss()

    for epoch in range(epochs):
        total = 0.0
        for x, y in dataloader:                      # change 3: no x.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            fabric.backward(loss)                    # change 4
            optimizer.step()
            total += loss.item() * len(x)
        fabric.print(f"epoch {epoch}: loss {total / 2048:.4f}")


if __name__ == "__main__":
    main()
