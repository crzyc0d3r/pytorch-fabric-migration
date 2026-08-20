# pytorch-fabric-migration

A minimal, runnable side-by-side of migrating a plain PyTorch training loop
to [Lightning Fabric](https://lightning.ai/docs/fabric/stable/) — the four
small changes that let the same hand-written loop scale from a laptop CPU to
multi-GPU/multi-node with DDP, FSDP, or DeepSpeed and mixed precision.

## What it does and why

Plain PyTorch gives you full control but also full boilerplate: device
placement, distributed setup, precision handling. The high-level Trainer
abstractions remove the boilerplate but take the loop away from you. Fabric
sits in between: you keep your own loop and hand only the scaling concerns
to the framework. This repo shows the exact migration on a small MLP
regression task, kept identical in both scripts so the diff *is* the lesson:

1. Create a `Fabric` object and `launch()` it — accelerator, devices,
   strategy, and precision are all constructor arguments.
2. Set up the model + optimizer and dataloader through `fabric.setup(...)`
   and `fabric.setup_dataloaders(...)`.
3. Delete every `.to(device)` / `.cuda()` call.
4. Replace `loss.backward()` with `fabric.backward(loss)`.

Upstream project: [Lightning-AI/pytorch-lightning — Fabric](https://github.com/Lightning-AI/pytorch-lightning#lightning-fabric-expert-control)

## Code map

| File | Responsibility |
| --- | --- |
| `model.py` | Shared MLP and synthetic regression dataloader, so the two training scripts differ only in the migration itself. |
| `train_plain.py` | Baseline plain-PyTorch loop with manual device handling. |
| `train_fabric.py` | The same loop after the 4-step Fabric migration (each change is marked with a comment). |

```mermaid
flowchart LR
    M[model.py<br/>MLP + dataloader] --> A[train_plain.py<br/>manual devices, loss.backward]
    M --> B[train_fabric.py<br/>Fabric launch/setup, fabric.backward]
    A -- "diff = 4 changes" --- B
    B --> S[same loop scales to<br/>DDP / FSDP / DeepSpeed<br/>mixed precision]
```

## Run it

```bash
pip install -r requirements.txt
python train_plain.py    # baseline
python train_fabric.py   # migrated — same losses, same loop

# the migrated script is ready for bigger hardware, e.g.:
#   Fabric(accelerator="cuda", devices=8, strategy="fsdp", precision="bf16-mixed")
```

Both scripts run in seconds on CPU.
