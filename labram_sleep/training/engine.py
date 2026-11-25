"""Training / inference loops (single GPU, mixed precision)."""
import math
import sys
import time

import numpy as np
import torch

from ..data.dataset import to_patches
from ..models.hierarchical import hierarchical_loss, hierarchical_predict


def _is_hierarchical(outputs):
    return isinstance(outputs, dict)


def train_one_epoch(model, criterion, loader, optimizer, scaler, device, epoch, lr_values, wd_values,
                    steps_per_epoch, clip_grad=None, log_every=100, input_chans=None):
    model.train()
    use_amp = device.type == "cuda"
    t0, running_loss, running_acc, n_seen = time.time(), 0.0, 0.0, 0

    for step, (x, y) in enumerate(loader):
        if step >= steps_per_epoch:
            break
        it = epoch * steps_per_epoch + step
        for g in optimizer.param_groups:
            g["lr"] = lr_values[it] * g.get("lr_scale", 1.0)
            if g["weight_decay"] > 0:
                g["weight_decay"] = wd_values[it]

        x = to_patches(x.to(device, non_blocking=True))
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(x, input_chans=input_chans)
            loss = hierarchical_loss(out, y) if _is_hierarchical(out) else criterion(out, y)
        if not math.isfinite(loss.item()):
            sys.exit(f"Loss is {loss.item()} at epoch {epoch} step {step}, stopping.")

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if clip_grad:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        scaler.step(optimizer)
        scaler.update()

        pred = hierarchical_predict(out) if _is_hierarchical(out) else out.argmax(-1)
        running_loss += loss.item() * len(y)
        running_acc += (pred == y).float().sum().item()
        n_seen += len(y)
        if step % log_every == 0:
            print(f"  epoch {epoch} [{step}/{steps_per_epoch}] loss {running_loss / n_seen:.4f} "
                  f"acc {running_acc / n_seen:.4f} lr {max(g['lr'] for g in optimizer.param_groups):.2e}")

    print(f"  epoch {epoch} done in {time.time() - t0:.0f} s: loss {running_loss / n_seen:.4f} "
          f"acc {running_acc / n_seen:.4f}")
    return {"loss": running_loss / n_seen, "acc": running_acc / n_seen}


@torch.no_grad()
def predict(model, loader, device, input_chans=None):
    """Returns (probabilities [N, 5] or None for hierarchical models, predictions [N], labels [N])."""
    model.eval()
    probs, preds, labels = [], [], []
    for x, y in loader:
        x = to_patches(x.to(device, non_blocking=True))
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x, input_chans=input_chans)
        if _is_hierarchical(out):
            preds.append(hierarchical_predict(out).cpu())
        else:
            p = out.float().softmax(-1).cpu()
            probs.append(p)
            preds.append(p.argmax(-1))
        labels.append(y)
    probs = torch.cat(probs).numpy() if probs else None
    return probs, torch.cat(preds).numpy(), torch.cat(labels).numpy()


def seed_everything(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
