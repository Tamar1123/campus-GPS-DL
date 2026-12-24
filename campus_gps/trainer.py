"""Part 6: the training loop. It knows nothing about locations or models, so any model can use it, even twice."""
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .preprocessing import make_augmentations

REQUIRED = {"optimizer", "lr", "batch_size", "epochs", "patience"}
OPTIONAL = {"weight_decay": 0.0, "workers": 0}


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def save_torch(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
    os.replace(tmp, path)


def load_torch(path, device="cpu"):
    with open(path, "rb") as f:
        return torch.load(f, map_location=device, weights_only=True)


def prepare_all(images, preprocessor):
    """All photos after the fixed steps, in memory (about 0.45 MB each at 448 x 336): they never change."""
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda i: preprocessor.prepare(images[i]), range(len(images))))


@torch.no_grad()
def apply_network(network, prepared, preprocessor, to_answer, batch_size):
    """Network answers for prepared photos, as one float64 array. `to_answer`: network output -> tensor (B, ...)."""
    network.eval()
    device = next(network.parameters()).device
    out = []
    for start in range(0, len(prepared), batch_size):
        x = torch.stack([preprocessor.to_tensor(p) for p in prepared[start:start + batch_size]])
        out.append(to_answer(network(x.to(device))).double().cpu().numpy())
    return np.concatenate(out)


class _TrainSet(Dataset):
    def __init__(self, images, targets, preprocessor, augmentation, seed):
        make_augmentations(augmentation)  # a wrong name stops here, before any work
        self.prepared, self.targets = prepare_all(images, preprocessor), targets
        self.preprocessor, self.augmentation, self.seed, self.epoch = preprocessor, augmentation, seed, 0
        self._functions = None  # made on first use, so the dataset can be sent to worker processes

    def __getstate__(self):
        return {**self.__dict__, "_functions": None}

    def __len__(self):
        return len(self.prepared)

    def __getitem__(self, i):
        if self._functions is None:
            self._functions = make_augmentations(self.augmentation)
        image, rng = self.prepared[i], np.random.default_rng([self.seed, self.epoch, i])
        for f in self._functions:
            image = f(image, rng)
        return self.preprocessor.to_tensor(image), self.targets[i], i


def _train_mode(network):
    """Training mode, except that frozen BatchNorm layers stay fixed (otherwise their statistics still change)."""
    network.train()
    for m in network.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.weight is not None and not m.weight.requires_grad:
            m.eval()


class Trainer:
    """Trains one network and keeps the epoch with the lowest validation error.

    settings: the `training` section of a config. folder: where history.csv and the resume file go.
    A model with two networks makes two trainers, each with its own folder.
    """

    def __init__(self, settings, seed, folder, augmentation=(), device=None):
        settings = dict(settings or {})
        if REQUIRED - set(settings) or set(settings) - REQUIRED - set(OPTIONAL):
            raise ValueError(f"training settings need {sorted(REQUIRED)}, may have {sorted(OPTIONAL)}, "
                             f"and have {sorted(settings)}")
        if not hasattr(torch.optim, settings["optimizer"]):
            raise ValueError(f"torch.optim has no optimizer '{settings['optimizer']}' (names look like AdamW, SGD)")
        self.settings, self.seed, self.folder = {**OPTIONAL, **settings}, seed, Path(folder)
        self.augmentation, self.device = list(augmentation), device or pick_device()

    def train(self, build_network, preprocessor, train_images, targets, val_images, compute_loss, to_answer, val_error,
              parameters=None, lr_factor=None, metric="val_error"):
        """Returns (network with its best weights, best epoch).

        build_network(pretrained) -> network        compute_loss(output, target, index) -> scalar
        to_answer(output) -> tensor                 val_error(all validation answers) -> number, lower is better
        parameters(network) -> what to train        lr_factor(epoch, epochs) -> learning rate multiplier
        """
        t, seed = self.settings, self.seed
        self.folder.mkdir(parents=True, exist_ok=True)
        checkpoint = self.folder / "last.pt"
        resumed = load_torch(checkpoint) if checkpoint.exists() else None
        set_seed(seed)
        network = build_network(resumed is None).to(self.device)
        trained = parameters(network) if parameters else [p for p in network.parameters() if p.requires_grad]
        optimizer = getattr(torch.optim, t["optimizer"])(trained, lr=t["lr"], weight_decay=t["weight_decay"])
        base_lrs = [g["lr"] for g in optimizer.param_groups]
        history, best = [], None
        if resumed:
            network.load_state_dict(resumed["network"])
            optimizer.load_state_dict(resumed["optimizer"])
            history, best = resumed["history"], resumed["best"]
            print(f"Resuming after epoch {len(history)}")

        data = _TrainSet(train_images, targets, preprocessor, self.augmentation, seed)
        val_prepared = prepare_all(val_images, preprocessor)
        # a last batch with one photo breaks BatchNorm, so that photo waits for the next epoch
        drop = len(data) > t["batch_size"] and len(data) % t["batch_size"] == 1
        for epoch in range(len(history) + 1, t["epochs"] + 1):
            if epoch - 1 - (best["epoch"] if best else 0) >= t["patience"]:
                print(f"No improvement for {t['patience']} epochs: stopping")
                break
            set_seed(seed + epoch)  # a resumed run continues exactly like one that was never stopped
            data.epoch = epoch
            for g, lr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = lr * (lr_factor(epoch, t["epochs"]) if lr_factor else 1.0)
            loader = DataLoader(data, batch_size=t["batch_size"], shuffle=True, drop_last=drop,
                                num_workers=t["workers"], generator=torch.Generator().manual_seed(seed + epoch))
            _train_mode(network)
            total = count = 0
            for x, y, i in loader:
                loss = compute_loss(network(x.to(self.device)), y.to(self.device), i.to(self.device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"the loss became {loss.item()} in epoch {epoch}; try a lower lr")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total, count = total + loss.item() * len(x), count + len(x)
            error = float(val_error(apply_network(network, val_prepared, preprocessor, to_answer, t["batch_size"])))
            history.append({"epoch": epoch, "train_loss": total / count, metric: error})
            if np.isfinite(error) and (best is None or error < best["error"]):
                best = {"epoch": epoch, "error": error,
                        "network": {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}}
            print(f"epoch {epoch:3d}  loss {total / count:.5f}  {metric} {error:.2f}"
                  + ("  *best" if best and best["epoch"] == epoch else ""), flush=True)
            save_torch({"network": network.state_dict(), "optimizer": optimizer.state_dict(),
                        "history": history, "best": best}, checkpoint)
            pd.DataFrame(history).to_csv(self.folder / "history.csv", index=False)
        if best is None:
            raise RuntimeError("no epoch gave a valid validation error")
        network.load_state_dict(best["network"])
        return network, best["epoch"]
