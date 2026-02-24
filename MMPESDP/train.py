# train.py
from __future__ import annotations

import argparse
import random
from typing import List, Dict, Any, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, matthews_corrcoef

from config import TrainConfig
from dataset.io import read_jsonl
from models.model import FunctionDefectModel, ModelConfig, hash_tokens


class JsonlPathDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], vocab_buckets: int):
        self.rows = rows
        self.vocab_buckets = vocab_buckets

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        y = int(r["label"])
        paths = r.get("paths", [])
        # tokenize -> hashed ids per path
        paths_ids = [hash_tokens(p, self.vocab_buckets) for p in paths if p]
        return {"y": y, "paths_ids": paths_ids, "func_id": r.get("func_id", "")}


def collate_fn(batch: List[Dict[str, Any]]) -> Tuple[torch.Tensor, List[List[torch.LongTensor]], List[str]]:
    ys = torch.tensor([b["y"] for b in batch], dtype=torch.float32)
    paths = [b["paths_ids"] for b in batch]
    ids = [b["func_id"] for b in batch]
    return ys, paths, ids


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--val_jsonl", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--vocab_buckets", type=int, default=50000)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)

    train_rows = read_jsonl(args.train_jsonl)
    val_rows = read_jsonl(args.val_jsonl)

    train_ds = JsonlPathDataset(train_rows, args.vocab_buckets)
    val_ds = JsonlPathDataset(val_rows, args.vocab_buckets)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FunctionDefectModel(ModelConfig(
        vocab_buckets=args.vocab_buckets,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    )).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    bce = torch.nn.BCEWithLogitsLoss()

    best_mcc = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for ys, paths, _ in train_dl:
            ys = ys.to(device)
            logits = model(paths)
            loss = bce(logits, ys)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        acc, mcc = evaluate(model, val_dl, device)
        if mcc > best_mcc:
            best_mcc = mcc
            torch.save(model.state_dict(), "best_model.pt")

        print(f"Epoch {ep:02d} | loss={np.mean(losses):.4f} | val_acc={acc:.4f} | val_mcc={mcc:.4f}")

    print(f"Best val MCC: {best_mcc:.4f} (saved to best_model.pt)")


@torch.no_grad()
def evaluate(model: FunctionDefectModel, dl: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    ys_all = []
    pred_all = []
    for ys, paths, _ in dl:
        ys = ys.to(device)
        logits = model(paths)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).long().cpu().numpy().tolist()
        ys_all.extend(ys.long().cpu().numpy().tolist())
        pred_all.extend(preds)
    acc = accuracy_score(ys_all, pred_all)
    mcc = matthews_corrcoef(ys_all, pred_all) if len(set(ys_all)) > 1 else 0.0
    return float(acc), float(mcc)


if __name__ == "__main__":
    main()