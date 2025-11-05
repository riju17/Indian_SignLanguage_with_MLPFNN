#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
# ---- Make MediaPipe robust & quiet BEFORE importing it ----
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")  # force CPU path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # silence TF INFO logs
os.environ.setdefault("GLOG_minloglevel", "2")       # silence absl/glog spam

import glob, time, json, math, hashlib, argparse
from typing import List, Tuple
import numpy as np
import cv2

# Torch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
    
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Progress (optional but nice)
try:
    from tqdm import tqdm
except Exception:
    tqdm = None

# MediaPipe (after env vars are set)
import mediapipe as mp
mp_hands = mp.solutions.hands

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------------- utils ----------------
def seed_everything(seed=42):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def cache_key(path: str) -> str:
    st = os.stat(path)
    raw = f"{os.path.abspath(path)}|{int(st.st_mtime)}"
    return hashlib.md5(raw.encode()).hexdigest()

def list_images(split_dir: str) -> Tuple[List[str], List[str]]:
    """Return (paths, class_names_for_each_path)."""
    classes = sorted([d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))])
    out_paths, out_classes = [], []
    for cname in classes:
        cdir = os.path.join(split_dir, cname)
        for p in glob.glob(os.path.join(cdir, "**", "*"), recursive=True):
            if os.path.splitext(p)[1].lower() in SUPPORTED:
                out_paths.append(p); out_classes.append(cname)
    return out_paths, out_classes

# ---------------- dataset ----------------
class HandLandmarker:
    """Returns (landmarks [21*max_hands,3], mask [21*max_hands] bool)."""
    def __init__(self, max_hands=2):
        self.max_hands = max_hands
        self.hands = mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=max_hands,
            model_complexity=1,
            min_detection_confidence=0.5
        )
    def __call__(self, img_bgr: np.ndarray):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        res = self.hands.process(img_rgb)
        all_lm = []
        if res.multi_hand_landmarks:
            for hand_lms in res.multi_hand_landmarks[:self.max_hands]:
                coords = [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark]
                all_lm.append(np.array(coords, dtype=np.float32))
        k = len(all_lm)
        for _ in range(self.max_hands - k):
            all_lm.append(np.zeros((21,3), dtype=np.float32))
        lm = np.concatenate(all_lm, axis=0)                      # [21*H,3]
        mask = np.zeros((21*self.max_hands,), dtype=bool)
        mask[:21*k] = True
        return lm, mask

class ISLDataset(Dataset):
    """
    Simple dataset:
      - lazy-inits MediaPipe (safe with num_workers=0)
      - disk caching of landmarks
      - basic z-normalization, optional jitter/dropout
      - flattens to (21*max_hands*3,) feature vector
    """
    def __init__(self, paths: List[str], labels: List[int], max_hands=2, cache_dir=".mp_cache",
                 jitter_std=0.0, dropout_prob=0.0):
        self.paths = paths
        self.labels = labels
        self.max_hands = max_hands
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.jitter_std = jitter_std
        self.dropout_prob = dropout_prob
        self._lmer = None

    def __len__(self): return len(self.paths)

    def _ensure_lmer(self):
        if self._lmer is None:
            self._lmer = HandLandmarker(max_hands=self.max_hands)

    def _from_cache(self, p):
        f = os.path.join(self.cache_dir, f"{cache_key(p)}.npz")
        if os.path.exists(f):
            try:
                dat = np.load(f)
                return dat["lm"], dat["mask"].astype(bool)
            except Exception:
                return None
        return None

    def _to_cache(self, p, lm, mask):
        f = os.path.join(self.cache_dir, f"{cache_key(p)}.npz")
        try:
            np.savez_compressed(f, lm=lm, mask=mask.astype(np.bool_))
        except Exception:
            pass

    def _augment(self, lm, mask):
        if self.jitter_std > 0:
            lm = lm + np.random.randn(*lm.shape).astype(np.float32) * self.jitter_std * mask[:,None]
        if self.dropout_prob > 0:
            drop = (np.random.rand(lm.shape[0]) < self.dropout_prob) & mask
            lm[drop] = 0.0
        return lm

    def __getitem__(self, idx):
        p = self.paths[idx]; y = self.labels[idx]
        cached = self._from_cache(p)
        if cached is not None:
            lm, mask = cached
        else:
            self._ensure_lmer()
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to read {p}")
            lm, mask = self._lmer(img)
            self._to_cache(p, lm, mask)

        # normalize & flatten
        lm = lm.copy()
        lm[:,2] = np.clip(lm[:,2], -0.2, 0.2) / 0.2  # z to ~[-1,1]
        lm = self._augment(lm, mask.copy())
        feat = lm.reshape(-1)                         # (21*H*3,)
        return torch.from_numpy(feat).float(), torch.tensor(y).long()

# ---------------- warm-cache utility (with progress) ----------------
def warm_cache_all(paths: List[str], cache_dir: str, max_hands: int):
    os.makedirs(cache_dir, exist_ok=True)
    lmer = HandLandmarker(max_hands=max_hands)
    iterator = paths
    if tqdm is not None:
        iterator = tqdm(paths, desc="Caching landmarks", unit="img")
    done = 0
    for p in iterator:
        f = os.path.join(cache_dir, f"{cache_key(p)}.npz")
        if os.path.exists(f):
            continue
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        lm, mask = lmer(img)
        try:
            np.savez_compressed(f, lm=lm, mask=mask.astype(np.bool_))
        except Exception:
            pass
        done += 1
    print(f"[warm_cache] built {done} new cache files at {cache_dir}")

# ---------------- model (tiny & simple) ----------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden=512, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden//2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden//2, num_classes),
        )
    def forward(self, x):  # [B, in_dim]
        return self.net(x)

# ---------------- training ----------------
def train_one_epoch(model, loader, device, optimizer, scaler, amp=True):
    model.train()
    total = 0.0; n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(amp and device=="cuda")):
            logits = model(x)
            loss = F.cross_entropy(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update()
        bs = x.size(0); n += bs; total += loss.item()*bs
    return total / max(1,n)

@torch.no_grad()
def evaluate(model, loader, device, amp=True):
    model.eval()
    total = 0.0; n = 0
    all_p, all_y = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(amp and device=="cuda")):
            logits = model(x)
            loss = F.cross_entropy(logits, y)
        total += loss.item()*x.size(0); n += x.size(0)
        all_p.append(logits.argmax(1).cpu().numpy()); all_y.append(y.cpu().numpy())
    loss = total / max(1,n)
    y_true = np.concatenate(all_y); y_pred = np.concatenate(all_p)
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro")
    return loss, acc, f1, y_true, y_pred

def main():
    ap = argparse.ArgumentParser("Simple ISL trainer (MediaPipe + MLP)")
    ap.add_argument("--data_root", required=True, help="root with train/ valid/ test/")
    ap.add_argument("--outdir", default="runs_simple")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max_hands", type=int, default=2)
    ap.add_argument("--cache", default=".mp_cache")
    ap.add_argument("--jitter", type=float, default=0.004)
    ap.add_argument("--dropout_prob", type=float, default=0.03)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--save_every", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_amp", action="store_true", help="disable AMP")
    ap.add_argument("--allow_class_intersection", action="store_true",
                    help="use only classes common to all splits if they differ")
    ap.add_argument("--warm_cache_only", action="store_true",
                    help="only build landmark cache with progress and exit")
    args = ap.parse_args()

    # setup
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Device] {device.upper()}")

    # splits
    train_dir = os.path.join(args.data_root, "train")
    valid_dir = os.path.join(args.data_root, "valid")
    test_dir  = os.path.join(args.data_root, "test")
    for d in [train_dir, valid_dir, test_dir]:
        if not os.path.isdir(d):
            raise RuntimeError(f"Missing: {d}")

    tr_paths, tr_names = list_images(train_dir)
    va_paths, va_names = list_images(valid_dir)
    te_paths, te_names = list_images(test_dir)

    tr_set, va_set, te_set = set(tr_names), set(va_names), set(te_names)
    if tr_set != va_set or tr_set != te_set:
        if not args.allow_class_intersection:
            raise RuntimeError("Class sets differ. Re-run with --allow_class_intersection.")
        # keep only classes that appear in all three splits
        common = sorted(set(os.path.basename(os.path.dirname(p)) for p in tr_paths)
                        & set(os.path.basename(os.path.dirname(p)) for p in va_paths)
                        & set(os.path.basename(os.path.dirname(p)) for p in te_paths))
        def filter_by(paths, keep):
            k = set(keep); outP=[]; outC=[]
            for p in paths:
                c = os.path.basename(os.path.dirname(p))
                if c in k: outP.append(p); outC.append(c)
            return outP, outC
        tr_paths, tr_names = filter_by(tr_paths, common)
        va_paths, va_names = filter_by(va_paths, common)
        te_paths, te_names = filter_by(te_paths, common)
        print(f"[Classes] using intersection: {len(common)} classes")

    # label map (based on train folders)
    classes = sorted(set(tr_names))
    idx = {c:i for i,c in enumerate(classes)}
    tr_labels = [idx[os.path.basename(os.path.dirname(p))] for p in tr_paths]
    va_labels = [idx[os.path.basename(os.path.dirname(p))] for p in va_paths]
    te_labels = [idx[os.path.basename(os.path.dirname(p))] for p in te_paths]
    num_classes = len(classes)

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "label_map.json"), "w") as f:
        json.dump({i:c for i,c in enumerate(classes)}, f, indent=2)

    # warm-cache mode (visible progress)
    if args.warm_cache_only:
        all_paths = list(dict.fromkeys(tr_paths + va_paths + te_paths))
        print(f"[warm_cache] caching {len(all_paths)} images to {args.cache}")
        warm_cache_all(all_paths, args.cache, args.max_hands)
        print("[warm_cache] done.")
        return

    # datasets / loaders (keep it simple: num_workers=0)
    feat_dim = 21 * args.max_hands * 3
    train_ds = ISLDataset(tr_paths, tr_labels, args.max_hands, args.cache, args.jitter, args.dropout_prob)
    valid_ds = ISLDataset(va_paths, va_labels, args.max_hands, args.cache, 0.0, 0.0)
    test_ds  = ISLDataset(te_paths, te_labels, args.max_hands, args.cache, 0.0, 0.0)

    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,  num_workers=0, pin_memory=True)
    valid_ld = DataLoader(valid_ds, batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=True)
    test_ld  = DataLoader(test_ds,  batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=True)

    # model / opt
    model = MLP(in_dim=feat_dim, num_classes=num_classes, hidden=512, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(not args.no_amp and device=="cuda"))

    # sched (simple cosine)
    def set_lr(epoch, total_epochs, base_lr):
        if epoch < 2:  # warmup epochs
            lr = base_lr * (epoch+1)/2
        else:
            t = (epoch-2) / max(1,(total_epochs-2))
            lr = 0.5*(1+math.cos(math.pi*t)) * (base_lr- base_lr*0.01) + base_lr*0.01
        for pg in opt.param_groups: pg["lr"] = lr
        return lr

    # train
    best_val = 1e9; patience = args.patience; best_epoch = -1
    for epoch in range(1, args.epochs+1):
        lr_now = set_lr(epoch-1, args.epochs, args.lr)

        t0 = time.time()
        tr_loss = train_one_epoch(model, train_ld, device, opt, scaler, amp=(not args.no_amp))
        va_loss, va_acc, va_f1, _, _ = evaluate(model, valid_ld, device, amp=(not args.no_amp))
        print(f"Epoch {epoch:03d}/{args.epochs} | lr {lr_now:.6f} | "
              f"train {tr_loss:.4f} | valid {va_loss:.4f} | acc {va_acc:.4f} | f1 {va_f1:.4f} | {time.time()-t0:.1f}s")

        # save every 3
        if epoch % 3 == 0:
            path = os.path.join(args.outdir, f"epoch_{epoch:03d}.pt")
            torch.save({"epoch": epoch, "model": model.state_dict(), "classes": classes}, path)
            print(f"  [ckpt] {path}")

        # early stop on val loss
        if va_loss + 1e-4 < best_val:
            best_val = va_loss; best_epoch = epoch; patience = args.patience
            path = os.path.join(args.outdir, "best.pt")
            torch.save({"epoch": epoch, "model": model.state_dict(), "classes": classes}, path)
            print(f"  [best] val improved -> {best_val:.4f} (saved best.pt)")
        else:
            patience -= 1
            if patience <= 0:
                print(f"[early-stop] epoch {epoch} (best {best_epoch} @ {best_val:.4f})")
                break

    # test
    print("\n[Eval] loading best.pt…")
    ckpt = torch.load(os.path.join(args.outdir, "best.pt"), map_location="cpu")
    model.load_state_dict(ckpt["model"]); model.to(device); model.eval()

    te_loss, te_acc, te_f1, y_true, y_pred = evaluate(model, test_ld, device, amp=(not args.no_amp))
    print(f"[Test] loss {te_loss:.4f} | acc {te_acc:.4f} | f1 {te_f1:.4f}")

    # reports
    with open(os.path.join(args.outdir, "test_report.txt"), "w") as f:
        f.write(classification_report(y_true, y_pred, target_names=classes, digits=4, zero_division=0))
    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump({"best_val_loss": float(best_val), "test_loss": float(te_loss),
                   "test_acc": float(te_acc), "test_f1": float(te_f1)}, f, indent=2)

if __name__ == "__main__":
    main()
