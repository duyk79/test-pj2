"""Tuần 5-6: baseline Deep Learning - Siamese MLP (encoder dùng chung cho 2 thuốc).
Tuần 7: so sánh --loss ce | wce | cb | focal (xem src/losses.py).

  python -m src.siamese_mlp --split random --loss ce
  python -m src.siamese_mlp --split cold   --loss ce
"""
import argparse, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.data_pipeline import load_processed, drug_matrix, get_split
from src.metrics import evaluate, per_class_report, append_result
from src.common import REPORT_DIR
from src.splits import fold_split
from src.losses import class_weights, FocalLoss


class SiameseMLP(nn.Module):
    def __init__(self, d_in, n_classes, hid=512, emb=256, drop=0.3):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, hid), nn.BatchNorm1d(hid), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(hid, emb), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(emb * 3, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, n_classes))

    def forward(self, xa, xb):
        ea, eb = self.enc(xa), self.enc(xb)
        return self.head(torch.cat([ea, eb, ea * eb], 1))  # giữ thứ tự (A,B)


def predict(model, D, d1, d2, dev, bs=4096):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(d1), bs):
            a, b = D[d1[i:i + bs]].to(dev), D[d2[i:i + bs]].to(dev)
            out.append(F.softmax(model(a, b), 1).cpu())
    return torch.cat(out).numpy()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["random", "cold"], default="random")
    p.add_argument("--features", default="morgan,maccs")
    p.add_argument("--loss", choices=["ce", "wce", "cb", "focal"], default="ce",
                   help="ce: cross-entropy thường; wce: có trọng số lớp; cb: class-balanced (effective number); focal: focal loss")
    p.add_argument("--gamma", type=float, default=2.0, help="gamma của focal loss")
    p.add_argument("--wce_power", type=float, default=0.5, help="trọng số lớp = (N/(K*n_c))**power")
    p.add_argument("--max_train", type=int, default=0, help="dùng cùng giá trị với ml_baseline để so sánh trên cùng tập con")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--wd", type=float, default=1e-5, help="weight decay")
    p.add_argument("--sched", choices=["none", "cosine"], default="none",
                   help="cosine: giảm dần tốc độ học về 0 trong --epochs epoch (giống train_gnn); nên đặt --patience lớn")
    p.add_argument("--hid", type=int, default=512, help="kích thước lớp ẩn")
    p.add_argument("--emb", type=int, default=256, help="kích thước vector thuốc")
    p.add_argument("--drop", type=float, default=0.3, help="dropout")
    p.add_argument("--tag", default="", help="nhãn cấu hình, ví dụ H512D0.3; ghi vào tên mô hình để các lần thử không ghi đè nhau")
    p.add_argument("--fold", type=int, default=-1, help="chỉ số fold 0..k-1 để chạy cross-validation; -1 = chia train/val/test cố định")
    p.add_argument("--k", type=int, default=5, help="số fold của cross-validation")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị huấn luyện: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else " (KHÔNG dùng GPU)"))

    pairs, feats = load_processed()
    names = tuple(a.features.split(","))
    D = torch.tensor(drug_matrix(feats, names, dtype=np.float32))
    K = int(pairs.label.max()) + 1
    if a.fold >= 0:   # cross-validation
        pairs["split_cv"] = fold_split(pairs, a.split, a.fold, a.k, a.seed).values
        sp = get_split(pairs, "split_cv")
        split_label, out_csv = f"{a.split}_cv{a.fold}", REPORT_DIR / "cv_results.csv"
    else:
        sp = get_split(pairs, f"split_{a.split}")
        split_label, out_csv = a.split, REPORT_DIR / "baseline_results.csv"
    tr, va, te = sp["train"], sp["val"], sp["test"]
    if a.max_train and len(tr) > a.max_train:
        tr = tr.sample(a.max_train, random_state=a.seed)  # giống cách lấy mẫu của ml_baseline
    d1, d2, y = (torch.tensor(tr.d1_idx.values), torch.tensor(tr.d2_idx.values), torch.tensor(tr.label.values))

    cnt = np.bincount(tr.label.values, minlength=K)
    w = None
    if a.loss == "wce":
        w = class_weights(cnt, "inv_pow", power=a.wce_power).to(dev)
    elif a.loss == "cb":
        w = class_weights(cnt, "effective").to(dev)
    if a.loss == "focal":
        criterion = FocalLoss(a.gamma).to(dev)
    else:
        criterion = lambda logits, target: F.cross_entropy(logits, target, weight=w)
    model = SiameseMLP(D.shape[1], K, hid=a.hid, emb=a.emb, drop=a.drop).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs) if a.sched == "cosine" else None
    best, bad, best_state, t0 = -1, 0, None, time.time()
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(y)); tot = 0
        for i in range(0, len(y), a.bs):
            idx = perm[i:i + a.bs]
            logits = model(D[d1[idx]].to(dev), D[d2[idx]].to(dev))
            loss = criterion(logits, y[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        if sched is not None:
            sched.step()
        pv = predict(model, D, va.d1_idx.values, va.d2_idx.values, dev)
        mf1 = evaluate(va.label.values, pv, K)["macro_f1"]
        print(f"epoch {ep+1:02d} loss={tot/len(y):.4f} val_macro_f1={mf1:.4f}")
        if mf1 > best:
            best, bad = mf1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    pt = predict(model, D, te.d1_idx.values, te.d2_idx.values, dev)
    res = evaluate(te.label.values, pt, K)
    suffix = {"ce": "", "wce": f"-WCE{a.wce_power:g}", "cb": "-CB", "focal": f"-FOCAL{a.gamma:g}"}[a.loss]
    name = "SiameseMLP" + suffix + (f"@{a.tag}" if a.tag else "")
    res.update(model=name, split=split_label, features="+".join(names), n_train=len(tr), seconds=round(time.time() - t0, 1), best_val_macro_f1=round(float(best), 4))
    append_result(res, out_csv)
    per_class_report(te.label.values, pt, K).to_csv(REPORT_DIR / f"per_class_{name}_{split_label}.csv")
    torch.save(best_state, REPORT_DIR / f"{name}_{split_label}.pt")
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})


if __name__ == "__main__":
    main()
