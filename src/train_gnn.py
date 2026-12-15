"""Tuần 8-9: GNN trên đồ thị phân tử (dựng bằng RDKit) cho bài toán phân loại 86 loại tương tác.

Kiến trúc:  SMILES -> đồ thị (đỉnh 33 chiều, cạnh 7 chiều) -> GNN dùng chung cho 2 thuốc -> vector thuốc
            [eA, eB, eA*eB] -> MLP -> 86 lớp   (đầu phân loại giống Siamese MLP để so sánh công bằng)
Tùy chọn --features morgan,maccs : nối thêm fingerprint của từng thuốc vào vector thuốc (mô hình lai).

Chạy thử theo thứ tự:
  python -m src.train_gnn --split random --overfit 2000 --epochs 150 --bs 64 --drop 0   # kiểm tra mã: train accuracy phải lên gần 100%
  python -m src.train_gnn --split random --max_train 20000 --epochs 3   # đo thời gian mỗi epoch
  python -m src.train_gnn --split random                          # bản đầy đủ
  python -m src.train_gnn --split cold
  python -m src.train_gnn --split random --features morgan,maccs  # mô hình lai
Yêu cầu: data/processed/mol_graphs.pkl (python -m src.mol_graph) và torch_geometric.
"""
import argparse
import pickle
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool

from src.common import PROC_DIR, REPORT_DIR
from src.data_pipeline import load_processed, drug_matrix, get_split
from src.metrics import evaluate, per_class_report, append_result
from src.splits import fold_split
from src.losses import class_weights, FocalLoss


def load_graphs():
    with open(PROC_DIR / "mol_graphs.pkl", "rb") as f:
        gs = pickle.load(f)
    return [Data(x=torch.from_numpy(g["x"]), edge_index=torch.from_numpy(g["edge_index"]),
                 edge_attr=torch.from_numpy(g["edge_attr"])) for g in gs]


class DrugEncoder(nn.Module):
    """GNN có dùng đặc trưng liên kết (GINE), kết nối tắt, LayerNorm (không dùng BatchNorm để tránh rò rỉ thống kê)."""

    def __init__(self, d_node, d_edge, hid=128, emb=256, layers=3, drop=0.2):
        super().__init__()
        self.inp = nn.Linear(d_node, hid)
        self.convs = nn.ModuleList([
            GINEConv(nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid)), edge_dim=d_edge)
            for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(2 * hid, emb), nn.ReLU())
        self.drop = drop

    def forward(self, data):
        h = self.inp(data.x)
        for conv, norm in zip(self.convs, self.norms):
            h2 = F.relu(norm(conv(h, data.edge_index, data.edge_attr)))
            h = h + F.dropout(h2, self.drop, self.training)
        g = torch.cat([global_mean_pool(h, data.batch), global_max_pool(h, data.batch)], dim=1)
        return self.out(g)


class PairGNN(nn.Module):
    def __init__(self, d_node, d_edge, n_classes, d_fp=0, hid=128, emb=256, layers=3, drop=0.2):
        super().__init__()
        self.enc = DrugEncoder(d_node, d_edge, hid, emb, layers, drop)
        self.fp = nn.Sequential(nn.Linear(d_fp, emb), nn.ReLU()) if d_fp > 0 else None
        d_drug = emb * (2 if d_fp > 0 else 1)
        self.head = nn.Sequential(nn.Linear(3 * d_drug, 512), nn.ReLU(), nn.Dropout(drop), nn.Linear(512, n_classes))

    def embed(self, batch, fp):
        """Vector của MỌI thuốc trong batch đồ thị. Các đồ thị được xử lý độc lập (LayerNorm, gộp theo từng đồ thị,
        không có BatchNorm) nên thuốc val/test được mã hóa cùng lúc cũng không ảnh hưởng gì tới việc huấn luyện:
        chỉ các cặp train đóng góp vào hàm mất mát."""
        z = self.enc(batch)
        if self.fp is not None:
            z = torch.cat([z, self.fp(fp)], dim=1)
        return z

    def classify(self, z, ia, ib):
        a, b = z[ia], z[ib]
        return self.head(torch.cat([a, b, a * b], dim=1))   # giữ thứ tự (A,B)

    def forward(self, batch, fp, ia, ib):
        return self.classify(self.embed(batch, fp), ia, ib)


def run_batch(model, d1, d2, all_batch, fp_all, dev):
    """Mã hóa toàn bộ thuốc (một đồ thị lớn đã nằm sẵn trên GPU) rồi lấy ra các thuốc của lô cặp."""
    return model(all_batch, fp_all, d1.to(dev), d2.to(dev))


def predict(model, d1, d2, all_batch, fp_all, dev, bs=8192):
    model.eval()
    out = []
    with torch.no_grad():
        z = model.embed(all_batch, fp_all)               # mã hóa các thuốc đúng một lần
        for i in range(0, len(d1), bs):
            logits = model.classify(z, d1[i:i + bs].to(dev), d2[i:i + bs].to(dev))
            out.append(F.softmax(logits, dim=1).cpu())
    return torch.cat(out).numpy()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["random", "cold"], default="random")
    p.add_argument("--features", default="", help="để trống = chỉ GNN; ví dụ morgan,maccs = mô hình lai")
    p.add_argument("--loss", choices=["ce", "wce", "cb", "focal"], default="ce")
    p.add_argument("--wce_power", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--hid", type=int, default=128)
    p.add_argument("--emb", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--drop", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-5, help="weight decay (tăng lên 1e-4 nếu quá khớp, nhất là ở chia thuốc mới)")
    p.add_argument("--sched", choices=["none", "cosine"], default="none",
                   help="cosine: giảm dần tốc độ học về 0 trong --epochs epoch, giúp val Macro-F1 ổn định hơn; nên đặt --patience lớn")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--overfit", type=int, default=0, help="kiểm tra mã: học thuộc N cặp, không lưu kết quả")
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--tag", default="", help="nhãn cấu hình, ví dụ L3H128 (3 tầng, ẩn 128); ghi vào tên mô hình để các lần thử không ghi đè nhau")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị huấn luyện: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else " (KHÔNG dùng GPU)"))

    pairs, feats = load_processed()
    graphs = load_graphs()
    all_batch = Batch.from_data_list(graphs).to(dev)      # thứ tự đồ thị = chỉ số thuốc (idx)
    names = tuple(n for n in a.features.split(",") if n)
    fp_all = torch.tensor(drug_matrix(feats, names, dtype=np.float32)).to(dev) if names else None
    K = int(pairs.label.max()) + 1
    if a.fold >= 0:
        pairs["split_cv"] = fold_split(pairs, a.split, a.fold, a.k, a.seed).values
        sp = get_split(pairs, "split_cv")
        split_label, out_csv = f"{a.split}_cv{a.fold}", REPORT_DIR / "cv_results.csv"
    else:
        sp = get_split(pairs, f"split_{a.split}")
        split_label, out_csv = a.split, REPORT_DIR / "baseline_results.csv"
    tr, va, te = sp["train"], sp["val"], sp["test"]
    if a.max_train and len(tr) > a.max_train:
        tr = tr.sample(a.max_train, random_state=a.seed)
    if a.overfit:
        tr = tr.sample(min(a.overfit, len(tr)), random_state=a.seed)

    def tens(df):
        return (torch.tensor(df.d1_idx.values), torch.tensor(df.d2_idx.values), torch.tensor(df.label.values))
    d1, d2, y = tens(tr)

    cnt = np.bincount(tr.label.values, minlength=K)
    w = None
    if a.loss == "wce":
        w = class_weights(cnt, "inv_pow", power=a.wce_power).to(dev)
    elif a.loss == "cb":
        w = class_weights(cnt, "effective").to(dev)
    criterion = FocalLoss(a.gamma).to(dev) if a.loss == "focal" else (lambda lg, t: F.cross_entropy(lg, t, weight=w))

    model = PairGNN(graphs[0].x.shape[1], graphs[0].edge_attr.shape[1], K, d_fp=0 if fp_all is None else fp_all.shape[1],
                    hid=a.hid, emb=a.emb, layers=a.layers, drop=a.drop).to(dev)
    print(f"Số tham số: {sum(q.numel() for q in model.parameters()):,} | train {len(tr):,} | val {len(va):,} | test {len(te):,}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)

    best, bad, best_state, t0 = -1.0, 0, None, time.time()
    epochs = max(a.epochs, 40) if a.overfit else a.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if a.sched == "cosine" else None
    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(len(y))
        tot = 0.0
        for i in range(0, len(y), a.bs):
            idx = perm[i:i + a.bs]
            logits = run_batch(model, d1[idx], d2[idx], all_batch, fp_all, dev)
            loss = criterion(logits, y[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if sched is not None:
            sched.step()
        if a.overfit:
            pt = predict(model, d1, d2, all_batch, fp_all, dev)
            print(f"epoch {ep+1:02d} loss={tot/len(y):.4f} train_acc={(pt.argmax(1) == y.numpy()).mean():.4f} ({time.time()-t_ep:.0f}s)")
            continue
        v1, v2, vy = tens(va)
        pv = predict(model, v1, v2, all_batch, fp_all, dev)
        mf1 = evaluate(vy.numpy(), pv, K)["macro_f1"]
        print(f"epoch {ep+1:02d} loss={tot/len(y):.4f} val_macro_f1={mf1:.4f} ({time.time()-t_ep:.0f}s)")
        if mf1 > best:
            best, bad = mf1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    if a.overfit:
        print("Kiểm tra xong: nếu train_acc không lên gần 1.0 thì mã có lỗi.")
        return
    model.load_state_dict(best_state)
    t1, t2, ty = tens(te)
    pt = predict(model, t1, t2, all_batch, fp_all, dev)
    res = evaluate(ty.numpy(), pt, K)
    suffix = {"ce": "", "wce": f"-WCE{a.wce_power:g}", "cb": "-CB", "focal": f"-FOCAL{a.gamma:g}"}[a.loss]
    name = "GNN" + ("+FP" if names else "") + suffix + (f"@{a.tag}" if a.tag else "")
    res.update(model=name, split=split_label, features="graph" + ("+" + "+".join(names) if names else ""),
               n_train=len(tr), seconds=round(time.time() - t0, 1), best_val_macro_f1=round(float(best), 4))
    append_result(res, out_csv)
    per_class_report(ty.numpy(), pt, K).to_csv(REPORT_DIR / f"per_class_{name}_{split_label}.csv")
    torch.save(best_state, REPORT_DIR / f"{name}_{split_label}.pt")
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})


if __name__ == "__main__":
    main()
