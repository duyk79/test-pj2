"""Giai đoạn 3: mô hình theo hướng CMCL-DDI cho bài toán đa lớp (86 loại tương tác).

Cấu trúc:
  đồ thị phân tử (RDKit) -> GNN mức nguyên tử -> gộp các nguyên tử thành MẢNH BRICS -> self-attention giữa các mảnh của cùng thuốc
  -> vector thuốc (đồ thị)  [+ vector fingerprint Morgan/MACCS của thuốc đó]
  -> ghép [eA, eB, eA*eB] -> MLP -> 86 lớp
Các công tắc (để làm ablation):
  --cross  : cross-attention giữa các mảnh của thuốc A và các mảnh của thuốc B trước khi gộp (ý tưởng của SSI-DDI/SA-DDI, KHÔNG có trong CMCL-DDI)
  --cl L   : thêm hàm mất mát tương phản (InfoNCE) kéo vector đồ thị và vector fingerprint của CÙNG một thuốc lại gần nhau, trọng số L
             (ý tưởng cross-view của CMCL-DDI; ở đây góc nhìn thứ hai là fingerprint thay cho chuỗi SMILES/MolBERT)
  --features morgan,maccs : fingerprint nối vào vector thuốc (mặc định); để trống = chỉ đồ thị (không dùng được với --cl)

Chạy thử theo thứ tự:
  python -m src.train_frag --split random --overfit 2000 --epochs 150 --bs 64 --drop 0     # kiểm tra mã
  python -W ignore -m src.train_frag --split cold --epochs 40 --sched cosine --patience 40 --layers 3 --hid 64 --tag L3H64
Yêu cầu: data/processed/mol_graphs.pkl (có frag_id: python -m src.mol_graph) và torch_geometric.
"""
import argparse
import pickle
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINEConv

from src.common import PROC_DIR, REPORT_DIR
from src.data_pipeline import load_processed, drug_matrix, get_split
from src.metrics import evaluate, per_class_report, append_result
from src.splits import fold_split


def load_graphs_frag(max_frag):
    """Trả về (danh sách Data, frag_slot). frag_slot[a] = drug_idx * max_frag + min(frag_id, max_frag-1) cho từng nguyên tử a
    (thứ tự nguyên tử khớp Batch.from_data_list); các mảnh thứ max_frag trở đi được gộp vào mảnh cuối."""
    with open(PROC_DIR / "mol_graphs.pkl", "rb") as f:
        gs = pickle.load(f)
    data, slots = [], []
    for i, g in enumerate(gs):
        if "frag_id" not in g:
            raise RuntimeError("mol_graphs.pkl chưa có frag_id: chạy lại python -m src.mol_graph bản mới.")
        data.append(Data(x=torch.from_numpy(g["x"]), edge_index=torch.from_numpy(g["edge_index"]),
                         edge_attr=torch.from_numpy(g["edge_attr"])))
        slots.append(i * max_frag + np.minimum(g["frag_id"], max_frag - 1))
    return data, torch.from_numpy(np.concatenate(slots)).long()


class AtomEncoder(nn.Module):
    """GINE nhiều tầng, trả về vector của TỪNG nguyên tử."""

    def __init__(self, d_node, d_edge, hid, layers, drop):
        super().__init__()
        self.inp = nn.Linear(d_node, hid)
        self.convs = nn.ModuleList([
            GINEConv(nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid)), edge_dim=d_edge)
            for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        self.drop = drop

    def forward(self, data):
        h = self.inp(data.x)
        for conv, norm in zip(self.convs, self.norms):
            h2 = F.relu(norm(conv(h, data.edge_index, data.edge_attr)))
            h = h + F.dropout(h2, self.drop, self.training)
        return h


class FragModel(nn.Module):
    def __init__(self, d_node, d_edge, n_classes, d_fp=0, hid=128, emb=256, layers=3, heads=4, drop=0.2,
                 cross=False, max_frag=32):
        super().__init__()
        self.max_frag = max_frag
        self.atom = AtomEncoder(d_node, d_edge, hid, layers, drop)
        layer = nn.TransformerEncoderLayer(d_model=hid, nhead=heads, dim_feedforward=2 * hid, dropout=drop, batch_first=True)
        self.frag_tf = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.cross = nn.MultiheadAttention(hid, heads, dropout=drop, batch_first=True) if cross else None
        self.cross_norm = nn.LayerNorm(hid) if cross else None
        self.pool_proj = nn.Sequential(nn.Linear(2 * hid, emb), nn.ReLU())
        self.fp = nn.Sequential(nn.Linear(d_fp, emb), nn.ReLU()) if d_fp > 0 else None
        d_drug = emb * (2 if d_fp > 0 else 1)
        self.head = nn.Sequential(nn.Linear(3 * d_drug, 512), nn.ReLU(), nn.Dropout(drop), nn.Linear(512, n_classes))
        self.proj_g = nn.Linear(emb, 128)       # chiếu cho hàm mất mát tương phản
        self.proj_f = nn.Linear(emb, 128) if d_fp > 0 else None

    def tokens(self, batch, frag_slot, n_drugs):
        """Vector của từng mảnh BRICS: trung bình các nguyên tử trong mảnh, rồi self-attention giữa các mảnh cùng thuốc."""
        h = self.atom(batch)                                                  # [n_atom, hid]
        S = self.max_frag
        sums = torch.zeros(n_drugs * S, h.shape[1], device=h.device).index_add_(0, frag_slot, h)
        cnt = torch.zeros(n_drugs * S, device=h.device).index_add_(0, frag_slot, torch.ones(h.shape[0], device=h.device))
        tok = (sums / cnt.clamp(min=1).unsqueeze(1)).view(n_drugs, S, -1)
        pad = (cnt == 0).view(n_drugs, S)                                     # True = ô trống (thuốc có ít hơn S mảnh)
        tok = self.frag_tf(tok, src_key_padding_mask=pad)
        return tok, pad

    def pool(self, tok, pad):
        """Gộp các mảnh thành một vector thuốc: trung bình và max (bỏ qua ô trống)."""
        m = (~pad).unsqueeze(-1).float()
        mean = (tok * m).sum(1) / m.sum(1).clamp(min=1)
        mx = tok.masked_fill(pad.unsqueeze(-1), -1e9).max(1).values
        return self.pool_proj(torch.cat([mean, mx], dim=1))

    def encode_all(self, batch, frag_slot, n_drugs, fp_all):
        tok, pad = self.tokens(batch, frag_slot, n_drugs)
        vec = self.pool(tok, pad)                                             # [n_drugs, emb]
        fpe = self.fp(fp_all) if self.fp is not None else None
        return tok, pad, vec, fpe

    def logits(self, enc, d1, d2):
        tok, pad, vec, fpe = enc
        if self.cross is None:
            za, zb = vec[d1], vec[d2]
        else:
            ta, tb, pa, pb = tok[d1], tok[d2], pad[d1], pad[d2]
            oa, _ = self.cross(ta, tb, tb, key_padding_mask=pb, need_weights=False)
            ob, _ = self.cross(tb, ta, ta, key_padding_mask=pa, need_weights=False)
            za = self.pool(self.cross_norm(ta + oa), pa)
            zb = self.pool(self.cross_norm(tb + ob), pb)
        if fpe is not None:
            za, zb = torch.cat([za, fpe[d1]], dim=1), torch.cat([zb, fpe[d2]], dim=1)
        return self.head(torch.cat([za, zb, za * zb], dim=1))

    def cl_loss(self, enc, drugs, tau):
        """InfoNCE đối xứng giữa vector đồ thị và vector fingerprint của cùng một thuốc (thuốc khác trong lô là mẫu âm)."""
        _, _, vec, fpe = enc
        g = F.normalize(self.proj_g(vec[drugs]), dim=1)
        f = F.normalize(self.proj_f(fpe[drugs]), dim=1)
        logits = g @ f.t() / tau
        labels = torch.arange(len(drugs), device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def predict(model, d1, d2, all_batch, frag_slot, fp_all, dev, bs=2048):
    model.eval()
    out = []
    with torch.no_grad():
        enc = model.encode_all(all_batch, frag_slot, all_batch.num_graphs, fp_all)
        for i in range(0, len(d1), bs):
            lg = model.logits(enc, d1[i:i + bs].to(dev), d2[i:i + bs].to(dev))
            out.append(F.softmax(lg, dim=1).cpu())
    return torch.cat(out).numpy()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["random", "cold"], default="random")
    p.add_argument("--features", default="morgan,maccs")
    p.add_argument("--cross", action="store_true")
    p.add_argument("--cl", type=float, default=0.0, help="trọng số hàm mất mát tương phản (0 = tắt); thử 0.1")
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--max_frag", type=int, default=32)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--hid", type=int, default=128)
    p.add_argument("--emb", type=int, default=256)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--drop", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-5)
    p.add_argument("--sched", choices=["none", "cosine"], default="none")
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--overfit", type=int, default=0)
    p.add_argument("--fold", type=int, default=-1)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--tag", default="")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    names = tuple(n for n in a.features.split(",") if n)
    if a.cl > 0 and not names:
        raise SystemExit("--cl cần --features (cần góc nhìn fingerprint để căn chỉnh).")
    if a.hid % a.heads != 0:
        raise SystemExit("--hid phải chia hết cho --heads.")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị huấn luyện: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else " (KHÔNG dùng GPU)"))

    pairs, feats = load_processed()
    graphs, frag_slot = load_graphs_frag(a.max_frag)
    all_batch = Batch.from_data_list(graphs).to(dev)
    frag_slot = frag_slot.to(dev)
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

    model = FragModel(graphs[0].x.shape[1], graphs[0].edge_attr.shape[1], K, d_fp=0 if fp_all is None else fp_all.shape[1],
                      hid=a.hid, emb=a.emb, layers=a.layers, heads=a.heads, drop=a.drop, cross=a.cross,
                      max_frag=a.max_frag).to(dev)
    print(f"Số tham số: {sum(q.numel() for q in model.parameters()):,} | train {len(tr):,} | val {len(va):,} | test {len(te):,}")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    epochs = max(a.epochs, 40) if a.overfit else a.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if a.sched == "cosine" else None

    best, bad, best_state, t0 = -1.0, 0, None, time.time()
    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(len(y))
        tot = tot_cl = 0.0
        for i in range(0, len(y), a.bs):
            idx = perm[i:i + a.bs]
            enc = model.encode_all(all_batch, frag_slot, len(graphs), fp_all)
            logits = model.logits(enc, d1[idx].to(dev), d2[idx].to(dev))
            loss = F.cross_entropy(logits, y[idx].to(dev))
            if a.cl > 0:
                u = torch.unique(torch.cat([d1[idx], d2[idx]])).to(dev)    # chỉ các thuốc có trong lô train
                l_cl = model.cl_loss(enc, u, a.tau)
                tot_cl += l_cl.item() * len(idx)
                loss = loss + a.cl * l_cl
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if sched is not None:
            sched.step()
        extra = f" cl={tot_cl/len(y):.4f}" if a.cl > 0 else ""
        if a.overfit:
            pt = predict(model, d1, d2, all_batch, frag_slot, fp_all, dev)
            print(f"epoch {ep+1:02d} loss={tot/len(y):.4f}{extra} train_acc={(pt.argmax(1) == y.numpy()).mean():.4f} ({time.time()-t_ep:.0f}s)")
            continue
        v1, v2, vy = tens(va)
        pv = predict(model, v1, v2, all_batch, frag_slot, fp_all, dev)
        mf1 = evaluate(vy.numpy(), pv, K)["macro_f1"]
        print(f"epoch {ep+1:02d} loss={tot/len(y):.4f}{extra} val_macro_f1={mf1:.4f} ({time.time()-t_ep:.0f}s)")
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
    pt = predict(model, t1, t2, all_batch, frag_slot, fp_all, dev)
    res = evaluate(ty.numpy(), pt, K)
    name = "FRAG" + ("X" if a.cross else "") + ("+FP" if names else "") + ("+CL" if a.cl > 0 else "") + (f"@{a.tag}" if a.tag else "")
    res.update(model=name, split=split_label, features="frag" + ("+" + "+".join(names) if names else ""),
               n_train=len(tr), seconds=round(time.time() - t0, 1), best_val_macro_f1=round(float(best), 4))
    append_result(res, out_csv)
    per_class_report(ty.numpy(), pt, K).to_csv(REPORT_DIR / f"per_class_{name}_{split_label}.csv")
    torch.save(best_state, REPORT_DIR / f"{name}_{split_label}.pt")
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})


if __name__ == "__main__":
    main()
