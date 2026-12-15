"""Kiểm thử luồng dữ liệu bằng dữ liệu GIẢ (không cần RDKit/torch/mạng).
Chạy:  python tests/smoke_test.py      (dữ liệu giả ghi vào thư mục tạm, không đụng data/ thật)
"""
import sys, json, tempfile, shutil, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd
import src.common as C

tmp = Path(tempfile.mkdtemp())
for name in ("RAW_CSV", "LABEL_MAP_JSON", "PROC_DIR", "REPORT_DIR", "FIG_DIR"):
    pass
C.RAW_CSV = tmp / "raw" / "drugbank_ddi.csv"; C.PROC_DIR = tmp / "proc"
C.REPORT_DIR = tmp / "reports"; C.FIG_DIR = C.REPORT_DIR / "figures"; C.LABEL_MAP_JSON = tmp / "raw" / "label_map.json"
C.ensure_dirs()

rng = np.random.default_rng(0)
nd, n, K = 300, 20000, 15
smiles = ["".join(rng.choice(list("CNOc1()="), size=rng.integers(8, 40))) for _ in range(nd)]
ids = [f"DB{i:05d}" for i in range(nd)]
p = 1 / np.arange(1, K + 1) ** 1.2; p /= p.sum()
a, b = rng.integers(0, nd, n), rng.integers(0, nd, n)
keep = a != b
a, b = a[keep], b[keep]
lab = rng.choice(K, size=len(a), p=p) + 1
sig = (np.array(ids)[a] + "|" + np.array(ids)[b])
df = pd.DataFrame({"drug1_id": np.array(ids)[a], "drug1_smiles": np.array(smiles)[a],
                   "drug2_id": np.array(ids)[b], "drug2_smiles": np.array(smiles)[b], "label": lab})
rev = df.sample(2000, random_state=1).rename(columns={"drug1_id": "drug2_id", "drug2_id": "drug1_id",
                                                      "drug1_smiles": "drug2_smiles", "drug2_smiles": "drug1_smiles"})
df = pd.concat([df, rev[df.columns]], ignore_index=True)
# làm tín hiệu: nhãn phụ thuộc nhẹ vào thuốc A để mô hình học được
df.loc[df.sample(frac=.5, random_state=2).index, "label"] = (df.drug1_id.str[-3:].astype(int) % K + 1)
df.to_csv(C.RAW_CSV, index=False)

C.LABEL_MAP_JSON.write_text(json.dumps({str(i): f'#Drug1 test effect {i} on #Drug2' for i in range(1, K + 1)}))
# 1) báo cáo cấu trúc (Tuần 2)
import src.data_report as DR
for mod in (DR,):
    for k in ("REPORT_DIR", "LABEL_MAP_JSON"): setattr(mod, k, getattr(C, k))
    mod.load_raw = lambda: C.load_raw(C.RAW_CSV)
DR.main(); assert (C.REPORT_DIR / "W2_bao_cao_cau_truc_du_lieu.md").exists()

# 2) chạy toàn bộ cell notebook EDA (Tuần 3)
nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "03_EDA.ipynb").read_text(encoding="utf-8"))
g = {"__name__": "nb"}
src0 = "".join(nb["cells"][1]["source"]).replace("df = load_raw()", "from src.common import RAW_CSV\ndf = load_raw(RAW_CSV)")
C.load_raw.__defaults__ = (C.RAW_CSV,)
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        exec("".join(cell["source"]), g)
assert (C.REPORT_DIR / "eda_summary.json").exists()

# 3) pipeline đặc trưng + chia tập (Tuần 4) với featurizer giả (băm ký tự SMILES)
import src.build_dataset as BD
BD.PROC_DIR = C.PROC_DIR
def fake_featurizer(s):
    v = np.zeros(256, np.uint8)
    for i in range(len(s) - 1): v[zlib.crc32(s[i:i + 2].encode()) % 256] = 1
    return {"morgan": v, "maccs": v[:40].copy(), "desc": np.array([len(s)], np.float32)}
pairs, drugs, feats = BD.build_dataset(fake_featurizer, proc_dir=C.PROC_DIR, raw=C.load_raw(C.RAW_CSV))
# kiểm tra không rò rỉ
r = pairs[pairs.split_random != "x"]
sp = r.groupby("pair_key").split_random.nunique()
assert (sp == 1).all(), "(A,B) và (B,A) bị tách khác tập!"
tr_d = set(pairs[pairs.split_cold == "train"].d1_idx) | set(pairs[pairs.split_cold == "train"].d2_idx)
te = pairs[pairs.split_cold == "test"]
assert not (set(te.d1_idx) & set(te.d2_idx) & set()), ""
val_d = set(pairs[pairs.split_cold == "val"].d1_idx) | set(pairs[pairs.split_cold == "val"].d2_idx)
print("cold: số thuốc train =", len(tr_d), "| test có thuốc mới:", int((~te.d1_idx.isin(tr_d) | ~te.d2_idx.isin(tr_d)).all()))
assert (~te.d1_idx.isin(tr_d) | ~te.d2_idx.isin(tr_d)).all()

# 4) negative sampling
from src.negative_sampling import sample_negatives
neg = sample_negatives(pairs[["d1_idx", "d2_idx"]], len(drugs), ratio=0.2)
known = set(zip(np.minimum(pairs.d1_idx, pairs.d2_idx), np.maximum(pairs.d1_idx, pairs.d2_idx)))
assert all((min(x, y), max(x, y)) not in known for x, y in zip(neg.d1_idx, neg.d2_idx)); print("negative sampling OK:", len(neg))

# 5) baseline RF (Tuần 5-6)
import src.data_pipeline as DP, src.ml_baseline as ML, src.metrics as M
for mod in (DP, ML, M):
    for k in ("PROC_DIR", "REPORT_DIR"):
        if hasattr(mod, k): setattr(mod, k, getattr(C, k))
DP.load_processed.__defaults__ = (C.PROC_DIR,)
M.append_result.__defaults__ = (C.REPORT_DIR / "baseline_results.csv",)
for sp_name in ("random", "cold"):
    ML.main(["--split", sp_name, "--models", "rf,xgb", "--rf_trees", "20", "--features", "morgan,maccs"])
import src.results_table as RT; RT.REPORT_DIR = C.REPORT_DIR; RT.main()
print("SMOKE TEST PASSED; tmp =", tmp)
