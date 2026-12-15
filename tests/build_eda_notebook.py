"""Sinh notebooks/03_EDA.ipynb (không cần nbformat)."""
import json
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md("# Tuần 3 - EDA bộ dữ liệu DrugBank DDI\nMục tiêu: kiểm tra nhãn, dữ liệu thiếu, trùng lặp, mất cân bằng, và rút ra quyết định cho các bước sau.")
code("""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent) if Path.cwd().name == 'notebooks' else str(Path.cwd()))
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from src.common import load_raw, make_pair_key, FIG_DIR, REPORT_DIR, ensure_dirs
ensure_dirs()
df = load_raw()
summary = {}
df.head()
""")
md("## 1. Quy mô và dữ liệu thiếu")
code("""
df['drug1_id'] = df['drug1_id'].astype(str); df['drug2_id'] = df['drug2_id'].astype(str)
all_ids = pd.unique(pd.concat([df.drug1_id, df.drug2_id]))
summary.update(n_rows=len(df), n_drugs=len(all_ids), n_classes=int(df.label.nunique()))
print(summary)
print('Giá trị thiếu mỗi cột:'); print(df.isna().sum())
print('SMILES rỗng:', int((df.drug1_smiles.fillna('').str.strip()=='').sum() + (df.drug2_smiles.fillna('').str.strip()=='').sum()))
# mỗi drug_id có đúng 1 SMILES?
sm = pd.concat([df[['drug1_id','drug1_smiles']].set_axis(['id','smi'],axis=1), df[['drug2_id','drug2_smiles']].set_axis(['id','smi'],axis=1)]).dropna()
conflict = sm.groupby('id').smi.nunique()
print('Thuốc có >1 SMILES khác nhau:', int((conflict>1).sum()))
summary['drugs_multi_smiles'] = int((conflict>1).sum())
""")
md("## 2. Trùng lặp và tính đối xứng (A,B) vs (B,A)\nQuan trọng cho cách chia tập: nếu (A,B) ở train và (B,A) ở test sẽ gây rò rỉ dữ liệu.")
code("""
summary['exact_duplicate_rows'] = int(df.duplicated(['drug1_id','drug2_id','label']).sum())
summary['self_pairs'] = int((df.drug1_id==df.drug2_id).sum())
same_dir_multi_label = df.groupby(['drug1_id','drug2_id']).label.nunique()
summary['ordered_pairs_multi_label'] = int((same_dir_multi_label>1).sum())
df['pair_key'] = make_pair_key(df.drug1_id, df.drug2_id).values
g = df.groupby('pair_key').size()
summary['unordered_pairs'] = int(len(g))
summary['unordered_pairs_in_both_directions'] = int((g>1).sum())
# trong các cặp xuất hiện cả 2 chiều: nhãn 2 chiều có giống nhau không?
both = df[df.pair_key.isin(g[g>1].index)]
same_label = both.groupby('pair_key').label.nunique().eq(1).mean() if len(both) else float('nan')
summary['both_dir_same_label_ratio'] = float(same_label)
for k in ['exact_duplicate_rows','self_pairs','ordered_pairs_multi_label','unordered_pairs','unordered_pairs_in_both_directions','both_dir_same_label_ratio']:
    print(k, summary[k])
""")
md("## 3. Phân bố nhãn và mức độ mất cân bằng")
code("""
vc = df.label.value_counts()
summary['imbalance_ratio_max_min'] = float(vc.iloc[0]/vc.iloc[-1])
summary['classes_lt_100_samples'] = int((vc<100).sum())
summary['top5_classes_share'] = float(vc.iloc[:5].sum()/len(df))
fig, ax = plt.subplots(1,2, figsize=(13,4))
ax[0].bar(range(1, len(vc)+1), vc.values); ax[0].set_yscale('log')
ax[0].set_xlabel('Thứ hạng của loại tương tác (1 = nhiều mẫu nhất)'); ax[0].set_ylabel('Số mẫu'); ax[0].set_title('Số mẫu của từng loại tương tác (trục dọc theo thang logarit)')
ax[1].plot(range(1, len(vc)+1), np.cumsum(vc.values)/vc.sum()*100); ax[1].set_xlabel('Số loại tương tác lớn nhất được gộp (top-k)'); ax[1].set_ylabel('% tổng số mẫu'); ax[1].set_title('Top-k loại lớn nhất chiếm bao nhiêu % dữ liệu')
plt.tight_layout(); plt.savefig(FIG_DIR/'label_distribution.png', dpi=150); plt.show()
from src.common import LABEL_MAP_JSON
lm = json.loads(LABEL_MAP_JSON.read_text(encoding='utf-8')) if LABEL_MAP_JSON.exists() else {}
pd.set_option('display.max_colwidth', None)
for name, part in (('10 loại nhiều mẫu nhất', vc.head(10)), ('10 loại ít mẫu nhất', vc.tail(10))):
    t = pd.DataFrame({'so_mau': part}); t['mo_ta'] = [lm.get(str(i), '') for i in t.index]
    print(name); print(t.to_string()); print()
print({k: summary[k] for k in ['imbalance_ratio_max_min','classes_lt_100_samples','top5_classes_share']})
""")
md("## 4. Mức độ tương tác của từng thuốc (nguy cơ cold-start)")
code("""
deg = pd.concat([df.drug1_id, df.drug2_id]).value_counts()
summary['degree_median'] = float(deg.median()); summary['degree_max'] = int(deg.max())
summary['drugs_degree_lt_10'] = int((deg<10).sum())
density = summary['unordered_pairs'] / (summary['n_drugs']*(summary['n_drugs']-1)/2)
summary['density'] = float(density)
fig, ax = plt.subplots(figsize=(6,4))
ax.hist(deg.values, bins=50); ax.set_yscale('log'); ax.set_xlabel('Số cặp tương tác của mỗi thuốc'); ax.set_ylabel('Số thuốc'); ax.set_title('Phân bố số tương tác của mỗi thuốc (trục dọc theo thang logarit)')
plt.tight_layout(); plt.savefig(FIG_DIR/'drug_degree.png', dpi=150); plt.show()
print({k: summary[k] for k in ['degree_median','degree_max','drugs_degree_lt_10','density']})
""")
md("## 5. Độ dài SMILES (ảnh hưởng chi phí xử lý và đồ thị phân tử)")
code("""
lens = sm.drop_duplicates('id').smi.str.len()
summary['smiles_len_median'] = float(lens.median()); summary['smiles_len_p99'] = float(lens.quantile(.99)); summary['smiles_len_max'] = int(lens.max())
fig, ax = plt.subplots(figsize=(6,4)); ax.hist(lens.values, bins=50); ax.set_xlabel('Độ dài SMILES'); ax.set_ylabel('Số thuốc')
plt.tight_layout(); plt.savefig(FIG_DIR/'smiles_length.png', dpi=150); plt.show()
print({k: summary[k] for k in ['smiles_len_median','smiles_len_p99','smiles_len_max']})
""")
md("## 6. Kết luận EDA và quyết định cho bước sau")
code("""
(REPORT_DIR/'eda_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
print(json.dumps(summary, indent=1, ensure_ascii=False))
""")
md("""
**Điền nhận xét của bạn sau khi chạy (gợi ý):**
1. Mất cân bằng: lớp lớn nhất / nhỏ nhất = ?  -> dùng Macro-F1 + AUPR; thử Weighted CE (tuần 7).
2. Hai chiều (A,B)/(B,A): bao nhiêu cặp xuất hiện cả hai? nhãn có giống nhau không? -> quyết định giữ đặc trưng có thứ tự và gom cặp khi chia tập.
3. Thuốc ít tương tác -> kịch bản cold-start (thuốc mới) cần đánh giá riêng.
4. Không có mẫu âm tự nhiên -> bài toán chính là phân loại loại tương tác, negative sampling chỉ cần cho biến thể nhị phân.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "03_EDA.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out)
