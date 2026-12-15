# Project 2 - Dự đoán tương tác thuốc-thuốc (DDI) bằng GNN
Mã nguồn cho sản phẩm **Tuần 1-6** (phần GNN từ tuần 8 sẽ dùng lại cùng pipeline).

## Cài đặt
```bash
pip install -r requirements.txt     # khuyến nghị Colab hoặc máy có >=16 GB RAM
```

## Quy trình chạy (chạy tại thư mục gốc dự án)
| Tuần | Lệnh | Sản phẩm |
|---|---|---|
| 1 | (đọc file `W1_Tong_quan_DDI` đã giao kèm, tự chỉnh sửa theo cách hiểu của bạn) | Tài liệu tổng quan + đặc tả vào/ra |
| 2 | `python -m src.download_data` <br> `python -m src.data_report` | `data/raw/drugbank_ddi.csv`, `reports/W2_bao_cao_cau_truc_du_lieu.md` |
| 3 | mở `notebooks/03_EDA.ipynb`, Run All | Notebook EDA, `reports/figures/*.png`, `reports/eda_summary.json` |
| 4 | `python -m src.build_dataset` | `data/processed/` (đặc trưng, `pairs.csv` với 2 kiểu chia tập), module `src/features.py`, `src/splits.py`, `src/negative_sampling.py` |
| 5-6 | `python -m src.ml_baseline --split random` và `--split cold` <br> `python -m src.siamese_mlp --split random` và `--split cold` <br> `python -m src.results_table` | `reports/baseline_results.csv`, `reports/W6_bang_doi_chuan.md`, `reports/per_class_*.csv` |
| 7 (làm trước nếu kịp) | `python -m src.siamese_mlp --loss wce` | so sánh CE và Weighted CE |

## Quyết định thiết kế (cần ghi vào báo cáo)
- **Bài toán chính**: phân loại *loại tương tác* (đa lớp) trên DrugBank; mọi cặp đều là mẫu dương nên *không cần* negative sampling. `negative_sampling.py` chỉ dành cho biến thể nhị phân (có/không), kèm cảnh báo cặp "chưa biết" ≠ "không tương tác".
- **Đặc trưng có thứ tự** [f(A), f(B)]: nhãn DrugBank phụ thuộc vai trò A/B; notebook EDA kiểm tra số cặp xuất hiện cả hai chiều và nhãn hai chiều có giống nhau không.
- **Hai kịch bản chia tập**: `random` (phân tầng theo nhãn, gom (A,B)/(B,A) cùng tập để tránh rò rỉ) và `cold` (thuốc ở val/test không có trong train).
- **Chỉ số**: Accuracy, Macro-F1, Weighted-F1, Macro ROC-AUC, Macro AUPR. Với dữ liệu mất cân bằng, Macro-F1 và AUPR quan trọng hơn Accuracy.

## Kiểm thử đã làm
`python tests/smoke_test.py` chạy toàn bộ luồng (báo cáo, EDA, chia tập, negative sampling, Random Forest, bảng kết quả) trên dữ liệu giả. **Chưa kiểm thử với RDKit, XGBoost, PyTorch và dữ liệu DrugBank thật** (môi trường tạo mã không có mạng và các thư viện này): `features.py` (RDKit), `siamese_mlp.py` (PyTorch) và nhánh XGBoost cần bạn chạy thử; nếu có lỗi, gửi lại traceback để sửa.

## Lưu ý tài nguyên
- Random Forest với ~150k cặp x ~4.4k chiều tốn nhiều RAM: dùng `--max_train 50000 --rf_trees 50` nếu máy yếu.
- Số liệu (số cặp, số thuốc, số lớp) lấy từ báo cáo tự sinh ở bước tuần 2, không điền tay.
