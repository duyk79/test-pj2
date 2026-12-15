@echo off
rem Cross-validation 5-fold cho GNN thuan (chi do thi), cau hinh da chon: thuoc moi L3H64, ngau nhien L4H128
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
set PYTHONUTF8=1
echo Bat dau: %date% %time% >> reports\log_gnn_cv_pure.txt
for /L %%F in (0,1,4) do (
  python -W ignore -m src.train_gnn --split cold --fold %%F --epochs 40 --sched cosine --patience 40 --layers 3 --hid 64 --tag L3H64 >> reports\log_gnn_cv_pure.txt 2>&1
)
for /L %%F in (0,1,4) do (
  python -W ignore -m src.train_gnn --split random --fold %%F --epochs 40 --sched cosine --patience 40 --layers 4 --hid 128 --tag L4H128 >> reports\log_gnn_cv_pure.txt 2>&1
)
python -m src.cv_summary >> reports\log_gnn_cv_pure.txt 2>&1
python -m src.paired_compare --a GNN --b GNN+FP >> reports\log_gnn_cv_pure.txt 2>&1
copy /Y reports\cv_so_sanh_cap.md reports\cv_so_sanh_GNN_vs_GNNFP.md
python -m src.paired_compare --a GNN --b SiameseMLP@H512D0.5 >> reports\log_gnn_cv_pure.txt 2>&1
copy /Y reports\cv_so_sanh_cap.md reports\cv_so_sanh_GNN_vs_MLP.md
echo Ket thuc: %date% %time% >> reports\log_gnn_cv_pure.txt
pause
