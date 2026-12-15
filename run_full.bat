@echo off
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
echo Bat dau: %date% %time% >> reports\log_full.txt
python -m src.siamese_mlp --split random >> reports\log_full.txt 2>&1
python -m src.siamese_mlp --split cold >> reports\log_full.txt 2>&1
python -m src.ml_baseline --split random --models rf --rf_trees 50 --rf_min_leaf 5 --n_jobs 4 >> reports\log_full.txt 2>&1
python -m src.ml_baseline --split cold --models rf --rf_trees 50 --rf_min_leaf 5 --n_jobs 4 >> reports\log_full.txt 2>&1
python -m src.ml_baseline --split random --models xgb --xgb_rounds 100 --n_jobs 4 >> reports\log_full.txt 2>&1
python -m src.ml_baseline --split cold --models xgb --xgb_rounds 100 --n_jobs 4 >> reports\log_full.txt 2>&1
python -m src.results_table >> reports\log_full.txt 2>&1
echo Ket thuc: %date% %time% >> reports\log_full.txt
pause