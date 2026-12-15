@echo off
rem XGBoost cross-validation 5-fold. Moi lan chay khoang 30-40 phut tren du lieu day du => ca bo khoang 5-7 gio (uoc luong).
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
set PYTHONUTF8=1
echo Bat dau XGB: %date% %time% >> reports\log_cv_xgb.txt
for %%S in (random cold) do (
  for /L %%F in (0,1,4) do (
    python -m src.ml_baseline --split %%S --fold %%F --models xgb --xgb_rounds 100 --n_jobs 4 >> reports\log_cv_xgb.txt 2>&1
  )
)
python -m src.cv_summary >> reports\log_cv_xgb.txt 2>&1
echo Ket thuc XGB: %date% %time% >> reports\log_cv_xgb.txt
pause
