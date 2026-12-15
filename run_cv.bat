@echo off
rem Cross-validation 5-fold: Siamese MLP + Random Forest, hai cach chia (random va cold).
rem Doi duong dan ben duoi neu thu muc du an cua ban khac.
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
set PYTHONUTF8=1
echo Bat dau: %date% %time% >> reports\log_cv.txt
for %%S in (random cold) do (
  for /L %%F in (0,1,4) do (
    python -m src.siamese_mlp --split %%S --fold %%F >> reports\log_cv.txt 2>&1
  )
)
for %%S in (random cold) do (
  for /L %%F in (0,1,4) do (
    python -m src.ml_baseline --split %%S --fold %%F --models rf --rf_trees 50 --rf_min_leaf 5 --n_jobs 4 >> reports\log_cv.txt 2>&1
  )
)
python -m src.cv_summary >> reports\log_cv.txt 2>&1
echo Ket thuc: %date% %time% >> reports\log_cv.txt
pause
