@echo off
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
set PYTHONUTF8=1
for %%S in (random cold) do (
  for /L %%F in (0,1,4) do (
    python -W ignore -m src.siamese_mlp --split %%S --fold %%F --epochs 40 --patience 40 --sched cosine --hid %2 --drop %1 --tag H%2D%1 >> reports\log_mlp_cv.txt 2>&1
  )
)
python -m src.cv_summary >> reports\log_mlp_cv.txt 2>&1
pause