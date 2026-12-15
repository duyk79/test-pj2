@echo off
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
set PYTHONUTF8=1
for /L %%F in (0,1,4) do (
  python -W ignore -m src.train_gnn --split cold --fold %%F --features morgan,maccs --epochs 40 --sched cosine --patience 40 --layers 3 --hid 64 --tag L3H64 >> reports\log_gnn_cv.txt 2>&1
)
for /L %%F in (0,1,4) do (
  python -W ignore -m src.train_gnn --split random --fold %%F --features morgan,maccs --epochs 40 --sched cosine --patience 40 --layers 4 --hid 128 --tag L4H128 >> reports\log_gnn_cv.txt 2>&1
)
python -m src.cv_summary >> reports\log_gnn_cv.txt 2>&1
pause