@echo off
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
set PYTHONUTF8=1
for %%S in (random cold) do (
  python -W ignore -m src.train_gnn --split %%S --epochs 40 --sched cosine --patience 40 --layers 2 --tag L2H128 >> reports\log_gnn_tune.txt 2>&1
  python -W ignore -m src.train_gnn --split %%S --epochs 40 --sched cosine --patience 40 --layers 3 --tag L3H128 >> reports\log_gnn_tune.txt 2>&1
  python -W ignore -m src.train_gnn --split %%S --epochs 40 --sched cosine --patience 40 --layers 4 --tag L4H128 >> reports\log_gnn_tune.txt 2>&1
  python -W ignore -m src.train_gnn --split %%S --epochs 40 --sched cosine --patience 40 --layers 3 --hid 64 --tag L3H64 >> reports\log_gnn_tune.txt 2>&1
  python -W ignore -m src.train_gnn --split %%S --epochs 40 --sched cosine --patience 40 --layers 3 --hid 256 --tag L3H256 >> reports\log_gnn_tune.txt 2>&1
)
python -m src.tune_report >> reports\log_gnn_tune.txt 2>&1
pause