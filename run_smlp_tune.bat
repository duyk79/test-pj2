@echo off
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
set PYTHONUTF8=1
for %%S in (random cold) do (
  python -W ignore -m src.siamese_mlp --split %%S --epochs 40 --patience 40 --sched cosine --hid 256 --tag H256D0.3 >> reports\log_mlp_tune.txt 2>&1
  python -W ignore -m src.siamese_mlp --split %%S --epochs 40 --patience 40 --sched cosine --hid 512 --tag H512D0.3 >> reports\log_mlp_tune.txt 2>&1
  python -W ignore -m src.siamese_mlp --split %%S --epochs 40 --patience 40 --sched cosine --hid 1024 --tag H1024D0.3 >> reports\log_mlp_tune.txt 2>&1
  python -W ignore -m src.siamese_mlp --split %%S --epochs 40 --patience 40 --sched cosine --hid 512 --drop 0.2 --tag H512D0.2 >> reports\log_mlp_tune.txt 2>&1
  python -W ignore -m src.siamese_mlp --split %%S --epochs 40 --patience 40 --sched cosine --hid 512 --drop 0.5 --tag H512D0.5 >> reports\log_mlp_tune.txt 2>&1
)
python -m src.tune_report --prefix SiameseMLP >> reports\log_mlp_tune.txt 2>&1
pause