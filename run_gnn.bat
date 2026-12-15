@echo off
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
set PYTHONUTF8=1
python -W ignore -m src.train_gnn --split random --epochs 60 --patience 8 >> reports\log_gnn.txt 2>&1
python -W ignore -m src.train_gnn --split cold --epochs 60 --patience 8 >> reports\log_gnn.txt 2>&1
python -W ignore -m src.train_gnn --split random --features morgan,maccs --epochs 60 --patience 8 >> reports\log_gnn.txt 2>&1
python -W ignore -m src.train_gnn --split cold --features morgan,maccs --epochs 60 --patience 8 >> reports\log_gnn.txt 2>&1
pause