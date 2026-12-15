@echo off
rem Ablation mo hinh giai doan 3 tren chia thuoc moi (5 lan chay). Uoc luong moi lan khoang 20-40 phut.
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
set PYTHONUTF8=1
set COMMON=--split cold --epochs 40 --sched cosine --patience 40 --bs 512 --layers 3 --hid 64
echo Bat dau: %date% %time% >> reports\log_frag_ablation.txt
python -W ignore -m src.train_frag %COMMON% --drop 0.2 --tag L3H64D0.2 >> reports\log_frag_ablation.txt 2>&1
python -W ignore -m src.train_frag %COMMON% --drop 0.5 --tag L3H64D0.5 >> reports\log_frag_ablation.txt 2>&1
python -W ignore -m src.train_frag %COMMON% --drop 0.5 --cl 0.1 --tag L3H64D0.5 >> reports\log_frag_ablation.txt 2>&1
python -W ignore -m src.train_frag %COMMON% --drop 0.5 --cross --tag L3H64D0.5 >> reports\log_frag_ablation.txt 2>&1
python -W ignore -m src.train_frag %COMMON% --drop 0.5 --cross --cl 0.1 --tag L3H64D0.5 >> reports\log_frag_ablation.txt 2>&1
python -m src.ablation_report >> reports\log_frag_ablation.txt 2>&1
echo Ket thuc: %date% %time% >> reports\log_frag_ablation.txt
pause
