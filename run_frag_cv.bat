@echo off
rem Cross-validation 5-fold cho mo hinh giai doan 3.
rem Dung: run_frag_cv.bat <cold|random> <dropout> "<co bat them>"
rem Vi du: run_frag_cv.bat cold 0.5 "--cross --cl 0.1"      (de trong "" neu khong co co bat them)
rem Them tham so thu 4 la nopause de khong dung lai cho bam phim (dung khi xep hang nhieu lan chay)
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
set PYTHONUTF8=1
set SPLIT=%1
set DROP=%2
set EXTRA=%~3
if /I "%SPLIT%"=="cold" (set LAYERS=3& set HID=64) else (set LAYERS=4& set HID=128)
set TAG=L%LAYERS%H%HID%D%DROP%
echo Bat dau: %date% %time% >> reports\log_frag_cv_%SPLIT%.txt
for /L %%F in (0,1,4) do (
  python -W ignore -m src.train_frag --split %SPLIT% --fold %%F --epochs 40 --sched cosine --patience 40 --bs 512 --layers %LAYERS% --hid %HID% --drop %DROP% %EXTRA% --tag %TAG% >> reports\log_frag_cv_%SPLIT%.txt 2>&1
)
python -m src.cv_summary >> reports\log_frag_cv_%SPLIT%.txt 2>&1
echo Ket thuc: %date% %time% >> reports\log_frag_cv_%SPLIT%.txt
if /I not "%~4"=="nopause" pause
