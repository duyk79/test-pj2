@echo off
rem Cross-validation 5-fold cho FRAG+FP+CL (hop am tuong phan, KHONG cross-attention) tren chia NGAU NHIEN.
rem Dung cung cau truc L4H128 nhu GNN+FP da chon cho chia ngau nhien. Uoc luong: 5 fold x ~30-40 phut = 2.5-3.5 gio.
cd /d E:\Prj2\ddi_project
call .venv\Scripts\activate
set PYTHONUTF8=1
echo Bat dau: %date% %time% >> reports\log_frag_cl_random_cv.txt
for /L %%F in (0,1,4) do (
  python -W ignore -m src.train_frag --split random --fold %%F --epochs 40 --sched cosine --patience 40 --bs 512 --layers 4 --hid 128 --drop 0.5 --cl 0.1 --tag L4H128D0.5 >> reports\log_frag_cl_random_cv.txt 2>&1
)
python -m src.cv_summary >> reports\log_frag_cl_random_cv.txt 2>&1
python -m src.paired_compare --a FRAG+FP+CL --b SiameseMLP@H512D0.5 >> reports\log_frag_cl_random_cv.txt 2>&1
copy /Y reports\cv_so_sanh_cap.md reports\cv_so_sanh_FRAGCL_vs_MLP.md
echo Ket thuc: %date% %time% >> reports\log_frag_cl_random_cv.txt
pause
