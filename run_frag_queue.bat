@echo off
rem Xep hang 3 lan cross-validation 5-fold cho mo hinh giai doan 3 (chay qua dem). Uoc luong: moi lan khoang 1.2-2.5 gio.
rem Thu tu uu tien: (1) cold + cross, (2) cold + contrastive, (3) random + cross. Co the dong cua so de dung o giua.
cd /d E:\Prj2\ddi_project
call run_frag_cv.bat cold 0.5 "--cross" nopause
call run_frag_cv.bat cold 0.5 "--cl 0.1" nopause
call run_frag_cv.bat random 0.5 "--cross" nopause
echo Xong tat ca: %date% %time%
pause
