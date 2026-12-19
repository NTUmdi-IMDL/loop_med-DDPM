@echo off
rem Windows version of scripts/reproduce.sh (the setup used for the paper).
rem Usage: scripts\reproduce.bat            (everything)
rem        scripts\reproduce.bat eval       (start from the test-set evaluation)
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0\.."
if "%PY%"=="" set PY=python
set FROM=%1
if "%FROM%"=="" set FROM=data
set DATA=data\data_flair
set COMMON=--wave --pred x0 --deep 128 --lr-end 1e-5 --patch 96,240,240 --steps 50000 --stop-at 25000 --probe-every 2500 --ddim 5 --ddpm 1,5,25 --out runs\v2
if "%FROM%"=="train" goto train
if "%FROM%"=="eval" goto eval
if "%FROM%"=="paper" goto paper
%PY% prep\download_wmh.py data\WMH || goto fail
%PY% prep\wmh.py data\WMH %DATA% || goto fail
:train
for %%s in (42 43 44) do (
  %PY% wmh.py train --place dec8 --loops 4 --step-aware --seed %%s %COMMON% || goto fail
  %PY% wmh.py train --place none --seed %%s %COMMON% || goto fail
)
:eval
%PY% tools\paper_eval.py --quick --skip-meddpm-all --out runs\paper_quick || goto fail
%PY% tools\paper_eval.py || goto fail
:paper
%PY% paper\make_numbers.py runs\paper\test_scores.csv runs\paper\bench.csv paper\numbers.tex || goto fail
%PY% paper\fig2_qualitative.py %DATA% runs\paper paper\fig2_qualitative.pdf || goto fail
%PY% paper\fig3_cost_steps.py runs\paper\test_scores.csv runs\paper\bench.csv paper\fig3_cost_steps.pdf || goto fail
echo done
exit /b 0
:fail
echo [ERROR]
exit /b 1
