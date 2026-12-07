@echo off
REM Runs run_amt.py and restarts it after a hang (exit code 3). Same arguments as run_amt.py.
:loop
python run_amt.py %*
if errorlevel 3 goto loop
