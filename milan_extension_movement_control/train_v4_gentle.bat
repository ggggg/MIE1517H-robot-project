@echo off
title Team12 v4c GENTLE-PLACE FINE-TUNE (close this window to stop)
cd /d C:\Team12\articulations-robot-demo
set PYTHONHOME=
set PYTHONPATH=
call venv\Scripts\activate.bat
echo When it says "Listening on port 5004", press Play in Unity (Mode: Train).
mlagents-learn config\ur3_v4c_gentle.yaml --run-id=team12_v4c_gentle --initialize-from=team12_v3_full --timeout-wait=900
echo.
echo Training finished or stopped.
pause
