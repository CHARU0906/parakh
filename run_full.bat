@echo off
rem Full run: downloads the model and videos (about 160 MB), then analyses them. Allow 30 minutes on a laptop.
cd /d "%~dp0"
set NO_OPEN=1
call "%~dp0run.bat" || exit /b 1
set NO_OPEN=
.venv\Scripts\python -m parakh.download || exit /b 1
.venv\Scripts\python -m parakh.evaluate || exit /b 1
.venv\Scripts\python -m parakh.analyse videos/stmarc_video.avi --name stmarc --start 1000 --end 1999 || exit /b 1
.venv\Scripts\python -m parakh.analyse videos/cuttack.webm --name cuttack --region 0,300,1080,606 --tiles 3 --step 3 || exit /b 1
.venv\Scripts\python -m parakh.report || exit /b 1
if not defined PARAKH_QUIET start "" results\report.html
