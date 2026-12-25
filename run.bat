@echo off
rem Quick demo: no videos needed. Makes results\report.html and opens it.
cd /d "%~dp0"
if not exist .venv python -m venv .venv || goto fail
.venv\Scripts\python -m pip install -q -r requirements.txt || goto fail
.venv\Scripts\python -m pytest -q || goto fail
.venv\Scripts\python -m parakh.simulate || goto fail
.venv\Scripts\python -m parakh.realworld || goto fail
.venv\Scripts\python -m parakh.report || goto fail
if not defined NO_OPEN if not defined PARAKH_QUIET start "" results\report.html
exit /b 0
:fail
echo Something failed. Read the message above.
exit /b 1
