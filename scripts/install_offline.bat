@echo off
REM Install the reproduction environment from wheelhouse\ without the internet.
cd /d "%~dp0\.."
python -m pip install --no-index --find-links wheelhouse -r requirements-reproduce.txt
python run_all.py --check
