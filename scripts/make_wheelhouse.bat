@echo off
REM Download every package of requirements-reproduce.txt into wheelhouse\ (run ONCE, while online).
REM Afterwards the machine can install everything with scripts\install_offline.bat and no internet.
cd /d "%~dp0\.."
python -m pip download -r requirements-reproduce.txt -d wheelhouse --only-binary=:all:
echo Wheelhouse ready in %cd%\wheelhouse
