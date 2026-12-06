@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
py -3 "strata-native\desktop.py" %*
set "result=%ERRORLEVEL%"
if not "%result%"=="0" pause
exit /b %result%
