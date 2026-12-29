@echo off
setlocal
cd /d "%~dp0"
wsl.exe -d Ubuntu2204 -- bash build.sh %*
exit /b %errorlevel%
