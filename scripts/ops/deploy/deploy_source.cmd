@echo off
rem One-click wrapper for scripts\ops\deploy\deploy_source.ps1 (double-click or run from any shell).
rem Extra arguments are forwarded, e.g.:  deploy_source.cmd -NoExtract
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy_source.ps1" %*
set RC=%ERRORLEVEL%
if "%~1"=="" pause
exit /b %RC%
