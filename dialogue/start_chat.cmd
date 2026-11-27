@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0.."
if exist "runtime\python.exe" (
    "runtime\python.exe" -X utf8 -m dialogue.chat %*
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -X utf8 -m dialogue.chat %*
) else (
    python -X utf8 -m dialogue.chat %*
)
set "dialogue_exit=%errorlevel%"
popd
if not "%dialogue_exit%"=="0" pause
exit /b %dialogue_exit%
