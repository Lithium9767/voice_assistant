@echo off
setlocal
set "PYTHONHOME="
set "PYTHONPATH="
chcp 65001 >nul
pushd "%~dp0.."
set "four_b_python=.venv\Scripts\python.exe"
if exist "outputs\llm-2b-tools\Scripts\python.exe" set "four_b_python=outputs\llm-2b-tools\Scripts\python.exe"
if not exist "%four_b_python%" (
    echo Set up the Windows Python environment using dialogue\local_4b_setup.md.
    popd
    pause
    exit /b 1
)
"%four_b_python%" -B -X utf8 -m dialogue.chat_4b %*
set "four_b_exit=%errorlevel%"
popd
if not "%four_b_exit%"=="0" pause
exit /b %four_b_exit%
