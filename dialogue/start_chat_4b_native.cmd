@echo off
setlocal
pushd "%~dp0.."
call "dialogue\start_chat.cmd" --native-server "outputs\llama-b12651-cpu\llama-server.exe" --model "models\llm\Qwen3.5-4B-Q4_K_M.gguf" %*
set "dialogue_exit=%errorlevel%"
popd
exit /b %dialogue_exit%
