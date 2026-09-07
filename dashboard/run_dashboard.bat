@echo off
setlocal EnableDelayedExpansion
REM Launch the Call Conversation Analyzer dashboard (Objective 5)
cd /d "%~dp0.."

if exist ".venv\Scripts\streamlit.exe" (
  ".venv\Scripts\streamlit.exe" run dashboard\app.py --server.port 8501
  goto :eof
)

if exist "..\.venv\Scripts\python.exe" (
  "..\.venv\Scripts\python.exe" -m streamlit run dashboard\app.py --server.port 8501 --server.fileWatcherType none
  goto :eof
)

if exist ".venv\bin\streamlit" (
  for /f "delims=" %%i in ('wsl wslpath "%cd%"') do set "WSLDIR=%%i"
  wsl -e bash -lc "cd '!WSLDIR!' && .venv/bin/streamlit run dashboard/app.py --server.port 8501"
  goto :eof
)

streamlit run dashboard\app.py --server.port 8501
