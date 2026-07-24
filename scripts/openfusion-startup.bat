@echo off
REM openfusion startup launcher — loads .env, then runs the server hidden.
REM Invoked by openfusion-startup.vbs from shell:startup at user logon.
setlocal enableextensions enabledelayedexpansion

set "APP_DIR=D:\openfusion"
cd /d "%APP_DIR%" || exit /b 1

REM --- Load KEY=VALUE lines from .env (skips comments and blanks) ---
if not exist ".env" exit /b 1
for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
    set "_line=%%A"
    if defined _line if not "!_line:~0,1!"=="#" (
        set "%%A=%%B"
    )
)

REM --- Run the server detached, no console window, no playground popup ---
start "" /b "C:\Python312\pythonw.exe" -m openfusion.cli web ^
    --host 0.0.0.0 --port 8000 --no-open ^
    >> "%APP_DIR%\openfusion-startup.log" 2>&1

endlocal
