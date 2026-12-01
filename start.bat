@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "ROOT=%~dp0"
set "CHECK_ONLY=0"
if /i "%~1"=="--check" set "CHECK_ONLY=1"

set "PY_EXE="

call :try_python "%ROOT%backend\.venv\Scripts\python.exe"
if not defined PY_EXE call :try_python "%ROOT%.venv\Scripts\python.exe"

if not defined PY_EXE (
    for /f "delims=" %%P in ('python -c "import sys; print(sys.executable)" 2^>nul') do (
        call :try_python "%%~P"
    )
)

for %%V in (3.12 3.11 3.13 3.14) do (
    if not defined PY_EXE (
        for /f "delims=" %%P in ('py -%%V -c "import sys; print(sys.executable)" 2^>nul') do (
            call :try_python "%%~P"
        )
    )
)

if not defined PY_EXE (
    echo [Loi] Khong tim thay Python co cai san uvicorn va fastapi.
    echo Vui long cai dat thu vien backend bang lenh:
    echo   cd /d "%ROOT%backend"
    echo   python -m pip install -r requirements.txt
    if "%CHECK_ONLY%"=="0" pause
    exit /b 1
)

where npm >nul 2>&1
if errorlevel 1 (
    echo [Loi] Khong tim thay npm trong PATH. Vui long cai dat Node.js.
    if "%CHECK_ONLY%"=="0" pause
    exit /b 1
)

set "NODE_MODULES_STATUS=San sang"
if not exist "%ROOT%frontend\node_modules" (
    set "NODE_MODULES_STATUS=Chua co (se chay npm install)"
    if "%CHECK_ONLY%"=="0" (
        echo [Thong bao] Chua thay frontend\node_modules, dang chay npm install...
        pushd "%ROOT%frontend"
        call npm install
        if errorlevel 1 (
            popd
            echo [Loi] Cai dat dependencies cho frontend that bai.
            pause
            exit /b 1
        )
        popd
    )
)

set "BACKEND_CMD="%PY_EXE%" -m uvicorn app.wallet.api:app --host 127.0.0.1 --port 8000"
set "FRONTEND_CMD=npm run dev"

if "%CHECK_ONLY%"=="1" (
    echo [CHECK] PY_EXE=%PY_EXE%
    echo [CHECK] npm=San sang
    echo [CHECK] frontend\node_modules=%NODE_MODULES_STATUS%
    echo [CHECK] Backend dir: "%ROOT%backend"
    echo [CHECK] Backend cmd: %BACKEND_CMD%
    echo [CHECK] Frontend dir: "%ROOT%frontend"
    echo [CHECK] Frontend cmd: %FRONTEND_CMD%
    exit /b 0
)

echo Dang khoi dong SafePay Agent...
start "SafePay Backend (8000)" /D "%ROOT%backend" cmd /k "%BACKEND_CMD%"
start "SafePay Frontend (3000)" /D "%ROOT%frontend" cmd /k "%FRONTEND_CMD%"

echo.
echo Da mo 2 cua so cho Backend va Frontend:
echo - Frontend:         http://localhost:3000
echo - Backend API Docs: http://127.0.0.1:8000/docs
echo - Health check:     http://127.0.0.1:8000/health
echo.
timeout /t 2 /nobreak >nul
exit /b 0

:try_python
if defined PY_EXE exit /b 0
if "%~1"=="" exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import uvicorn, fastapi" >nul 2>&1
if not errorlevel 1 set "PY_EXE=%~1"
exit /b 0
