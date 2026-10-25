@echo off
cd /d "%~dp0"

python -c "import fastapi, uvicorn, nicegui, torch, requests" 2>erro_inicio.txt
if %errorlevel% neq 0 (
    echo ERRO: dependencias nao instaladas.
    echo Rode primeiro:  pip install -r requirements.txt
    echo.
    type erro_inicio.txt
    pause
    exit /b 1
)

set APP_NATIVE=1

REM API primeiro, sem janela de console (pythonw) — saida vai para
REM api_log.txt, nao para uma janela visivel. app.run_api usa sempre a
REM porta 8085 (fixa e exclusiva deste projeto — ver portutil.py) e grava
REM esse valor em .runtime\api_port.txt, que o painel le. Se 8085 ja
REM estiver em uso (ex.: uma instancia anterior ainda rodando), a API
REM falha com uma mensagem clara em api_log.txt em vez de escolher outra
REM porta — confira esse arquivo se o painel nao conseguir falar com a API.
start "" pythonw -m app.run_api > api_log.txt 2>&1

REM Da tempo da API subir e o modelo carregar antes do painel fazer a
REM primeira chamada.
timeout /t 4 /nobreak >nul

REM Painel em janela nativa propria (pywebview) — sem console.
start "" pythonw -m frontend.app
