@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
title Automatizador de Vinhetas - Gerar EXE

echo ==================================================
echo AUTOMATIZADOR DE VINHETAS - GERAR EXE
echo @Razura_Oficial
echo ==================================================
echo.
echo Pasta de trabalho: %CD%
echo.

where py >nul 2>nul
if errorlevel 1 goto ERRO_LAUNCHER

echo [1/4] Verificando Python 3.11...
py -3.11 --version
if errorlevel 1 goto INSTALAR_PYTHON

goto PYTHON_OK

:INSTALAR_PYTHON
echo.
echo Python 3.11 nao encontrado. Tentando instalar...
py install 3.11
if errorlevel 1 goto ERRO_PYTHON
py -3.11 --version
if errorlevel 1 goto ERRO_PYTHON

:PYTHON_OK
echo.
echo [2/4] Instalando dependencias...
py -3.11 -m pip install --upgrade pip
if errorlevel 1 goto ERRO
py -3.11 -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto ERRO

echo.
echo [3/4] Limpando arquivos antigos...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist
if exist Automatizador_de_Vinhetas.spec del /q Automatizador_de_Vinhetas.spec

echo.
echo [4/4] Gerando executavel...
py -3.11 -m PyInstaller --noconfirm --clean --windowed --onedir --name Automatizador_de_Vinhetas --collect-all librosa --collect-all numba --collect-all llvmlite --collect-all soundfile --collect-all numpy app.py
if errorlevel 1 goto ERRO
if not exist "dist\Automatizador_de_Vinhetas\Automatizador_de_Vinhetas.exe" goto ERRO

echo.
echo ==================================================
echo CONCLUIDO! O executavel foi criado.
echo ==================================================
echo.
echo Arquivo: %CD%\dist\Automatizador_de_Vinhetas\Automatizador_de_Vinhetas.exe
echo IMPORTANTE: mantenha toda a pasta dist\Automatizador_de_Vinhetas.
echo O FFmpeg precisa estar instalado no Windows e no PATH.
echo.
pause
exit /b 0

:ERRO_LAUNCHER
echo.
echo ERRO: O comando py nao foi encontrado.
echo Instale o Python 3.11 de 64 bits e marque a opcao Add Python to PATH.
goto FIM_ERRO

:ERRO_PYTHON
echo.
echo ERRO: Nao foi possivel instalar ou localizar o Python 3.11.
echo Tente no CMD: py install 3.11
echo Depois confira: py -3.11 --version
goto FIM_ERRO

:ERRO
echo.
echo ERRO: A compilacao falhou. Leia a mensagem exibida acima.
echo Tire uma foto desta tela e envie para eu identificar o problema.

:FIM_ERRO
echo.
pause
exit /b 1
