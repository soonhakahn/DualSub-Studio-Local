@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [안내] 아직 설치가 되지 않았습니다. 먼저 setup.bat 을 실행해 주세요.
  pause
  exit /b 1
)

if /i "%~1"=="debug" goto :debug
if /i "%~1"=="diagnose" goto :diagnose

rem 콘솔 창 없이 실행. 문제가 있으면 로그 확인: %%USERPROFILE%%\.dualsub\logs\app.log
start "" ".venv\Scripts\pythonw.exe" -m app.main
exit /b 0

:debug
echo [디버그 모드] 콘솔에 로그가 표시됩니다. 창을 닫거나 Ctrl+C 를 누르면 앱이 종료됩니다.
".venv\Scripts\python.exe" -m app.main --debug
pause
exit /b %errorlevel%

:diagnose
".venv\Scripts\python.exe" -m app.main --diagnose
pause
exit /b %errorlevel%
