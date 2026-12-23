@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title DualSub Studio - 설치

echo ============================================================
echo   DualSub Studio 설치 (Windows 10/11, 64비트)
echo   기본값은 무료 모드입니다. API 키도 결제도 필요 없습니다.
echo ============================================================
echo.

set "PYCMD="
for %%V in (3.12 3.11 3.10) do (
  if not defined PYCMD (
    py -%%V -c "import sys" >nul 2>nul && set "PYCMD=py -%%V"
  )
)
if not defined PYCMD (
  python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>nul && set "PYCMD=python"
)
rem --- PATH 에 없을 때: python.org 공식 설치 기본 경로를 직접 확인 ---
if not defined PYCMD (
  if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe" set "PYCMD=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe"
)
if not defined PYCMD (
  if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python311\python.exe" set "PYCMD=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python311\python.exe"
)
if not defined PYCMD (
  if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python310\python.exe" set "PYCMD=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python310\python.exe"
)
if not defined PYCMD (
  echo [오류] Python 3.10 ~ 3.12 를 찾지 못했습니다.
  echo   https://www.python.org/downloads/windows/ 에서 Python 3.12.x 를 설치하세요.
  echo   설치 화면에서 "Add python.exe to PATH" 를 꼭 체크하세요.
  echo   설치 후 setup.bat 을 다시 실행해 주세요.
  echo.
  pause
  exit /b 1
)

echo [안내] 사용할 Python:
%PYCMD% --version

if exist ".venv\Scripts\python.exe" (
  echo [1/4] 기존 .venv 가상환경을 사용합니다. ^(새로 설치하려면 .venv 폴더를 지운 뒤 다시 실행^)
) else (
  echo [1/4] .venv 가상환경을 만드는 중...
  %PYCMD% -m venv .venv
  if errorlevel 1 goto :fail
)

set "VPY=.venv\Scripts\python.exe"

echo [2/4] pip 를 최신 버전으로 올리는 중...
"%VPY%" -m pip install --upgrade pip setuptools wheel --timeout 60
if errorlevel 1 echo [경고] pip 업그레이드에 실패했지만 계속 진행합니다.

echo [3/4] 필요한 패키지를 설치하는 중... ^(인터넷 필요, 처음에는 2~5분 걸립니다^)
"%VPY%" -m pip install --default-timeout=120 -r requirements.txt
if errorlevel 1 goto :pipfail

echo [3-1/4] 화면 자막 OCR 선택 패키지(winocr) 설치를 시도합니다... ^(실패해도 계속 진행^)
"%VPY%" -m pip install --default-timeout=90 winocr >nul 2>nul
if errorlevel 1 (
  echo   [안내] winocr 를 설치하지 못했습니다. 빠른 OCR 을 쓰려면 나중에 명령 창에서:
  echo          ".venv\Scripts\python.exe -m pip install winocr"  또는  "... -m pip install rapidocr-onnxruntime"
) else (
  echo   [완료] winocr ^(Windows 기본 OCR^) 설치됨
)

echo [4/4] 설치 확인 중...
"%VPY%" -c "import PyQt6, numpy, requests, pyaudiowpatch, faster_whisper, mss; print('  -> 모든 패키지가 정상 설치되었습니다.')"
if errorlevel 1 goto :fail
"%VPY%" -c "import importlib.util as u; print('  -> 화면 자막 OCR: winocr', 'OK' if u.find_spec('winocr') else '없음', '/ rapidocr', 'OK' if u.find_spec('rapidocr_onnxruntime') else '없음')"

echo.
echo ============================================================
echo   설치 완료!
echo   이제 run.bat 을 더블클릭하면 앱이 실행됩니다.
echo   - 오류가 나면 명령 창에서:  run.bat debug
echo   - 설치 점검:  .venv\Scripts\python.exe -m app.main --diagnose
echo ============================================================
pause
exit /b 0

:pipfail
echo.
echo [오류] 패키지 설치에 실패했습니다. 아래를 확인해 보세요.
echo   1) 인터넷 연결이 되는지 확인
echo   2) 회사/학교 네트워크라면 다른 네트워크에서 다시 시도
echo   3) Python 이 64비트 3.10~3.12 인지 확인 ^(python --version^)
echo   4) 다시 실행해도 안 되면 .venv 폴더를 지우고 setup.bat 재실행
echo.
pause
exit /b 1

:fail
echo.
echo [오류] 설치 중 문제가 발생했습니다. 위 메시지를 확인하세요.
pause
exit /b 1
