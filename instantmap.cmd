@echo off
setlocal DisableDelayedExpansion
set "PYTHONPATH=%~dp0"
set "PYTHON=python"
where py.exe >nul 2>nul
if not errorlevel 1 set "PYTHON=py -3"
if "%~1"=="" goto desktop
%PYTHON% -X utf8 -P -Bu -m instantmap %*
exit /b %errorlevel%

:desktop
%PYTHON% -X utf8 -P -Bu -m instantmap serve --open
set "EXITCODE=%errorlevel%"
if not "%EXITCODE%"=="0" pause
exit /b %EXITCODE%
