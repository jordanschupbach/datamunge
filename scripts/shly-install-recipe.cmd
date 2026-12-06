@echo off
rem shly_store_install supplies PREFIX, then the pinned package ID.
if not defined SHLY_CMD_LIBRARY exit /b 2
if "%~1"=="" exit /b 2
if "%~2"=="" exit /b 2
call "%SHLY_CMD_LIBRARY%" shly_install_recipe "%~1" "%~2"
exit /b %errorlevel%
