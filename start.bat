@echo off
REM Univerzální spouštěč pro Windows
call "%~dp0env_win\Scripts\activate.bat"
echo Spoustim aplikaci DAM4SAM...
"%~dp0env_win\python.exe" "%~dp0main.py"
call "%~dp0env_win\Scripts\deactivate.bat"