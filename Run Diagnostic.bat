@echo off
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
echo === diag %date% %time% > diag.log
for %%s in (pil) do (
  echo --- %%s >> diag.log
  python -X faulthandler diag.py %%s >> diag.log 2>&1
  call echo exit code %%errorlevel%% >> diag.log
)
echo done >> diag.log
