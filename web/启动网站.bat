@echo off
chcp 65001 >nul
title 形态回测网站
echo 正在启动，稍候会自动打开浏览器...
start "" http://127.0.0.1:8600/
"C:\Users\BLUE\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" "%~dp0app.py"
pause
