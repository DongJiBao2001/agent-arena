@echo off
REM Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.
REM Start the Agent Arena platform (port 8010) and the shared MCP resource
REM server (port 8011). Each service uses its OWN venv: the platform runs on
REM .venv, the MCP server on .venv-crew (different mcp library versions).
setlocal
cd /d "%~dp0"

echo [1/2] Starting MCP resource server on http://127.0.0.1:8011/mcp ...
start "arena-mcp" /min ".venv-crew\Scripts\python.exe" platform\mcp_server.py --port 8011

echo [2/2] Starting platform on http://127.0.0.1:8010 ...
start "arena-platform" /min ".venv\Scripts\python.exe" platform\server.py

echo.
echo Both services launched in minimized windows.
echo   Platform : http://127.0.0.1:8010
echo   Dashboard: http://127.0.0.1:8010/static/dashboard.html
echo   MCP      : http://127.0.0.1:8011/mcp
echo.
echo Close those windows (or run stop.bat) to stop the services.
endlocal