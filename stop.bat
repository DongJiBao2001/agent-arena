@echo off
REM Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.
REM Stop the Agent Arena services by their listening ports (8010 / 8011).
setlocal enabledelayedexpansion
for %%P in (8010 8011) do (
  set "FOUND="
  for /f "tokens=5" %%A in ('netstat -ano ^| findstr ":%%P" ^| findstr "LISTENING"') do (
    echo Stopping port %%P (PID %%A) ...
    taskkill /PID %%A /F >nul 2>&1
    set FOUND=1
  )
  if not defined FOUND echo Port %%P: not running.
)
endlocal