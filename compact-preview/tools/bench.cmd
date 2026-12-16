@echo off
setlocal
cd /d "%~dp0.."
if not defined TIDE_SOURCE set "TIDE_SOURCE=%CD%\out\Strata-bda530469671\engine"
if not defined TIDE_OUT set "TIDE_OUT=%CD%\out\win64"
if not defined TIDE_OLD set "TIDE_OLD=%CD%\out\vanilla"
set "CFLAGS=/nologo /std:c++20 /MT /O2 /Ob2 /fp:precise /arch:AVX2 /EHsc /utf-8 /DNDEBUG /D__restrict__=__restrict"
set "Q4=%TIDE_SOURCE%\src\q4lite"
set "QCP=%TIDE_SOURCE%\src\kernels\cpu"
if not exist "%TIDE_OUT%\oracle" mkdir "%TIDE_OUT%\oracle"
set "O=%TIDE_OUT%\oracle"
cl %CFLAGS% /Isrc tests\harbor.cpp /Fo"%O%\harbor.obj" /Fe:"%O%\harbor.exe"
if errorlevel 1 exit /b 1
"%O%\harbor.exe"
if errorlevel 1 exit /b 1
cl %CFLAGS% /I"%TIDE_SOURCE%\include" /Isrc tests\allow.cpp /Fo"%O%\allow.obj" /Fe:"%O%\allow.exe"
if errorlevel 1 exit /b 1
"%O%\allow.exe"
if errorlevel 1 exit /b 1
cl %CFLAGS% /I"%Q4%" /I"%TIDE_OLD%" /c /Davx2_dot_rows=old_dot_rows /Davx2_transpose_vec=old_transpose_vec /Davx2_fwht128_transpose=old_fwht128_transpose /Fo"%O%\old.obj" "%TIDE_OLD%\q4s_avx2.cpp"
if errorlevel 1 exit /b 1
cl %CFLAGS% /I"%Q4%" /I"%QCP%" /c /Fo"%O%\avx2.obj" "%QCP%\q4s_avx2.cpp"
if errorlevel 1 exit /b 1
cl %CFLAGS% /I"%Q4%" /I"%QCP%" tests\cpu.cpp "%O%\old.obj" "%O%\avx2.obj" /Fo"%O%\cpu.obj" /Fe:"%O%\cpu.exe"
if errorlevel 1 exit /b 1
"%O%\cpu.exe"
if errorlevel 1 exit /b 1
cl %CFLAGS% /DSTRATA_QUANT_X86_TIERS=1 /I"%TIDE_OUT%\strata_geometry" /I"%TIDE_SOURCE%\include" /I"%TIDE_SOURCE%\src\quant" /Isrc tests\iq.cpp "%TIDE_OUT%\strata_quant.lib" /Fo"%O%\iq.obj" /Fe:"%O%\iq.exe"
if errorlevel 1 exit /b 1
"%O%\iq.exe"
if errorlevel 1 exit /b 1
cl %CFLAGS% /DSTRATA_QUANT_X86_TIERS=1 /I"%TIDE_OUT%\strata_geometry" /I"%TIDE_SOURCE%\include" /I"%TIDE_SOURCE%\src\quant" /Isrc tests\q4k.cpp "%TIDE_OUT%\strata_quant.lib" /Fo"%O%\q4k.obj" /Fe:"%O%\q4k.exe"
if errorlevel 1 exit /b 1
"%O%\q4k.exe"
if errorlevel 1 exit /b 1
cl %CFLAGS% /DSTRATA_QUANT_X86_TIERS=1 /I"%TIDE_OUT%\strata_geometry" /I"%TIDE_SOURCE%\include" /I"%TIDE_SOURCE%\src\quant" /Isrc tests\dual.cpp "%TIDE_OUT%\strata_quant.lib" /Fo"%O%\dual.obj" /Fe:"%O%\dual.exe"
if errorlevel 1 exit /b 1
"%O%\dual.exe"
exit /b %errorlevel%
