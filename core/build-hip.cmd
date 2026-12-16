@echo off
setlocal
cd /d "%~dp0"
if not defined VCVARS64 set "VCVARS64=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS64%" >nul
if errorlevel 1 exit /b 2
if not exist out mkdir out
if not defined TIDE_HIP set "TIDE_HIP=%HIP_PATH%"
if not defined TIDE_HIP (echo Set TIDE_HIP to the AMD HIP SDK directory.& exit /b 3)
if not defined TIDE_AMD_ARCH set "TIDE_AMD_ARCH=gfx1100"
set "PATH=%TIDE_HIP%\lib\llvm\bin;%TIDE_HIP%\bin;%PATH%"
set "HIP_PATH=%TIDE_HIP%"
set "ROCM_PATH=%TIDE_HIP%"
set "HIPCC=%TIDE_HIP%\lib\llvm\bin\clang++.exe"
if not exist "%HIPCC%" exit /b 3
set "NUMBER_OF_PROCESSORS=1"
if /i "%1"=="link" goto link
"%HIPCC%" -x hip --offload-arch=%TIDE_AMD_ARCH% --rocm-path="%TIDE_HIP%" --hip-device-lib-path="%TIDE_HIP%\lib\llvm\amdgcn\bitcode" --hip-path="%TIDE_HIP%" -I"%TIDE_HIP%\include" -D__HIP_PLATFORM_AMD__=1 -std=c++17 -O2 -fexceptions -fcxx-exceptions -c tide.cu -o out\tide-%TIDE_AMD_ARCH%.obj
if errorlevel 1 exit /b 4
:link
link /nologo /DLL /out:out\tide-%TIDE_AMD_ARCH%.dll out\tide-%TIDE_AMD_ARCH%.obj "%TIDE_HIP%\lib\amdhip64.lib" kernel32.lib libcmt.lib libvcruntime.lib libucrt.lib oldnames.lib
if errorlevel 1 exit /b 5
dumpbin /dependents out\tide-%TIDE_AMD_ARCH%.dll > out\depends-hip.txt
exit /b 0
