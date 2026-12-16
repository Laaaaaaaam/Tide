@echo off
setlocal
cd /d "%~dp0"
if not defined VCVARS64 set "VCVARS64=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS64%" >nul
if errorlevel 1 exit /b 2
if not exist out mkdir out
set "NUMBER_OF_PROCESSORS=1"
if /i "%1"=="ahead" (
  cl /nologo /utf-8 /std:c++17 /W4 /O2 /EHsc /MT ahead_test.cpp /Foout\ahead_test.obj /Feout\ahead_test.exe
  exit /b
)
if /i "%1"=="shelf" (
  cl /nologo /utf-8 /std:c++17 /W4 /O2 /EHsc /MT shelf_test.cpp /Foout\shelf_test.obj /Feout\shelf_test.exe
  exit /b
)
if /i "%1"=="shipping" (
  cl /nologo /utf-8 /std:c++17 /W4 /O2 /EHsc /MT shipping_cpu.cpp /Foout\shipping_cpu.obj /Feout\shipping_cpu.exe
  exit /b
)
if /i "%1"=="residency" (
  cl /nologo /utf-8 /std:c++17 /W4 /O2 /EHsc /MT residency_test.cpp /Foout\residency_test.obj /Feout\residency.exe
  exit /b
)
if /i "%1"=="read" (
  cl /nologo /utf-8 /std:c++17 /W4 /O2 /EHsc /MT read_test.cpp /Foout\read.obj /Feout\read.exe
  exit /b
)
if not defined CUDA_PATH exit /b 3
if not defined TIDE_ARCH set "TIDE_ARCH=sm_89"
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%CUDA_PATH%\nvvm\bin;%PATH%"
set "INCLUDE=%CUDA_PATH%\include;%INCLUDE%"
set "LIB=%CUDA_PATH%\lib\x64;%LIB%"
set "NVFLAGS=-std=c++17 -arch=%TIDE_ARCH% -O3 --cudart static -Xcompiler /utf-8,/MT,/EHsc,/bigobj"
if /i "%1"=="math" (
  nvcc %NVFLAGS% -shared math_test.cu -o out\math.dll
  exit /b
)
nvcc %NVFLAGS% -shared tide.cu -o out\tide.dll
if errorlevel 1 exit /b 4
dumpbin /dependents out\tide.dll > out\depends.txt
exit /b 0