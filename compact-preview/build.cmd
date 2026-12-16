@echo off
setlocal
cd /d "%~dp0"
if not defined VCVARS64 set "VCVARS64=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS64%" (echo Set VCVARS64 to vcvars64.bat of MSVC 2022.& exit /b 1)
call "%VCVARS64%" >nul
if not exist "%CUDA_PATH%\bin\nvcc.exe" (echo Set CUDA_PATH to the CUDA 13.0 toolkit.& exit /b 1)
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%CUDA_PATH%\nvvm\bin;%PATH%"
set "CUDACXX=%CUDA_PATH%\bin\nvcc.exe"
if not exist out (echo First prepare an upstream archive with tools\bootstrap.py --archive FILE.& exit /b 1)
set "EN=%CD%\out\Strata-bda530469671\engine"
if not exist "%EN%\src\program\tide_allow.hpp" (echo Not a prepared source tree.& exit /b 1)
if not exist "%EN%\include\strata\core\tide_harbor.hpp" (echo Need a clean Tide 0.1.7 source tree.& exit /b 1)
findstr /C:"Sunday Tide 0.1.7 (" "%EN%\src\program\generate.cpp" >nul
if errorlevel 1 exit /b 1
cmake -G Ninja -S "%EN%" -B out\win64 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_BUILD_HY4_FLASH=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DCMAKE_CUDA_ARCHITECTURES=89-real -DSTRATA_GEOMETRY=q4_lite "-DCMAKE_CUDA_COMPILER=%CUDACXX%" "-DCUDAToolkit_ROOT=%CUDA_PATH%"
if errorlevel 1 exit /b 1
cmake --build out\win64 -j 2 --target strata
if errorlevel 1 exit /b 1
call tools\bench.cmd
if errorlevel 1 exit /b 1
echo The rebuilt engine is out\win64\strata.exe. The locally validated bin\tide.exe was not touched.
