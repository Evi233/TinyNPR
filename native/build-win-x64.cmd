@echo off
setlocal
set "vc=%~1"
if not defined vc for /f "delims=" %%v in ('"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "vc=%%v\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%vc%" exit /b 2
call "%vc%" >nul
if errorlevel 1 exit /b 2
pushd "%~dp0"
if not exist "build" mkdir build
if not exist "win-x64" mkdir win-x64
set "opts=/nologo /std:c++17 /O2 /Ob3 /EHsc /fp:fast /MT /utf-8 /D_WIN32_WINNT=0x0A00 /DNOMINMAX /c"
cl %opts% /DTN_HAS_AVX2 api.cpp /Fobuild\api.obj || goto fail
cl %opts% backend.cpp /Fobuild\portable.obj || goto fail
cl %opts% /arch:AVX2 /DTN_AVX2 backend.cpp /Fobuild\avx2.obj || goto fail
link /NOLOGO /DLL /OPT:REF /OPT:ICF /DYNAMICBASE /NXCOMPAT /Brepro /OUT:win-x64\TinyNpr.Native.dll /IMPLIB:build\TinyNpr.Native.lib build\api.obj build\portable.obj build\avx2.obj || goto fail
if not exist "win-x64\TinyNPR" mkdir "win-x64\TinyNPR"
cl /nologo /std:c++17 /O2 /Ob3 /EHsc /fp:fast /MT /utf-8 /D_WIN32_WINNT=0x0A00 /arch:AVX2 /DTN_AVX2 main.cpp /Fobuild\main.obj /link /OPT:REF /OPT:ICF /DYNAMICBASE /NXCOMPAT /OUT:win-x64\TinyNPR\TinyNPR.exe || goto fail
copy /Y "..\tinynpr\weights\tinynpr.fp32" "win-x64\TinyNPR\tinynpr.fp32" >nul || goto fail
copy /Y "TinyNPR.yaml" "win-x64\TinyNPR\TinyNPR.yaml" >nul || goto fail
copy /Y "..\LICENSE" "win-x64\TinyNPR\LICENSE" >nul || goto fail
copy /Y "..\tinynpr\weights\LICENSE-MODEL" "win-x64\TinyNPR\LICENSE-MODEL" >nul || goto fail
popd
exit /b 0
:fail
popd
exit /b 1
