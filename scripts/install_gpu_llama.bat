@echo off
rem Builds llama-cpp-python with Vulkan so AMD GPUs (e.g. Radeon RX 6800 XT) can run inference.
rem Prerequisites: Visual Studio C++ build tools, CMake and the Vulkan SDK.
set "VCVARS=%VCVARS64%"
if "%VCVARS%"=="" set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" || exit /b 1
if "%VULKAN_SDK%"=="" (
  for /d %%D in ("C:\VulkanSDK\*") do set "VULKAN_SDK=%%D"
)
for /d %%D in ("%LOCALAPPDATA%\Microsoft\WinGet\Packages\Kitware.CMake_Microsoft.Winget.Source_8wekyb3d8bbwe\cmake-*") do set "CMAKE_DIR=%%D"
set "PATH=%VULKAN_SDK%\Bin;%CMAKE_DIR%\bin;%PATH%"
set "CMAKE_ARGS=-DGGML_VULKAN=on"
set "FORCE_CMAKE=1"
"%~dp0..\.venv\Scripts\python.exe" -m pip install --force-reinstall --no-cache-dir --no-deps llama-cpp-python
