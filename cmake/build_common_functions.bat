@ECHO OFF
REM ==============================================================================
REM VIAME Build Common Functions for Windows
REM Utility functions for all Windows build scripts
REM
REM Usage: CALL %~dp0build_common_functions.bat :FunctionName arg1 arg2 ...
REM ==============================================================================

REM Jump to the requested function if called with a label argument
IF NOT "%~1"=="" GOTO %~1
GOTO :EOF

REM ==============================================================================
REM CheckBuildDependencies
REM Verify that all required build tools are installed
REM Arguments:
REM   %2 = INSTALL_DIR_CMAKE path
REM   %3 = INSTALL_DIR_GIT path
REM   %4 = INSTALL_DIR_ZIP path
REM   %5 = INSTALL_DIR_ZLIB path
REM   %6 = INSTALL_DIR_CUDA path (pass "SKIP" to skip CUDA check for CPU builds)
REM Returns: Sets ERRORLEVEL to 1 if any required dependency is missing
REM ==============================================================================
:CheckBuildDependencies
SETLOCAL EnableDelayedExpansion
SET "HAS_ERROR=0"

ECHO.
ECHO ========================================
ECHO Checking Build Dependencies
ECHO ========================================
ECHO.

REM Check CMake
IF NOT EXIST "%~2\bin\cmake.exe" (
    ECHO [MISSING] CMake not found at: %~2
    ECHO           Download from: https://cmake.org/download/
    SET "HAS_ERROR=1"
) ELSE (
    ECHO [OK] CMake: %~2
)

REM Check Git
IF NOT EXIST "%~3\cmd\git.exe" (
    ECHO [MISSING] Git not found at: %~3
    ECHO           Download from: https://git-scm.com/download/win
    SET "HAS_ERROR=1"
) ELSE (
    ECHO [OK] Git: %~3
)

REM Check 7-Zip
IF NOT EXIST "%~4\7z.exe" (
    ECHO [MISSING] 7-Zip not found at: %~4
    ECHO           Download from: https://www.7-zip.org/download.html
    SET "HAS_ERROR=1"
) ELSE (
    ECHO [OK] 7-Zip: %~4
)

REM Check ZLib
IF NOT EXIST "%~5\dll_x64\zlibwapi.dll" (
    ECHO [MISSING] ZLib not found at: %~5
    ECHO           Download from: https://www.zlib.net/
    SET "HAS_ERROR=1"
) ELSE (
    ECHO [OK] ZLib: %~5
)

REM Check CUDA (optional for CPU builds)
IF /I NOT "%~6"=="SKIP" (
    IF NOT EXIST "%~6\bin\nvcc.exe" (
        ECHO [MISSING] CUDA not found at: %~6
        ECHO           Download from: https://developer.nvidia.com/cuda-downloads
        SET "HAS_ERROR=1"
    ) ELSE (
        ECHO [OK] CUDA: %~6
        REM Check for cuDNN
        IF NOT EXIST "%~6\bin\cudnn64_9.dll" (
            IF NOT EXIST "%~6\bin\cudnn64_8.dll" (
                ECHO [WARNING] cuDNN not found in CUDA directory
                ECHO           Download from: https://developer.nvidia.com/cudnn
                ECHO           Extract to: %~6
            ) ELSE (
                ECHO [OK] cuDNN 8.x detected
            )
        ) ELSE (
            ECHO [OK] cuDNN 9.x detected
        )
    )
) ELSE (
    ECHO [SKIP] CUDA: Not required for CPU build
)

ECHO.

IF "!HAS_ERROR!"=="1" (
    ECHO ========================================
    ECHO ERROR: Missing required dependencies!
    ECHO ========================================
    ECHO.
    ECHO Please install the missing dependencies and try again.
    ECHO.
    ENDLOCAL
    EXIT /B 1
)

ECHO All dependencies found.
ECHO.
ENDLOCAL
EXIT /B 0

REM ==============================================================================
REM GenerateCTestDashboard
REM Generate CTest dashboard cmake file
REM Arguments:
REM   %2 = Platform cmake file to include (e.g., build_server_windows.cmake)
REM   %3 = Output file path (e.g., ctest_dashboard.cmake)
REM   %4 = Source directory containing cmake folder
REM ==============================================================================
:GenerateCTestDashboard
(
    ECHO # Auto-generated CTest dashboard file
    ECHO include^(${CMAKE_CURRENT_LIST_DIR}/%~2^)
    ECHO ctest_start^(${CTEST_BUILD_MODEL}^)
    ECHO ctest_configure^(BUILD ${CTEST_BINARY_DIRECTORY} SOURCE ${CTEST_SOURCE_DIRECTORY} OPTIONS "${OPTIONS}"^)
    ECHO ctest_build^(^)
    ECHO # ctest_submit skipped - no CDash server configured
) > %~4\cmake\%~3
GOTO :EOF

REM ==============================================================================
REM CopySystemDlls
REM Copy common system runtime DLLs to install directory
REM Arguments:
REM   %2 = Install bin directory
REM   %3 = INSTALL_DIR_VDIST (Visual Studio OpenMP redistributable path)
REM   %4 = INSTALL_DIR_ZLIB
REM   %5 = ZLIB_BUILD_DIR (optional - if provided, copies zlib1.dll from build)
REM ==============================================================================
:CopySystemDlls
ECHO.
ECHO ========================================
ECHO Copying System DLLs
ECHO ========================================
ECHO.
CALL :CopyDll "%WINDIR%\System32\msvcr100.dll" "%~2"
CALL :CopyDll "%WINDIR%\System32\vcruntime140_1.dll" "%~2"
CALL :CopyDll "%~3\vcomp140.dll" "%~2"
CALL :CopyDll "%WINDIR%\System32\msvcr120.dll" "%~2"
CALL :CopyDll "%WINDIR%\System32\msvcp120.dll" "%~2"
CALL :CopyDll "%~4\dll_x64\zlibwapi.dll" "%~2"
IF NOT "%~5"=="" CALL :CopyDll "%~5\Release\zlib1.dll" "%~2"
ECHO.
GOTO :EOF

REM ==============================================================================
REM CopyMsysDlls
REM Copy MinGW runtime DLLs required by FFmpeg
REM Arguments:
REM   %2 = Fletch build directory (e.g., C:\tmp\fl1)
REM   %3 = Install bin directory
REM ==============================================================================
:CopyMsysDlls
ECHO.
ECHO ========================================
ECHO Copying MinGW Runtime DLLs (for FFmpeg)
ECHO ========================================
ECHO.
CALL :CopyDll "%~2\build\src\msys2\mingw64\bin\libwinpthread-1.dll" "%~3"
CALL :CopyDll "%~2\build\src\msys2\mingw64\bin\libiconv-2.dll" "%~3"
REM FFmpeg's configure auto-detects MinGW zlib; since mingw-w64-zlib 1.4 its
REM import lib targets libz-1.dll (was zlib1.dll, which we already ship).
CALL :CopyDll "%~2\build\src\msys2\mingw64\bin\libz-1.dll" "%~3"
ECHO.
GOTO :EOF

REM ==============================================================================
REM CopyCuda12Dlls
REM Copy CUDA 12.x and cuDNN 9.x DLLs to install directory
REM Arguments:
REM   %2 = CUDA root directory
REM   %3 = Install bin directory
REM ==============================================================================
:CopyCuda12Dlls
ECHO.
ECHO ========================================
ECHO Copying CUDA 12.x and cuDNN 9.x DLLs
ECHO ========================================
ECHO.
CALL :CopyDll "%~2\bin\cublas64_12.dll" "%~3"
CALL :CopyDll "%~2\bin\cublasLt64_12.dll" "%~3"
CALL :CopyDll "%~2\bin\cudart64_12.dll" "%~3"
CALL :CopyDll "%~2\bin\cudnn_adv64_9.dll" "%~3"
CALL :CopyDll "%~2\bin\cudnn_cnn64_9.dll" "%~3"
CALL :CopyDll "%~2\bin\cudnn_engines_precompiled64_9.dll" "%~3"
CALL :CopyDll "%~2\bin\cudnn_engines_runtime_compiled64_9.dll" "%~3"
CALL :CopyDll "%~2\bin\cudnn_graph64_9.dll" "%~3"
CALL :CopyDll "%~2\bin\cudnn_heuristic64_9.dll" "%~3"
CALL :CopyDll "%~2\bin\cudnn_ops64_9.dll" "%~3"
CALL :CopyDll "%~2\bin\cudnn64_9.dll" "%~3"
CALL :CopyDll "%~2\bin\cufft64_11.dll" "%~3"
CALL :CopyDll "%~2\bin\cufftw64_11.dll" "%~3"
CALL :CopyDll "%~2\bin\curand64_10.dll" "%~3"
CALL :CopyDll "%~2\bin\cusolver64_11.dll" "%~3"
CALL :CopyDll "%~2\bin\cusolverMg64_11.dll" "%~3"
CALL :CopyDll "%~2\bin\cusparse64_12.dll" "%~3"
CALL :CopyDll "%~2\bin\nvJitLink_120_0.dll" "%~3"
CALL :CopyDll "%~2\bin\nvrtc64_120_0.dll" "%~3"
CALL :CopyDll "%~2\extras\CUPTI\lib64\cupti64_2025.1.1.dll" "%~3"
ECHO.
GOTO :EOF

REM ==============================================================================
REM CopyDll (internal helper)
REM Copy a single DLL and print status message
REM Arguments:
REM   %1 = Source DLL path
REM   %2 = Destination directory
REM ==============================================================================
:CopyDll
IF EXIST "%~1" (
    COPY "%~1" "%~2" 1>NUL
    IF ERRORLEVEL 1 (
        ECHO [FAILED] %~nx1 - copy failed
    ) ELSE (
        ECHO [OK] %~nx1
    )
) ELSE (
    ECHO [MISSING] %~nx1 - source not found: %~1
)
GOTO :EOF

REM ==============================================================================
REM CreateZipPackage
REM Create zip package from install directory
REM Arguments:
REM   %2 = Install directory path
REM   %3 = Build directory path
REM   %4 = Output zip filename
REM   %5 = 7-Zip root directory
REM ==============================================================================
:CreateZipPackage
SETLOCAL EnableDelayedExpansion
ECHO.
ECHO ========================================
ECHO Creating Zip Package
ECHO ========================================
ECHO.
ECHO Output file: %~4
ECHO.

REM Check if install directory exists
IF NOT EXIST "%~2" (
    ECHO [ERROR] Install directory not found: %~2
    ENDLOCAL
    EXIT /B 1
)

REM Check if 7-Zip exists
IF NOT EXIST "%~5\7z.exe" (
    ECHO [ERROR] 7-Zip not found at: %~5\7z.exe
    ENDLOCAL
    EXIT /B 1
)

REM Remove existing zip if present
IF EXIST "%~3\%~4" (
    ECHO Removing existing zip file...
    DEL "%~3\%~4"
)

REM Check if VIAME folder already exists (from a previous failed run)
IF EXIST "%~3\VIAME" (
    ECHO [WARNING] VIAME folder already exists, removing...
    RMDIR /S /Q "%~3\VIAME"
)

ECHO Renaming install directory to VIAME...
MOVE "%~2" "%~3\VIAME"
IF ERRORLEVEL 1 (
    ECHO [ERROR] Failed to rename install directory to VIAME
    ENDLOCAL
    EXIT /B 1
)
ECHO [OK] Renamed install to VIAME

REM Move directories not needed for desktop distribution to temp location
SET "EXCLUDED_DIR=%~3\VIAME_excluded"
IF EXIST "!EXCLUDED_DIR!" RMDIR /S /Q "!EXCLUDED_DIR!"
MKDIR "!EXCLUDED_DIR!"
ECHO Moving development folders out to reduce package size...
FOR %%D IN (sbin qml include mkspecs etc doc) DO (
    IF EXIST "%~3\VIAME\%%D" (
        MOVE "%~3\VIAME\%%D" "!EXCLUDED_DIR!\%%D" >NUL 2>&1
        ECHO [OK] Moved %%D/
    )
)
IF EXIST "%~3\VIAME\share" (
    REM Move share but preserve postgresql files in the package
    IF EXIST "%~3\VIAME\share\postgres.bki" (
        MKDIR "%~3\VIAME\postgresql_temp"
        FOR %%F IN (postgres.bki postgres.description postgres.shdescription
                    conversion_create.sql information_schema.sql snowball_create.sql
                    sql_features.txt system_views.sql
                    pg_hba.conf.sample pg_ident.conf.sample pg_service.conf.sample
                    postgresql.conf.sample psqlrc.sample recovery.conf.sample) DO (
            IF EXIST "%~3\VIAME\share\%%F" (
                MOVE "%~3\VIAME\share\%%F" "%~3\VIAME\postgresql_temp\%%F" >NUL 2>&1
            )
        )
        FOR %%D IN (timezone timezonesets tsearch_data extension) DO (
            IF EXIST "%~3\VIAME\share\%%D" (
                MOVE "%~3\VIAME\share\%%D" "%~3\VIAME\postgresql_temp\%%D" >NUL 2>&1
            )
        )
        MOVE "%~3\VIAME\share" "!EXCLUDED_DIR!\share" >NUL 2>&1
        MKDIR "%~3\VIAME\share"
        FOR /D %%D IN ("%~3\VIAME\postgresql_temp\*") DO (
            MOVE "%%D" "%~3\VIAME\share\%%~nxD" >NUL 2>&1
        )
        FOR %%F IN ("%~3\VIAME\postgresql_temp\*") DO (
            MOVE "%%F" "%~3\VIAME\share\%%~nxF" >NUL 2>&1
        )
        RMDIR /S /Q "%~3\VIAME\postgresql_temp" >NUL 2>&1
        ECHO [OK] Moved share/ (preserved postgresql files)
    ) ELSE (
        MOVE "%~3\VIAME\share" "!EXCLUDED_DIR!\share" >NUL 2>&1
        ECHO [OK] Moved share/
    )
)

ECHO Creating zip archive (this may take a while)...
"%~5\7z.exe" a -tzip "%~3\%~4" "%~3\VIAME"
SET "ZIP_RESULT=!ERRORLEVEL!"

REM Restore excluded directories back into VIAME
ECHO Restoring development folders...
FOR %%D IN (sbin qml include mkspecs etc doc) DO (
    IF EXIST "!EXCLUDED_DIR!\%%D" (
        MOVE "!EXCLUDED_DIR!\%%D" "%~3\VIAME\%%D" >NUL 2>&1
    )
)
IF EXIST "!EXCLUDED_DIR!\share" (
    REM Move postgresql files out of share temporarily before restoring full share
    IF EXIST "%~3\VIAME\share" (
        MKDIR "%~3\VIAME\postgresql_temp" >NUL 2>&1
        FOR /D %%D IN ("%~3\VIAME\share\*") DO (
            MOVE "%%D" "%~3\VIAME\postgresql_temp\%%~nxD" >NUL 2>&1
        )
        FOR %%F IN ("%~3\VIAME\share\*") DO (
            MOVE "%%F" "%~3\VIAME\postgresql_temp\%%~nxF" >NUL 2>&1
        )
        RMDIR /S /Q "%~3\VIAME\share"
    )
    MOVE "!EXCLUDED_DIR!\share" "%~3\VIAME\share" >NUL 2>&1
    IF EXIST "%~3\VIAME\postgresql_temp" (
        FOR /D %%D IN ("%~3\VIAME\postgresql_temp\*") DO (
            MOVE "%%D" "%~3\VIAME\share\%%~nxD" >NUL 2>&1
        )
        FOR %%F IN ("%~3\VIAME\postgresql_temp\*") DO (
            MOVE "%%F" "%~3\VIAME\share\%%~nxF" >NUL 2>&1
        )
        RMDIR /S /Q "%~3\VIAME\postgresql_temp" >NUL 2>&1
    )
)
IF EXIST "!EXCLUDED_DIR!" RMDIR /S /Q "!EXCLUDED_DIR!"
ECHO [OK] Development folders restored

IF !ZIP_RESULT! NEQ 0 (
    ECHO [ERROR] 7-Zip failed with error code !ZIP_RESULT!
    ECHO Restoring install directory...
    MOVE "%~3\VIAME" "%~2"
    ENDLOCAL
    EXIT /B !ZIP_RESULT!
)
ECHO [OK] Zip archive created

ECHO Restoring install directory name...
MOVE "%~3\VIAME" "%~2"
IF ERRORLEVEL 1 (
    ECHO [WARNING] Failed to restore install directory name
    ECHO           The install directory is now at: %~3\VIAME
)

ECHO.
ECHO ========================================
ECHO Zip Package Created Successfully
ECHO ========================================
ECHO Location: %~3\%~4
ECHO.

ENDLOCAL
GOTO :EOF

REM ==============================================================================
REM CheckCTestError
REM Check if previous command failed and exit with error message
REM Arguments:
REM   %2 = Build stage name for error message
REM ==============================================================================
:CheckCTestError
IF %ERRORLEVEL% NEQ 0 (
    ECHO CTest build failed at %~2 with error code %ERRORLEVEL%
    EXIT /B %ERRORLEVEL%
)
GOTO :EOF
