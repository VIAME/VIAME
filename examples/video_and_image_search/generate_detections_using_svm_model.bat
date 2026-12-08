@echo off

REM Setup VIAME Paths (no need to set if installed to registry or already set up)

SET VIAME_INSTALL=.\..\..

CALL "%VIAME_INSTALL%\setup_viame.bat"

REM Folder of .svm models to apply, e.g. exported from a search (Query, Export IQR Model)

SET MODEL_DIR=trained_model
IF NOT "%~1"=="" SET MODEL_DIR=%~1

IF NOT EXIST "%MODEL_DIR%\*.svm" (
    echo Error: No .svm models found in %MODEL_DIR%, export or train one first.
    pause
    exit /b 1
)

REM Run Pipeline

kwiver.exe runner "%VIAME_INSTALL%\configs\pipelines\detector_svm_over_generic_proposals.pipe" ^
                  -s input:video_filename=ingest_list.txt ^
                  -s svm_refiner:refiner:svm_refiner:model_dir=%MODEL_DIR%

IF %ERRORLEVEL% NEQ 0 (
    pause
    exit /b 1
)

pause
