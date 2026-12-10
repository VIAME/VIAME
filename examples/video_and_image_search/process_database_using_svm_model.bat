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

REM This pipeline reads the stored tracks and descriptors of the file-backed
REM index 'viame index add' builds. VIDEO_NAME is the indexed stream to process,
REM the basename of its video or image list.

SET VIDEO_NAME=ingest_list
SET DATABASE_DIR=database
IF NOT "%~2"=="" SET DATABASE_DIR=%~2

IF NOT EXIST "%DATABASE_DIR%\%VIDEO_NAME%_tracks.csv" (
    echo Error: No index of %VIDEO_NAME% found in %DATABASE_DIR%, build one with 'viame index add' first.
    pause
    exit /b 1
)

REM Run Pipeline

kwiver.exe runner "%VIAME_INSTALL%\configs\pipelines\database_apply_svm_models_file.pipe" ^
                  -s reader:file_name=%DATABASE_DIR%/%VIDEO_NAME%_tracks.csv ^
                  -s descriptors:indexed_descriptor_file=%DATABASE_DIR%/%VIDEO_NAME%_descriptors.csv ^
                  -s svm_refiner:refiner:svm_refiner:model_dir=%MODEL_DIR%

IF %ERRORLEVEL% NEQ 0 (
    pause
    exit /b 1
)

pause
