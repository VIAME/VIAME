@echo off

REM Setup VIAME Paths (no need to set if installed to registry or already set up)

SET VIAME_INSTALL=.\..\..

CALL "%VIAME_INSTALL%\setup_viame.bat"

REM Folder of .svm models to apply, e.g. exported from a search (Query, Export IQR Model)

SET MODEL_DIR=trained_model

IF NOT EXIST "%MODEL_DIR%\*.svm" (
    echo Error: No .svm models found in %MODEL_DIR%, export a model from a search first.
    pause
    exit /b 1
)

REM This pipeline reads the stored tracks and descriptors from a PostgreSQL-backed
REM index, built with 'viame index add ... --backend postgres'. VIDEO_NAME is the
REM indexed stream to process, the basename of its video or image list.

SET VIDEO_NAME=ingest_list

IF NOT EXIST "database\SQL" (
    echo Error: No PostgreSQL index found in database, build one with --backend postgres first.
    pause
    exit /b 1
)

REM Start the index's database server for the run, and stop it afterwards

python.exe "%VIAME_INSTALL%\configs\database.py" start

REM Run Pipeline

kwiver.exe runner "%VIAME_INSTALL%\configs\pipelines\database_apply_svm_models.pipe" ^
                  -s reader:reader:db:video_name=%VIDEO_NAME% ^
                  -s descriptors:video_name=%VIDEO_NAME% ^
                  -s svm_refiner:refiner:svm_refiner:model_dir=%MODEL_DIR%

SET PIPELINE_STATUS=%ERRORLEVEL%

python.exe "%VIAME_INSTALL%\configs\database.py" stop

IF %PIPELINE_STATUS% NEQ 0 (
    pause
    exit /b 1
)

pause
