@echo off

REM Path to VIAME installation
SET VIAME_INSTALL=C:\Program Files\VIAME

REM Setup paths and run command
CALL "%VIAME_INSTALL%\setup_viame.bat"

kwiver.exe runner "%VIAME_INSTALL%\configs\pipelines\database_apply_svm_models_file.pipe" ^
                  -s reader:file_name=database/input_list_tracks.csv ^
                  -s descriptors:indexed_descriptor_file=database/input_list_descriptors.csv

PAUSE
