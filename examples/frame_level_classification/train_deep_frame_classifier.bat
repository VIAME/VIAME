@echo off

REM Path to VIAME installation
SET VIAME_INSTALL=.\..\..

REM Processing options
REM Training data folder: labels.txt plus one subfolder of images and
REM groundtruth per sequence (see README). It can also be a list of such
REM folders or videos, with the labels file beside the list.
SET INPUT_DIRECTORY=training_data

REM Disable warnings
SET KWIMAGE_DISABLE_C_EXTENSIONS=1

REM Setup paths and run command
CALL "%VIAME_INSTALL%\setup_viame.bat"

REM Adjust log level
SET KWIVER_DEFAULT_LOG_LEVEL=info

viame.exe train ^
  -i "%INPUT_DIRECTORY%" ^
  -c "%VIAME_INSTALL%\configs\pipelines\train_frame_classifier_netharn_efficientnet.conf" ^
  --threshold 0.0 %*

pause
