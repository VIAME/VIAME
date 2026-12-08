@echo off

REM Path to VIAME installation
SET VIAME_INSTALL=.\..\..

REM Processing options
SET INPUT_LIST=training_list.txt
SET LABEL_FILE=labels.txt
REM Seed model: the pack written by training, or an unpacked folder
IF EXIST "trained_model.zip" (
  SET INITIAL_MODEL=trained_model.zip
) ELSE IF EXIST "trained_model" (
  SET INITIAL_MODEL=trained_model
) ELSE (
  SET INITIAL_MODEL=category_models\trained_classifier.zip
)

REM Disable warnings
SET KWIMAGE_DISABLE_C_EXTENSIONS=1

REM Setup paths and run command
CALL "%VIAME_INSTALL%\setup_viame.bat"

REM Adjust log level
SET KWIVER_DEFAULT_LOG_LEVEL=info

IF EXIST "%INITIAL_MODEL%" (
  viame.exe train ^
    --input-list "%INPUT_LIST%" --labels "%LABEL_FILE%" ^
    -c "%VIAME_INSTALL%\configs\pipelines\train_frame_classifier_netharn_efficientnet.conf" ^
    --init-weights "%INITIAL_MODEL%" ^
    --threshold 0.0 %*
) ELSE (
  IF EXIST "deep_training" (
    viame.exe train ^
      --input-list "%INPUT_LIST%" --labels "%LABEL_FILE%" ^
      -c "%VIAME_INSTALL%\configs\pipelines\train_frame_classifier_netharn_efficientnet.conf" ^
      --continue ^
      --threshold 0.0 %*
  ) ELSE (
    ECHO Initial seed model or in progress training folder does not exist, exiting
  )
)

pause
