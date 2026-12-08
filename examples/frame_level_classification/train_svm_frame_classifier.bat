@echo off

REM Path to VIAME installation
SET VIAME_INSTALL=.\..\..

REM Processing options
REM Training data: a list of folders, each holding images and their
REM groundtruth, plus the category labels to train
SET INPUT_LIST=training_list.txt
SET LABEL_FILE=labels.txt

REM Setup paths and run command
CALL "%VIAME_INSTALL%\setup_viame.bat"

REM Adjust log level
SET KWIVER_DEFAULT_LOG_LEVEL=info

viame.exe train ^
  --input-list "%INPUT_LIST%" --labels "%LABEL_FILE%" ^
  -c "%VIAME_INSTALL%\configs\pipelines\train_frame_classifier_libsvm_svm.conf" ^
  --threshold 0.0 %*

pause
