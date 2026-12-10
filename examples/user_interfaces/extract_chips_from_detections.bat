@echo off

REM Location of VIAME install
SET VIAME_INSTALL=.\..\..

REM Processing options. INPUT can be a folder of videos or of image
REM sequence folders, with viame_csv annotations alongside each video or
REM in each sequence folder. The default points at sample data shipped
REM with VIAME (one folder of images plus annotations per sequence).
SET INPUT=..\object_detector_training\training_data_mouss
SET OUTPUT=output
SET PIPELINE=pipelines\filter_extract_chips.pipe

REM The default frame rate is only used when the csvs alongside videos
REM do not contain frame rates, otherwise the CSV frame rate is used.
SET DEFAULT_FRAME_RATE=5

REM Setup paths and run command
CALL "%VIAME_INSTALL%\setup_viame.bat"

viame.exe run ^
  -i "%INPUT%" -o %OUTPUT% -frate %DEFAULT_FRAME_RATE% ^
  -p %PIPELINE% -auto-detect-gt viame_csv

pause
