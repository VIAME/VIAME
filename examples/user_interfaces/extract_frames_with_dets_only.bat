@echo off

REM Path to VIAME installation
SET VIAME_INSTALL=.\..\..

REM Input and output folders. INPUT can be a folder of videos or of image
REM sequence folders, with viame_csv annotations alongside each video or
REM in each sequence folder. The default points at sample data shipped
REM with VIAME (one folder of images plus annotations per sequence).
SET INPUT=..\object_detector_training\training_data_mouss
SET OUTPUT=frames

REM The default frame rate is only used when the csvs alongside videos
REM do not contain frame rates, otherwise the CSV frame rate is used.
SET DEFAULT_FRAME_RATE=5

REM Set to true to output CSVs for the extracted frames (renumbered to match
REM the output frame numbering). The output CSVs will be in the output folder.
SET OUTPUT_CSVS=true

REM Setup paths and run command
CALL "%VIAME_INSTALL%\setup_viame.bat"

IF "%OUTPUT_CSVS%"=="true" (
  SET PIPELINE=pipelines/filter_tracks_only_adjust_csv.pipe
) ELSE (
  SET PIPELINE=pipelines/filter_tracks_only.pipe
)

viame.exe run ^
  -i "%INPUT%" -o %OUTPUT% -frate %DEFAULT_FRAME_RATE% ^
  -p "%PIPELINE%" ^
  -auto-detect-gt viame_csv

pause
