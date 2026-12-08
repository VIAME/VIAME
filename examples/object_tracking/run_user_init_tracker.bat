@echo off

REM Setup VIAME Paths (no need to set if installed to registry or already set up)

SET VIAME_INSTALL=.\..\..

REM Processing options: an image list, and user-initialized tracks for it in
REM viame_csv format. Single-state entries (a box on one frame) are seeds the
REM tracker extends; multi-state entries are kept as they are.

SET INPUT_LIST=input_list.txt
SET INPUT_TRACKS=..\object_detector_training\training_data_mouss\seq1\groundtruth.csv
SET OUTPUT_TRACKS=computed_tracks.csv

CALL "%VIAME_INSTALL%\setup_viame.bat"

REM Run Pipeline

kwiver.exe runner "%VIAME_INSTALL%\configs\pipelines\utility_track_selections_default_mask.pipe" ^
  -s input:video_filename=%INPUT_LIST% ^
  -s detection_reader:file_name=%INPUT_TRACKS% ^
  -s track_reader:file_name=%INPUT_TRACKS% ^
  -s track_writer:file_name=%OUTPUT_TRACKS%

PAUSE
