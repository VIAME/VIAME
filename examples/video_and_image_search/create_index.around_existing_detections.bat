@echo off

REM Setup VIAME Paths (no need to set if installed to registry or already set up)

SET VIAME_INSTALL=.\..\..

CALL "%VIAME_INSTALL%\setup_viame.bat"

REM Existing detections to describe, a VIAME CSV for the images in ingest_list.txt.
REM The default is the sample detection file shipped for these images.

SET INPUT_DETECTIONS=..\scoring_and_evaluation\detections.csv

REM Run Pipeline

viame.exe index add -l ingest_list.txt -id "%INPUT_DETECTIONS%" --method existing -install "%VIAME_INSTALL%"

pause
