@echo off

REM Setup VIAME Paths (no need to set if installed to registry or already set up)

SET VIAME_INSTALL=.\..\..

CALL "%VIAME_INSTALL%\setup_viame.bat"

REM Input image lists and stereo calibration

SET LEFT_IMAGE_LIST=cam1_images.txt
SET RIGHT_IMAGE_LIST=cam2_images.txt
SET CALIBRATION_FILE=calibration_matrices.npz

REM Annotations (VIAME CSV) for each camera, with head/tail keypoints on the
REM fish to measure; tracks with the same ID in both files are a stereo pair.
REM Replace these with your own annotations. The defaults are the tracks written
REM by the measure_via_default_fish example, so run that first.

SET LEFT_ANNOTATIONS=computed_tracks1.csv
SET RIGHT_ANNOTATIONS=computed_tracks2.csv

REM Output annotations with lengths added

SET LEFT_OUTPUT=measured_tracks1.csv
SET RIGHT_OUTPUT=measured_tracks2.csv

REM Run Pipeline

kwiver.exe runner "%VIAME_INSTALL%\configs\pipelines\stereo_measure_current_annots_default.pipe" ^
                  -s input1:video_filename=%LEFT_IMAGE_LIST% ^
                  -s input2:video_filename=%RIGHT_IMAGE_LIST% ^
                  -s measurer:calibration_file=%CALIBRATION_FILE% ^
                  -s track_reader1:file_name=%LEFT_ANNOTATIONS% ^
                  -s track_reader2:file_name=%RIGHT_ANNOTATIONS% ^
                  -s track_writer1:file_name=%LEFT_OUTPUT% ^
                  -s track_writer2:file_name=%RIGHT_OUTPUT% %*

pause
