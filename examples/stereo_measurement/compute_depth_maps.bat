@echo off

REM Setup VIAME Paths (no need to set if installed to registry or already set up)

SET VIAME_INSTALL=.\..\..

CALL "%VIAME_INSTALL%\setup_viame.bat"

REM Input image lists for each camera, stereo calibration, and output folder

SET LEFT_IMAGE_LIST=cam1_images.txt
SET RIGHT_IMAGE_LIST=cam2_images.txt
SET CALIBRATION_FILE=calibration_matrices.npz
SET OUTPUT_DIRECTORY=depth_maps

IF NOT EXIST "%OUTPUT_DIRECTORY%" MKDIR "%OUTPUT_DIRECTORY%"

REM Run Pipeline

kwiver.exe runner "%VIAME_INSTALL%\configs\pipelines\stereo_compute_rectified_disparity.pipe" ^
                  -s input1:video_filename=%LEFT_IMAGE_LIST% ^
                  -s input2:video_filename=%RIGHT_IMAGE_LIST% ^
                  -s depth_map:computer:ocv_stereo_disparity:calibration_file=%CALIBRATION_FILE% ^
                  -s output:file_name_template=%OUTPUT_DIRECTORY%/map%%06d.png %*

pause
