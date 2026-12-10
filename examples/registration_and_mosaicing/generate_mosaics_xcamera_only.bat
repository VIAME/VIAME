@echo off

REM Path to VIAME installation
SET VIAME_INSTALL=.\..\..

REM Processing options. INPUT is a multi-camera folder (left/right or
REM left/center/right camera subfolders); mosaics are only built across the
REM cameras at each time slice, so the cameras' views must overlap enough to
REM be related by a homography (a planar or distant scene). The default points
REM at the stereo pair shipped with VIAME, whose close-range parallax is too
REM strong for that; point INPUT at your own overlapping cameras, or pass
REM the folder as this script's first argument.
SET INPUT=..\example_imagery\camtrawl_example_image_set1
IF NOT "%~1"=="" SET INPUT=%~1
SET OUTPUT=output

REM Extra resource utilization options
SET TOTAL_GPU_COUNT=1
SET PIPES_PER_GPU=1

REM Setup paths and run command
CALL "%VIAME_INSTALL%\setup_viame.bat"

viame.exe run -i "%INPUT%" -o "%OUTPUT%" -p auto --mosaic --xcamera-only -gpus %TOTAL_GPU_COUNT% -pipes-per-gpu %PIPES_PER_GPU% -install "%VIAME_INSTALL%"

pause
