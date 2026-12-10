@echo off

REM Path to VIAME installation
SET VIAME_INSTALL=.\..\..

REM Processing options. INPUT is a folder of image sequences (or of
REM left/right camera subfolders); a mosaic is built for each sequence. The
REM default points at a short image sequence shipped with VIAME.
SET INPUT=..\example_imagery\mouss_example_image_set1
SET OUTPUT=output

REM Extra resource utilization options
SET TOTAL_GPU_COUNT=1
SET PIPES_PER_GPU=1

REM Setup paths and run command
CALL "%VIAME_INSTALL%\setup_viame.bat"

viame.exe run -i "%INPUT%" -o "%OUTPUT%" -p auto --mosaic -gpus %TOTAL_GPU_COUNT% -pipes-per-gpu %PIPES_PER_GPU% -install "%VIAME_INSTALL%"

pause
