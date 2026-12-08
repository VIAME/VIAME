@echo off

REM Setup VIAME Paths (no need to set if installed to registry or already set up)

SET VIAME_INSTALL=.\..\..

REM Folder of videos (or of image sequence folders) to summarize and index.
REM The default points at a short image sequence shipped with VIAME.
SET INPUT_DIRECTORY=..\example_imagery\mouss_example_image_set1

CALL "%VIAME_INSTALL%\setup_viame.bat"

REM Run Pipeline

viame.exe run --init -d "%INPUT_DIRECTORY%" ^
  --detection-plots ^
  -plot-threshold 0.25 -frate 2 -plot-smooth 2 ^
  -p pipelines\index_generic.pipe --build-index

pause
