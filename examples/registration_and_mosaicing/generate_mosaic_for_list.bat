@echo off

REM Setup VIAME Paths (no need to set if installed to registry or already set up)

SET VIAME_INSTALL=.\..\..

REM Images to register and mosaic, in sequence order. The default selects the
REM first ten frames of a camera sequence shipped with VIAME.
SET INPUT_IMAGE_PATTERN=..\example_imagery\camtrawl_example_image_set1\left\0370*.jpg

CALL "%VIAME_INSTALL%\setup_viame.bat"

SET KWIVER_DEFAULT_LOG_LEVEL=error

REM Run Pipeline

dir /s/b/o "%INPUT_IMAGE_PATTERN%" > input_list.txt

kwiver.exe runner "%VIAME_INSTALL%\configs\pipelines\register_using_homographies.pipe" ^
                  -s input:video_filename=input_list.txt
IF NOT "%ERRORLEVEL%"=="0" EXIT /B 1

python.exe %VIAME_INSTALL%\configs\mosaic.py first_mosaic.png output-homog.txt input_list.txt --step 1
