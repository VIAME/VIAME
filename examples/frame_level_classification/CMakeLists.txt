###
# Classifier training example
##

# Install remaining example files
set( EXAMPLE_INSTALL_FILES
     README.rst
     input_list.txt
     labels.txt )

if( WIN32 )
  set( EXAMPLE_INSTALL_FILES
       ${EXAMPLE_INSTALL_FILES}
       run_trained_model.bat )
else()
  set( EXAMPLE_INSTALL_FILES
       ${EXAMPLE_INSTALL_FILES}
       run_trained_model.sh )
endif()

if( VIAME_ENABLE_PYTORCH-NETHARN )
  if( WIN32 )
    set( EXAMPLE_INSTALL_FILES
         ${EXAMPLE_INSTALL_FILES}
         continue_training_deep_classifier.bat
         train_deep_frame_classifier.bat )
  else()
    set( EXAMPLE_INSTALL_FILES
         ${EXAMPLE_INSTALL_FILES}
         continue_training_deep_classifier.sh
         train_deep_frame_classifier.sh )
  endif()
endif()

if( VIAME_ENABLE_SVM )
  if( WIN32 )
    set( EXAMPLE_INSTALL_FILES
         ${EXAMPLE_INSTALL_FILES}
         train_svm_frame_classifier.bat )
  else()
    set( EXAMPLE_INSTALL_FILES
         ${EXAMPLE_INSTALL_FILES}
         train_svm_frame_classifier.sh )
  endif()
endif()

###
# Install pipelines to example directory
##
install( FILES       ${EXAMPLE_INSTALL_FILES}
         DESTINATION examples/frame_level_classification )

###
# Custom install of file to example images folder
##
install( FILES       fish_no_fish.csv
         DESTINATION examples/example_imagery/small_example_image_set1 )

###
# Training data folder for the training scripts, in the layout 'viame train -i'
# reads: labels.txt plus one subfolder of images and groundtruth per sequence
##
install( FILES       labels.txt
         DESTINATION examples/frame_level_classification/training_data )
install( FILES       fish_no_fish.csv
         DESTINATION examples/frame_level_classification/training_data/small_example_image_set1 )

if( VIAME_DOWNLOAD_MODELS )
  install( DIRECTORY   ${CMAKE_CURRENT_SOURCE_DIR}/../example_imagery/small_example_image_set1/
           DESTINATION examples/frame_level_classification/training_data/small_example_image_set1
           FILES_MATCHING PATTERN "*.png" )
endif()
