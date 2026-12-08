
==========================
Frame Level Classification
==========================

********
Overview
********

This document corresponds to `Frame-Level Classification`_ example in a VIAME Desktop
desktop installation.

.. _Frame-Level Classification: https://github.com/VIAME/VIAME/tree/main/examples/frame_level_classification

Frame classification is useful for computing properties such as whether or
not an organism is just within a frame (as opposed to counting instances of it)
or for performing techniques such as background (substrate) classification.

Two methods are provided, training SVM models which is useful for cases with
less training data, and deep (ResNet50) models for standard deep learning
classification when lots of training samples are provided. The third option
for generating full frame classifiers is using the search and rapid model
generation to perform it during video search. When there are lots of full
frame labels, the deep learning method generally yields the best performance.

Training data must be supplied in a similar format to object detector training,
that is the below directory structure (where '...' indicates a subdirectory):

| [root_training_dir]
| ...labels.txt
| ...folder1
| ......image001.png
| ......image002.png
| ......image003.png
| ......groundtruth.csv
| ...folder2
| ......image001.png
| ......image002.png
| ......groundtruth.csv
|

where groundtruth can be in any file format for which a
"detected_object_set_input" implementation exists (e.g. viame_csv, kw18, habcam),
and labels.txt contains a list of output categories (one per line) for
the trained detection model. "labels.txt" can also contain any alternative
names in the groundtruth which map back to the same output category label.
For example, see labels.txt for the groundtruth file fish_no_fish.csv in
example_imagery/small_example_image_set1. The "labels.txt" file allows the user to selectively
train models for certain sub-categories or super-categories of object by specifying
only the categories of interest to train a model for, and any synonyms for the
same category on the same line.

Instead of a root directory, training can also be given a list of data folders
(``--input-list``) and a separate label file (``--labels``). The example scripts
do this: training_list.txt names the example_imagery/small_example_image_set1
folder, which holds the images and fish_no_fish.csv.


.. dive-crosslink

******************
DIVE Documentation
******************

DIVE trains full-frame classifiers from the same annotations; see `DIVE pipelines and
training`_. The ``empty frame lbls`` utility pipeline adds a whole-frame box every N
frames so that frame-level labels can be applied to it.

.. _DIVE pipelines and training: https://viame.github.io/VIAME/sections/dive/Pipeline-Documentation.html


********************
Code and Build Flags
********************

Flags to enable when building VIAME from source for this example:

* ``VIAME_ENABLE_OPENCV``
* ``VIAME_ENABLE_PYTHON``
* ``VIAME_ENABLE_PYTORCH``
* ``VIAME_ENABLE_PYTORCH-NETHARN``
* ``VIAME_ENABLE_VXL``

Command line tools:

* tools/run.py -- ``viame run``
* tools/train.cxx -- ``viame train``

Pipeline and configuration files:

* configs/pipelines/train_frame_classifier_netharn_efficientnet.conf
* configs/pipelines/train_frame_classifier_libsvm_svm.conf

Source code:

* plugins/opencv/random_hue_shift.cxx
* plugins/pytorch/netharn_trainer.py
