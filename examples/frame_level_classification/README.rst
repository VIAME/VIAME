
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

**Where this can be done:**

- **DIVE Desktop** and **VIAME Web** (DIVE in a web browser): label frames with the utility
  pipelines, then train and run the classifier, as described next.
- **Command line:** ``viame train`` and ``viame run``, or the scripts in this folder.

******************************************
Training a Frame Classifier in the DIVE UI
******************************************

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Run-Pipeline-Utilities.jpg
   :width: 70%
   :align: center
   :alt: The DIVE Run Pipeline menu with the Utilities category open
   :target: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Run-Pipeline-Utilities.jpg

A frame classifier can be trained entirely from DIVE:

1. Open the dataset in DIVE, click **Run Pipeline**, and run ``empty frame lbls fixed
   interval`` from the **Utilities** category. It adds whole-frame tracks, each covering
   a fixed number of frames (10 by default, set from its gear icon); ``empty frame lbls
   auto`` instead starts a new track at each detected shot change.
2. Set the type of each whole-frame track to the class of the frames it covers, such as
   ``sand`` or ``rock``. Tracks over frames of no interest can be deleted or given a
   background class.
3. On DIVE Desktop, open the **Training** tab (on DIVE Web, select the datasets and
   click **Run Training**), name the model and choose a frame classifier configuration:
   ``train_frame_classifier_default`` for plenty of labeled frames, or
   ``train_frame_classifier_libsvm_svm`` for only a few.
4. Add the datasets and click **Train on (N) Datasets**. When the job finishes, the
   classifier is listed under **Trained** in the **Run Pipeline** menu.

********************************
Training from the Command Line
********************************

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
For example, see training_data/labels.txt for the corresponding groundtruth
file in training_data/small_example_image_set1. The "labels.txt" file allows the user to selectively
train models for certain sub-categories or super-categories of object by specifying
only the categories of interest to train a model for, and any synonyms for the
same category on the same line.

The example scripts train on the training_data folder by default. Their
INPUT_DIRECTORY can instead name a list of data folders or videos (one per
line), with a labels.txt beside the list.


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
