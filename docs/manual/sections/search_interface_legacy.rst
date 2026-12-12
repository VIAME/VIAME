:orphan:

========================================================
SEARCH and VIEW Interfaces for Video Search (Deprecated)
========================================================

This page keeps the instructions for the standalone SEARCH interface, and for reviewing
search results in the VIEW annotator, from before both were replaced by DIVE. It is not
linked from the manual's table of contents. For current instructions, see `video and
image query-based search
<https://viame.github.io/VIAME/sections/search_and_rapid_model_generation.html>`__,
which covers the Query page of DIVE and the command line.

****************
SEARCH Interface
****************

The standalone SEARCH interface predates the Query page of DIVE. It is deprecated: it
remains available but is no longer developed, and DIVE or the command line tools above
are recommended for new work. It searches an index built from the command line, as in
`ingest image or video data
<https://viame.github.io/VIAME/sections/search_and_rapid_model_generation.html#ingest-image-or-video-data>`__.

Perform an Image Query
======================

After performing an ingest 'bash launch_search_interface.sh' should be called to launch
the GUI.

.. image:: ../_static/images/iqr_3_launch_gui.jpg
   :width: 40%
   :align: center

In this example, we will first start with an image query.

1. Select, in the top left, Query -\> New
2. From the Query Type drop down, select Image Exemplar

Next select an image to use as an exemplar of what you are looking for. This image can
take one of two forms, either a large image containing many objects including your
object of interest, or a cropped out version of your object.

.. image:: ../_static/images/iqr_4_new_query.jpg
   :width: 40%
   :align: center

Whatever image you give, the system will generate a full-frame descriptor for your
entire image alongside sub-detections on regions smaller than the full image.

.. image:: ../_static/images/iqr_5_query_result.jpg
   :width: 40%
   :align: center

Select the box you are most interested in.

.. image:: ../_static/images/iqr_6_select_fish.jpg
   :width: 40%
   :align: center

Press the down arrow to highlight it (the selected box should light up in green). Press
okay on the bottom right, then okay again on the image query panel to perform the query.

Optionally, the below four instructions are an aside on how to generate an image chip
just showing your object of interest. They can be ignored if you don't need them. If the
default object proposal techniques are not generating boxes around your object for a
full frame, you can use this method then select the full frame descriptor around the
object. In the below we used the free GIMP painter tool to crop out a chip. Install this
using 'sudo apt-get install gimp', on Ubuntu, <https://www.gimp.org/> on Windows).

.. image:: ../_static/images/iqr_7_crop_fish.jpg
   :width: 40%
   :align: center

Right click on your image in your file browser, select 'Edit with Gimp', press Ctrl-C to
open the above dialogue, highlight the region of interest, press enter to crop.

.. image:: ../_static/images/iqr_8_cropped_fish.jpg
   :width: 40%
   :align: center

Save out your crop to wherever you want, preferably somewhere near your project folder.

.. image:: ../_static/images/iqr_9_select_fish_again.jpg
   :width: 40%
   :align: center

Now you can put this chip through the image query system, instead of the full frame one.

.. image:: ../_static/images/iqr_10_initial_results.jpg
   :width: 40%
   :align: center

Regardless which method you use, when you get new results they should look like this.
You can select them on the left and see the entries on the right. Your GUI may not look
like this depending on which windows you have turned on, but different display windows
can be enabled or disabled in Settings-\>Tool Views and dragged around the screen.

.. image:: ../_static/images/iqr_11_initial_results.jpg
   :width: 40%
   :align: center

Results can be exported by highlighting entries and selecting Query -\> Export Results
in the default VIAME csv format and others. You can show multiple entries at the same
time by highlighting them all (hold shift, press the first entry then the last),
right-clicking on them, and going to 'Show Selected Entries'.

Refine Results and Save a Model
===============================

.. image:: ../_static/images/iqr_12_adjudacation.jpg
   :width: 40%
   :align: center

When you perform an initial query, you can annotate results as to their correct-ness in
order to generate a model for said query concept. This can be accomplished via a few
key-presses. Either right click on an individual result and select the appropriate
option, or highlight an entry and press '+' or '-' on your keyboard for faster
annotation.

.. image:: ../_static/images/iqr_13_feedback.jpg
   :width: 40%
   :align: center

You might want to annotate entries from both the top results list, and the requested
feedback list (bottom left in the above). This can improve the performance of your model
significantly. After annotating your entries press 'Refine' on the top left.

.. image:: ../_static/images/iqr_14_next_n_results.jpg
   :width: 40%
   :align: center

There we go, that's a little better isn't it.

.. image:: ../_static/images/iqr_15_next_n_results.jpg
   :width: 40%
   :align: center

.. image:: ../_static/images/iqr_16_next_n_results.jpg
   :width: 40%
   :align: center

Okay these guys are a little weird, but nothing another round of annotations can't fix.

After you're happy with your models, you should export them (Query -\> Export IQR Model)
to a directory called 'trained_model' in your project folder for re-use on both new and
larger datasets.

.. image:: ../_static/images/iqr_17_saved_models.jpg
   :width: 40%
   :align: center

The category models directory should contain only .svm model files.

**************************************
Reviewing Search Model Results in VIEW
**************************************

The resultant detection .csv file is in the same common format that most other examples
in VIAME take. You can load this detection file up in the annotation GUI and select a
detection threshold for your newly-trained detector, `see here
<https://github.com/VIAME/VIAME/tree/main/examples/user_interfaces>`__. You can use
these models on any imagery, it doesn't need to be the same imagery you trained it on.

.. image:: ../_static/images/iqr_19_edited_detections.jpg
   :width: 15%
   :align: center

Correct Results and Train a Better Model
========================================

If you have a detection .csv file for corresponding imagery, and want to train a better
(deep) model for the data, you can first correct any mistakes (either
mis-classifications, grossly incorrect boxes, or missed detections) in the annotation
GUI. To do this, set a detection threshold you want to annotate at, do not change it,
and make the boxes as perfect as possible at this threshold. Over-ride any incorrectly
computed classification types, and create new detections for objects which were missed
by the initial model. Export a new detection csv (File-\>Export Tracks) after correcting
as many boxes as you can. Lastly, feed this into the ground-up `detector training
example <https://github.com/VIAME/VIAME/tree/main/examples/object_detector_training>`__.
Make sure to set whatever threshold you set for annotation in the \[train\].sh script
you use for new model training.

.. image:: ../_static/images/iqr_20_edited_detections.jpg
   :width: 40%
   :align: center
