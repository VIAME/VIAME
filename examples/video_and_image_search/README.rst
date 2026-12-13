
==================================
Video and Image Query-Based Search
==================================

This document corresponds to the `video and image search`_ folder contained within a VIAME
desktop installation. Search finds objects in an archive of unannotated imagery or video from an
example of what is being looked for, and can turn the results into a detection model for a new
category of object. Both are used to bootstrap annotation for training more accurate models.

In short: you show the system one example of what you are looking for, it returns the most
similar objects in your data, and you mark which results are right. A few rounds of marking give
a simple model that can find the same kind of object in new data.

To find objects from a description in words instead, with no index or example image
needed, see `text query and VLM`_.

**Where this can be done:**

- **DIVE Desktop:** the Query page indexes, searches, refines, and saves models and
  annotations. This is the recommended route, described below.
- **VIAME Web** (DIVE in a web browser): the Query tab searches and refines; saving models
  and annotations currently needs DIVE Desktop or the command line.
- **Command line:** ``viame index`` and the scripts in this folder, for large archives,
  machines without a display and scripted workflows.

.. _video and image search: https://github.com/VIAME/VIAME/tree/main/examples/video_and_image_search
.. _text query and VLM: https://viame.github.io/VIAME/sections/text_query_and_vlm.html

How Search Works
================

Searching takes two steps. The archive is first indexed, which means every image or video is
looked through once and a description of each object is recorded, so that later searches are
fast. In more detail: a pipeline describes regions of each
image or video with a descriptor, and the descriptors are stored in an index. The regions
described can be whole frames, object detections, or object tracks. At query time a descriptor
is computed for the query image or video, and the entries of the index closest to it are
returned.

The results can then be refined by marking which are correct and which are not, a procedure
called iterative query refinement (IQR). Each round of feedback trains a model for the query and
re-ranks the results with it. Saving that model out is rapid model generation: the model can be
for a new object category, or an attribute of an existing one, and can be run in detection
pipelines or used to start later searches.

Searching in the DIVE UI
========================

The Query page of DIVE Desktop searches many datasets at once, from an image, a frame of a
video, an existing annotation or a text description. It needs no scripts or project folder. The
`DIVE query <https://viame.github.io/VIAME/sections/dive/Query.html#search-by-example>`__ page
documents it in full, with step by step instructions; the help button on the Query page opens
it.

Building an Index
-----------------

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Query-Index.jpg
   :width: 80%
   :align: center
   :alt: The Index view of the DIVE Desktop Query page with nine SEFSC videos indexed by detection and tracking and two more ready to index
   :target: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Query-Index.jpg

Open the Query tab, or select datasets in the Library and click Index. Add the datasets to be
searched, choose how they are described, and press Build index:

* Around generic detections - runs the generic object detector and describes its boxes
* Detection and tracking - detects and tracks, then describes the tracks
* Around existing annotations - describes the annotations a dataset already has
* Whole frames - describes each frame as a whole, with no detector

If unsure, start with Around generic detections. Use Whole frames to find scenes rather than
objects, or when the detector misses the objects of interest. Builds run as jobs on the Jobs
page. Every indexed dataset shares one index, which datasets can
be added to or removed from later.

Running a Query
---------------

A query starts from one of:

* Image - choose an image file, and drag a box around one object or leave the whole image as the
  example
* Video - choose a dataset or video file and a frame, and optionally drag a box on it
* Annotation - in the annotation viewer, the Image Query panel of the context sidebar searches
  from the selected annotation or track
* Text - type what to find, which is searched for with the SAM3 add-on, installed from the **Add-Ons** tab
  of DIVE Desktop or as described on the `VIAME Add-Ons wiki <https://github.com/VIAME/VIAME/wiki/Installing-Add-Ons>`__; see `text query and
  VLM`_

Results come back as a grid of cropped images, ranked by similarity. Below, a box drawn around a
fish on one frame of a SEFSC video searches nine indexed videos:

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Query-Results.jpg
   :width: 80%
   :align: center
   :alt: Results of a video frame query on SEFSC videos, a grid of fish crops ranked by similarity
   :target: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Query-Results.jpg

Mark results correct or incorrect with the buttons on each result and press Refine to re-rank
them, repeating until the results are as wanted. Marked results are outlined in green or red, and
the counts beside Refine show how many of each there are:

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Query-Review.jpg
   :width: 80%
   :align: center
   :alt: The same results with four marked as correct matches, two marked incorrect and the rest not yet reviewed
   :target: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Query-Review.jpg

Saving a Model and Annotations
------------------------------

Save model keeps the refined model as a trained pipeline, listed in the trained category of the
DIVE pipeline menu, which is then run on other datasets like any other detector. A saved model can also start a new search. Accepted results are written
to their datasets as annotations with Save on the results toolbar, without leaving the page.

On the Web
----------

The web version has a Query tab for image and video frame queries with refinement, described in
`DIVE query <https://viame.github.io/VIAME/sections/dive/Query.html#search-on-the-web>`__.
Saving models and saving results as annotations currently need DIVE Desktop or the command line. Text queries
run on the web as pipelines; see `text query and VLM`_.

Searching from the Command Line
===============================

This section is for users comfortable with a terminal; everything above can be done in DIVE
without it. The same index and queries are available from a terminal through ``viame index`` and the scripts
in this folder, which suits large archives, machines without a display and scripted workflows.

Initial Setup
-------------

Building and running this example requires either a VIAME install or a build from source,
along with the python packages numpy, pymongo, torch, torchvision, matplotlib, and python-tk.

First, you should decide where you want to run this example from. Doing it in the example folder
tree is fine as a first pass, but if it is something you plan on running a few times or on multiple
datasets, you probably want to select a different place in your user space to store generated
databases and model files. This can be accomplished by making a new folder in your directory
and either copying the scripts (.sh, .bat) from this example into this new directory, or via
copying the project files located in [VIAME-INSTALL]/configs/prj-linux (or prj-windows) to this
new directory. After copying these scripts to the directory you want to run them from, you may need
to make sure the first line in the top, "VIAME_INSTALL", points to the location
of your VIAME installation (as shown below) if your installation is in a non-default directory, or
you copied the example files elsewhere. If using windows, all '.sh' scripts in the below will
be '.bat' scripts that you should be able to just double-click to run.

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/iqr_0_new_project.jpg
   :width: 40%
   :align: center
   :target: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/iqr_0_new_project.jpg

Ingest Image or Video Data
--------------------------

First, create_index.[type].sh should be called to initialize a new database, and populate it
with descriptors generated around generic objects to be queried upon. Here, [type] can either
be 'around_detections', 'detection_and_tracking', or 'full_frame_only', depending on if you want
to run matching on spatio-temporal object tracks, object detections, or full frames respectively
(see VIAME quick start guide). If you want to run it on a custom selection of images, make a file
list of images called 'ingest_list.txt' containing your images, one per line. For example, if you
have a folder containing png images, run 'ls [folder]/\*.png > ingest_list.txt' on the command line
to make this list. Alternatively, if ingesting videos, make a directory called 'videos' which contains
all of your .mpg, .avi, .etc videos. If you look in the ingest scripts, you can see links to these
sources if you wish to change them. Next run the ingest script, as below.

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/iqr_1_ingest.jpg
   :width: 40%
   :align: center
   :target: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/iqr_1_ingest.jpg

This should take a little bit if the process is successful, see below. If you already have a
database present in your folder it will ask you if you want to remove it.

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/iqr_2_ingest.png
   :width: 40%
   :align: center
   :target: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/iqr_2_ingest.png

If your ingest was successful, you should get a message saying 'ingest complete" with no
errors in your output log. If you get an error, and are unable to decipher it, send a copy
of your database/Logs folder and console output to 'viame.developers@gmail.com'.

Managing the Index
------------------

'viame index' is the tool behind the create_index scripts and the way to maintain an
index afterwards: 'viame index add -l list.txt' (or '-d videos', '-v video.mp4') ingests
more media into an existing index, 'viame index list' and 'viame index status [stream]'
show what is indexed, 'viame index remove [stream]' drops a video, and 'viame index build'
refreshes the hash codes (with '--retrain' to retrain the ITQ model over everything).
'viame index hash' is the low-level tool that trains a model and hash codes from an
arbitrary descriptor file or table.

Index Storage
-------------

By default the index is a set of plain files in the 'database' folder, one group per
ingested video or image list sharing its basename: '[name].index' (a JSON manifest that
marks the entry as indexed), '[name]_descriptors.csv' (descriptor ids, track references
and per-frame history), '[name]_tracks.csv' (the object tracks), '[name]_descriptors.npy'
(the descriptor vectors as a float32 matrix), '[name]_uids.txt' (the id of each row) and
'[name]_hashes.npy' (locality-sensitive hash codes of each row). The ITQ hashing model
shared by every entry lives in 'database/ITQ'. Adding a video re-runs the ingest for it
and refreshes only its own files; removing one is deleting its files. No server process
is involved, and the folder can be copied or backed up as-is.

The earlier embedded PostgreSQL store is still available: pass '--backend postgres' to
'viame index add' (the database is initialised on the first add) and
'--index-backend postgres' to 'viame search'. Both backends use the same ITQ files,
but a folder holds one or the other, not a mix; commands on an existing index detect
its backend.

Perform a Query
---------------

``perform_cli_query`` searches the index from the command line. It takes a track file holding a
box around each object to search for (``query_box.csv``) and a list of the images those boxes
are on (``query_list.txt``), and writes the matches to ``query_results.csv`` as tracks, with the
similarity of each as its confidence:::

  bash perform_cli_query.sh query_box.csv query_list.txt query_results.csv

Re-Run Models on Additional Data
--------------------------------

If you have one or more .svm model files in your trained_model folder, they can be run with the
scripts in this folder: ``generate_detections_using_svm_model`` runs the generic detector over
ingest_list.txt and scores its detections, ``process_full_frames_using_svm_model`` scores whole
frames, and ``process_database_using_svm_model`` scores what is already in the index. This can
either be on the same data you just processed, or new data. Each produces a detection file
called 'svm_detections.csv' containing a probability for each input model in the trained_model
directory per detection. In DIVE, a model saved from the Query page is run instead from
**Run Pipeline** → **Trained**, like any other detector.

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/iqr_18_produced_detections.png
   :width: 40%
   :align: center
   :target: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/iqr_18_produced_detections.png

The resulting detection file is in the VIAME CSV format that most other examples in
VIAME take. To review it, open the imagery in DIVE and click **Import** in the top bar
to load the file, then use the confidence threshold in the type list to choose a
threshold for the new detector. The models can be run on any imagery, not only the
imagery they were trained on.

Correct Results and Train a Better Model
----------------------------------------

To train a better (deep) model from these detections, first correct them in DIVE. Set
the confidence threshold you want to annotate at and leave it fixed, then make the boxes
above it as accurate as possible: fix wrong classes, adjust boxes that are badly off,
and add detections for objects the model missed. Then train a detector, either from DIVE
or from the command line after exporting the annotations as VIAME CSV with **Export**;
see `detector training
<https://viame.github.io/VIAME/sections/object_detector_training.html>`__. When training
from the command line, set the same threshold in the training script.


.. dive-crosslink

DIVE Documentation
==================

`DIVE query`_ covers running video and image search from the interface, along with
managing the search index for individual sequences, and text queries.

.. _DIVE query: https://viame.github.io/VIAME/sections/dive/Query.html


Code and Build Flags
====================

Flags to enable when building VIAME from source for this example:

* ``VIAME_ENABLE_DARKNET``
* ``VIAME_ENABLE_POSTGRESQL``
* ``VIAME_ENABLE_PYTHON``
* ``VIAME_ENABLE_PYTORCH``
* ``VIAME_ENABLE_PYTORCH-RF-DETR``
* ``VIAME_ENABLE_PYTORCH-VISION``
* ``VIAME_ENABLE_SVM``
* ``VIAME_ENABLE_VIVIA``
* ``VIAME_ENABLE_VXL``

Add-ons providing the pipelines or models used: ``generic``.

Command line tools:

* tools/database.py -- ``viame database``
* tools/index.py -- ``viame index``
* tools/search.py -- ``viame search``
* tools/view.py -- ``viame view``

Pipeline and configuration files:

* configs/add-ons/generic/detector_svm_over_generic_proposals.pipe
* configs/pipelines/query_retrieval_and_iqr.pipe
* configs/pipelines/query_from_track.pipe
* configs/pipelines/database_apply_svm_models.pipe
* configs/pipelines/frame_classifier_svm.pipe

Source code:

* plugins/core/average_track_descriptors.cxx
* plugins/core/create_database_query_process.cxx
* plugins/core/filter_frame_process.cxx
* plugins/core/full_frame_detector.cxx
* plugins/core/image_to_image_set_process.cxx
* plugins/core/query_track_descriptor_set_csv.cxx
* plugins/core/refine_detections_add_fixed.cxx
* plugins/core/refine_detections_nms.cxx
* plugins/core/select_database_query_process.cxx
* plugins/core/windowed_detector.cxx
* plugins/core/write_query_results_as_tracks_process.cxx
* plugins/cppdb/object_track_descriptors_db_process.cxx
* plugins/pytorch/rf_detr_detector.py
* plugins/pytorch/torchvision_descriptors.py
* plugins/svm/process_query_process.cxx
