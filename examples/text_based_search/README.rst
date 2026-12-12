==================
Text Query and VLM
==================

********
Overview
********

This document corresponds to the `text query and VLM
<https://github.com/VIAME/VIAME/tree/main/examples/text_based_search>`__ example folder
within a VIAME desktop installation.

A text query finds objects from a description in words, such as "fish" or "sea turtle",
instead of from a trained detector or an example image. Nothing has to be annotated or
indexed first, which makes it a quick way to get initial detections on new imagery.
Three methods are available:

.. list-table::
   :header-rows: 1

   * - Method
     - Produces
     - Needs
   * - SAM3
     - Boxes, masks and tracks
     - SAM3 add-on, CUDA GPU
   * - Vision-language model (VLM)
     - Boxes, optionally linked into tracks
     - A model served locally by Ollama
   * - Zero-shot detector
     - Boxes
     - Downloads its model on first use

Results from any of them can be corrected in DIVE and used to train a standard detector,
which will then run faster than the text query that produced them. See `detector
training <https://viame.github.io/VIAME/sections/object_detector_training.html>`__.

SAM3
====

`Meta's SAM3 model <https://github.com/facebookresearch/sam3>`__ finds every object
matching a short name, such as "fish", "sea turtle" or "bird", and outlines each one
with a mask. Rather than ingesting data into a search database and refining a search
with feedback, you describe the objects you are looking for. The tracking pipelines use
SAM3's own text prompts and video tracker, producing polygon masks and multi-frame
tracks. The per-frame pipelines find boxes with Grounding DINO and outline them with
SAM3. SAM3 needs the SAM3 add-on and a CUDA-capable GPU.

Vision-Language Models
======================

A vision-language model (VLM) is a general model that takes an image and a written
request and answers in text. VIAME asks it to locate every instance of the query in each
frame and converts the answer into boxes. A VLM can be given longer and more specific
descriptions than the other two methods, such as "fish partly hidden behind coral", but
it is slower and returns boxes only. The model, Qwen3-VL 8B by default, is served by
`Ollama <https://ollama.com>`__.

- A VLM gives no confidence, so every detection is reported with a score of 1. There is
  no threshold to tune, and results should be reviewed before use.
- Images are reduced so their longer side is at most 1280 pixels before being sent to
  the model. Small objects in large images may be missed.
- Every frame is a separate request to the model. Expect seconds per frame rather than
  frames per second.

Zero-Shot Detector
==================

The zero-shot detector runs Grounding DINO, which finds objects matching a fixed list of
class names, "foreground object" by default. It needs no add-on and no separate server,
and downloads its model the first time it runs, but the class names are set in the
pipeline file rather than typed in at run time.

Choosing a Method
=================

.. list-table::
   :header-rows: 1

   * - When
     - Use
   * - Masks or tracks are needed
     - SAM3
   * - The target is a common object with a simple name
     - SAM3 or the zero-shot detector
   * - The target needs a longer description to tell it apart
     - VLM
   * - No add-on is installed
     - Zero-shot detector

**Where this can be done:**

- **DIVE Desktop:** the Text Query button in the annotation viewer, text search on the
  Query page, and the text query pipelines, described below.
- **VIAME Web** (DIVE in a web browser): the text query pipelines from the **Run
  Pipeline** menu.
- **Command line:** run a text query pipeline with ``viame run``, or one of the scripts
  in this folder.
- **Programming APIs:** run a text query pipeline from Python through the `Python
  interface <https://viame.github.io/VIAME/sections/python_interface.html>`__.

***************************
Text Queries in the DIVE UI
***************************

DIVE is the easiest way to run a text query. DIVE Desktop has a Text Query button and
panel in the annotation viewer, and text search on its Query page. DIVE Desktop and DIVE
Web can both run the text query pipelines from the **Run Pipeline** menu. The `DIVE
query <https://viame.github.io/VIAME/sections/dive/Query.html#text-queries>`__ page
describes each of these in full.

Before You Start
================

- **SAM3:** install the SAM3 add-on, either from the **Add-Ons** tab of DIVE Desktop,
  which downloads and installs it in one step, or as described on the `VIAME Add-Ons
  wiki <https://github.com/VIAME/VIAME/wiki/Installing-Add-Ons>`__. On DIVE Web, an
  administrator installs it on the server. SAM3 requires a CUDA-capable GPU.
- **Vision-language model:** install Ollama and download a model, as described in
  `Setting up Ollama`_. DIVE Desktop shows these steps when a model is chosen that is
  not installed yet.

Setting up Ollama
=================

The model is served by `Ollama <https://ollama.com>`__, which runs on the same machine
or another one on the network.

1. Install Ollama and start it.
2. Download a model that accepts images:

.. code-block:: bash

   ollama pull qwen3-vl:8b

VIAME looks for the server at ``localhost:11434``. To use a server elsewhere, set the
``OLLAMA_HOST`` environment variable, as for the Ollama command itself.

In the Annotation Viewer (Desktop)
==================================

Click the Text Query button in the editing toolbar, or press Q, choose the model, type a
description of the objects to find and press Search. The query runs on the current
frame, or on every frame as a job when Apply to all frames is checked. The same choices
are in the Text Query panel of the context sidebar, which with a vision-language model
can also answer questions about the current frame or the selected track and save the
answers as attributes.

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Text-Query-Dialog.jpg
   :width: 80%
   :align: center
   :alt: The Text Query dialog in the DIVE annotation viewer
   :target: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Text-Query-Dialog.jpg

*The Text Query dialog, opened from the Q button in the editing toolbar.*

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/Text-Query-Result1.jpg
   :align: center

*Results of a SAM3 text query showing automatically detected and tracked fish with
segmentation outlines and tracks.*

On the Query Page (Desktop)
===========================

The Text mode of the Query page searches sampled frames of many datasets at once with
SAM3 and shows the hits as a grid. Each hit can be opened in the annotation viewer, or
used to start an image search for similar objects; see `video and image query-based search
<https://viame.github.io/VIAME/sections/search_and_rapid_model_generation.html>`__.

As Pipelines (Desktop and Web)
==============================

Click **Run Pipeline** in the top bar of the annotation viewer and open the
**Utilities** category. The text query pipelines are listed there as ``text query sam3
tracking``, ``text query sam3 no tracking``, ``text query sam3 gridded``, ``text query
ollama vlm tracking`` and ``text query ollama vlm no tracking``. Choosing one prompts
for the text query, then runs it on the whole dataset as a job. The SAM3 pipelines are
listed once the SAM3 add-on is installed, on the server for DIVE Web. What each one
needs, and how to word the query for it, is in `Writing a Text Query`_ below.

Two more SAM3 pipelines take a fixed list of animal classes instead of asking for a
query: **Detectors** → ``sam3 animals`` and **Trackers** → ``sam3 animals``. The
zero-shot detector is **Detectors** → ``huggingface zeroshot``, which looks for its
fixed class list. Additionally, the interactive segmentation service can be started with
the SAM3 configuration to enable point-click and text-based segmentation directly within
the annotation view.

Writing a Text Query
====================

These are the pipelines that take a text query, on DIVE Desktop and DIVE Web alike. Each
is found by clicking **Run Pipeline** in the top bar of the annotation viewer, opening
the **Utilities** category and choosing it by the name below. Each asks for the text
query when chosen, then runs on the whole dataset as a job:

.. list-table::
   :header-rows: 1

   * - In DIVE: **Run Pipeline** → **Utilities** →
     - What reads the query
     - Produces
     - Needs
   * - ``text query sam3 tracking``
     - SAM3's own text prompt, then SAM3's video tracker
     - Masks and tracks
     - SAM3 add-on, CUDA GPU
   * - ``text query sam3 no tracking``
     - Grounding DINO finds boxes on each frame, SAM3 outlines them
     - Masks, one frame at a time
     - SAM3 add-on, CUDA GPU
   * - ``text query sam3 gridded``
     - As above, on overlapping tiles of each frame, for small objects in large images
     - Masks, one frame at a time
     - SAM3 add-on, CUDA GPU
   * - ``text query ollama vlm tracking``
     - A vision-language model, Qwen3-VL 8B by default
     - Boxes, linked into tracks by the default tracker
     - Ollama with the model downloaded
   * - ``text query ollama vlm no tracking``
     - The same vision-language model
     - Boxes, one frame at a time
     - Ollama with the model downloaded

On DIVE Web, the SAM3 add-on must be installed on the server that runs the jobs, and the
VLM pipelines need an Ollama server that it can reach.

**SAM3 pipelines.** These match short names of things, not sentences:

- Write each kind of object as a noun or short noun phrase, such as ``fish``, ``sea
  turtle`` or ``red crab``. Spaces within a name are fine, and a describing word or two
  can narrow it down.
- Leave out verbs, counts, positions and negatives, such as ``fish swimming left``,
  ``two crabs`` or ``fish not near the rock``. They are not understood as instructions,
  and usually make results worse rather than better.
- Separate several kinds of object with commas: ``fish, crab, starfish``. Each becomes
  its own class. ``text query sam3 tracking`` searches for each name in a separate pass,
  so every extra name adds time.
- ``text query sam3 tracking`` labels each object with the name that found it, as typed.
  The other two label it with the words of the query that Grounding DINO matched, which
  can be part of a name, such as ``turtle`` for ``sea turtle``.
- When the dataset already has annotations, ``text query sam3 tracking`` uses them as
  starting points and treats the whole query as one name, labelling new objects with the
  first name in the list. To get one class per name, run a list on a dataset without
  annotations, or query one name at a time.
- ``text query sam3 tracking`` and ``text query sam3 no tracking`` replace the dataset's
  annotations with their results by default. Turn off **Replace existing annotations**
  to keep both. **Max new objects** caps the new objects per frame at 50, and the
  threshold settings, where a pipeline offers them, trade missed objects against false
  ones.

**VLM pipelines.** These send each frame to the model with the request *Locate every
instance of "your query" in the image*, so the query is read as written:

- A longer description can be given, with appearance, behaviour or surroundings, such as
  ``fish partly hidden behind coral`` or ``crab on the sand``. The model's reading of it
  is not guaranteed and is worth checking on a few frames first.
- Commas are not treated specially. To find several kinds at once, say so in the
  description, such as ``fish or crabs``. The model gives each box its own short label,
  falling back to the query when it gives none.
- Boxes are read in the coordinate format of Qwen-VL models. Another model can return
  boxes in the wrong place, so keep to a Qwen-VL model such as the default
  ``qwen3-vl:8b``.
- There is no confidence score or threshold, and there are no masks. See
  `Vision-Language Models`_ above.

**********************************
Text Queries from the Command Line
**********************************

This section runs the same text queries from a terminal, and describes each pipeline
file and its settings. The scripts in this folder, ``run_sam3_text_query`` and
``run_ollama_vlm_text_query``, run one of each on the images listed in
``input_list.txt``. After each pipeline file, the category and name it has in the DIVE
**Run Pipeline** menu are given in parentheses.

Running SAM3
============

First source your VIAME installation setup script, then run a pipeline with your desired
text query. For example, to run the tracker on a list of images:

.. code-block:: bash

   source /path/to/VIAME/install/setup_viame.sh
   viame run configs/pipelines/tracker_sam3_animals.pipe \
     -s input:video_filename=input_list.txt \
     -s tracker:refiner:sam3:text_query="fish"

For video files, replace the input file list with the video path as appropriate for the
pipeline being used. The ``text_query`` parameter accepts a comma-separated list of
object categories to detect (e.g., "fish, crab, starfish").

SAM3 Pipeline Files
-------------------

All of the pipelines below require the SAM3 add-on to be installed. They also require a
CUDA-capable GPU.

**Detection and Tracking Pipelines**

- **detector_sam3_animals.pipe** (DIVE: **Detectors** → ``sam3 animals``) -- Per-frame
  open-vocabulary detector. Uses Grounding DINO with SAM3 segmentation to detect objects
  matching a text query in each frame independently. Produces per-frame detections with
  polygon masks. Suitable for image sets or videos where frame-to-frame tracking is not
  needed.
- **tracker_sam3_animals.pipe** (DIVE: **Trackers** → ``sam3 animals``) --
  Open-vocabulary tracker with memory-attention. Detects objects matching a text query
  on the first frame (and periodically re-detects thereafter), then propagates
  detections across subsequent frames using memory-attention tracking. Produces
  multi-frame tracks with polygon masks.

**Text Query Utility Pipelines**

These pipelines are designed to be used as utility steps applied to existing detections
or launched from within the DIVE annotation interface.

- **utility_text_query_sam3_tracking.pipe** (DIVE: **Utilities** → ``text query sam3
  tracking``) -- Refines or creates tracks using a text query with cross-frame tracking.
  Applies the memory-attention tracker to propagate detections across frames.
- **utility_text_query_sam3_no_tracking.pipe** (DIVE: **Utilities** → ``text query sam3
  no tracking``) -- Per-frame text query detection using Grounding DINO and SAM3
  segmentation. Each frame is processed independently with no cross-frame tracking.
  Suitable for image sets or cases where frame-to-frame correspondence is not needed.
- **utility_text_query_sam3_gridded.pipe** (DIVE: **Utilities** → ``text query sam3
  gridded``) -- Text query detection with windowed/gridded processing for large images.
  Splits large images into overlapping chips to improve detection of small objects that
  might be missed at full resolution. Each frame is processed independently with no
  cross-frame tracking.

**Segmentation Utility Pipelines**

- **utility_add_segmentations_sam3.pipe** (DIVE: **Utilities** → ``add segmentations
  sam3``) -- Adds automatically generated segmentation masks to existing detections.
  Replaces any existing masks with new masks. Uses windowed processing for large images.
- **utility_track_selections_sam3.pipe** (DIVE: **Utilities** → ``track selections
  sam3``) -- Tracks user-selected detections forward in time using the video tracker and
  generates segmentation masks for each tracked frame. Useful for propagating a single
  annotation forward through a video sequence.

**Interactive Segmentation**

- **interactive_segmenter_sam3.conf** -- Configuration for the interactive segmentation
  service in DIVE. Enables both point-click and text-based segmentation within the
  annotation view.

**Training**

- **train_detector_sam3.conf** -- Configuration for fine-tuning on custom data using
  detection-level annotations with polygon masks. See `scene segmentation
  <https://viame.github.io/VIAME/sections/scene_segmentation.html>`__.

Running a Vision-Language Model
===============================

Two pipelines are provided, the same two that appear in DIVE under **Run Pipeline** →
**Utilities** as ``text query ollama vlm tracking`` and ``text query ollama vlm no
tracking``. With Ollama set up as described in `Setting up Ollama`_, run one from the
command line with:

.. code-block:: bash

   source /path/to/VIAME/install/setup_viame.sh
   viame run configs/pipelines/utility_text_query_ollama_vlm_tracking.pipe \
     -s input:video_filename=input_list.txt \
     -s detector:detector:ollama_vlm:text_query="fish"

.. list-table::
   :header-rows: 1

   * - Pipeline
     - Behaviour
   * - ``utility_text_query_ollama_vlm_tracking.pipe`` (DIVE: **Utilities** → ``text
       query ollama vlm tracking``)
     - Detects on every frame and links the detections into tracks with the default
       tracker
   * - ``utility_text_query_ollama_vlm_no_tracking.pipe`` (DIVE: **Utilities** → ``text
       query ollama vlm no tracking``)
     - Detects on every frame independently, adding to or replacing the annotations in
       ``detections.csv``

Settings
--------

.. list-table::
   :header-rows: 1

   * - Setting
     - Default
     - Purpose
   * - ``model``
     - ``qwen3-vl:8b``
     - Name of the Ollama model to query
   * - ``text_query``
     - ``object``
     - Description of what to find
   * - ``max_new_objects``
     - 50
     - Most detections kept per frame
   * - ``think``
     - false
     - Lets the model reason before answering, which is slower
   * - ``replace_existing``
     - true
     - In the pipeline without tracking, replaces existing annotations rather than
       adding to them

Running the Zero-Shot Detector
==============================

``detector_huggingface_zeroshot.pipe`` (DIVE: **Detectors** → ``huggingface zeroshot``)
runs the Grounding DINO detector. It is the quickest of the three to try, as it needs no
add-on and no separate server:

.. code-block:: bash

   viame run configs/pipelines/detector_huggingface_zeroshot.pipe \
     -s input:video_filename=input_list.txt

The class names are set in the pipeline file by the ``classes`` setting, which defaults
to ``[foreground object]``. The model is named by ``model_id`` and is downloaded the
first time the pipeline runs. See `object detection
<https://viame.github.io/VIAME/sections/object_detection.html>`__.


.. dive-crosslink

******************
DIVE Documentation
******************

* `DIVE query <https://viame.github.io/VIAME/sections/dive/Query.html#text-queries>`__ covers the Text Query button and panel, text searches across many datasets at once, and the text query pipelines
* `DIVE pipelines and training <https://viame.github.io/VIAME/sections/dive/Pipeline-Documentation.html>`__ lists the utility pipelines, including the text query ones


********************
Code and Build Flags
********************

Flags to enable when building VIAME from source for this example:

* ``VIAME_ENABLE_PYTHON``
* ``VIAME_ENABLE_PYTORCH``
* ``VIAME_ENABLE_PYTORCH-HUGGINGFACE``
* ``VIAME_ENABLE_PYTORCH-SAM3``
* ``VIAME_ENABLE_VXL``

Add-ons providing the pipelines or models used: ``sam3``.

Pipeline and configuration files:

* configs/pipelines/utility_text_query_ollama_vlm_tracking.pipe
* configs/add-ons/sam3/tracker_sam3_animals.pipe
* configs/add-ons/sam3/detector_sam3_animals.pipe
* configs/add-ons/sam3/utility_text_query_sam3_tracking.pipe
* configs/add-ons/sam3/utility_text_query_sam3_no_tracking.pipe
* configs/add-ons/sam3/utility_text_query_sam3_gridded.pipe
* configs/add-ons/sam3/utility_add_segmentations_sam3.pipe
* configs/add-ons/sam3/utility_track_selections_sam3.pipe
* configs/add-ons/sam3/interactive_segmenter_sam3.conf
* configs/add-ons/sam3/train_detector_sam3.conf
* configs/pipelines/utility_text_query_ollama_vlm_no_tracking.pipe
* configs/pipelines/detector_huggingface_zeroshot.pipe

Source code:

* plugins/core/bytetrack_tracker.py
* plugins/core/empty_detector.cxx
* plugins/core/interactive_vlm.py
* plugins/core/ollama_vlm.py
* plugins/core/refine_tracks_average_tot.cxx
* plugins/pytorch/huggingface_zeroshot_detector.py
* plugins/pytorch/sam3_refiner.py
* plugins/pytorch/sam3_text_query.py
* plugins/pytorch/sam3_tracker.py
