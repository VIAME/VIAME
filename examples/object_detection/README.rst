
================
Object Detection
================

********
Overview
********

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/skate_detection.jpg
   :width: 40%
   :align: center
   :target: https://github.com/VIAME/VIAME/tree/main/examples/object_detection

|

This document corresponds to the `object detection`_ example folder within a VIAME desktop
installation. Object detection identifies and localizes objects of interest within images
or video frames, producing bounding box detections with associated class labels and
confidence scores.

.. _object detection: https://github.com/VIAME/VIAME/blob/main/examples/object_detection

VIAME includes a variety of detection algorithms spanning classical computer vision,
traditional machine learning, and modern deep learning approaches. Most detectors are
trainable from user-provided annotations -- see the `object detector training examples`_
for details on training custom models.

.. _object detector training examples: https://github.com/VIAME/VIAME/blob/main/examples/object_detector_training

Detection pipelines can be run from the command line using the ``viame`` tool, or from
one of the user interfaces within VIAME (e.g. DIVE, VIEW, SEAL). In the **DIVE**
interface, pipelines are organized into menu groups based on the first word of the
pipeline file name. Detection pipelines appear in the **Detectors** category of the
**Run Pipeline** menu (e.g. **Detectors** → ``generic proposals`` for
``detector_generic_proposals.pipe``). In the **VIEW**
interface, all pipelines are available in the pipelines dropdown.

VIAME detectors fall into three broad categories:

#. **Deep learning detectors** -- learned models trained on annotated data (GPU recommended)
#. **Classical ML detectors** -- SVM classifiers applied over proposal regions or features
#. **Motion / heuristic detectors** -- detect objects via motion, shape, or other cues (no training)


**Where this can be done:**

- **DIVE Desktop** and **VIAME Web** (DIVE in a web browser): run any detector from the
  **Run Pipeline** menu, as described next.
- **Command line:** run a detection pipeline with ``viame run``, or one of the scripts in
  this folder.
- **Programming APIs:** run a detection pipeline from Python through the `Python interface
  <https://viame.github.io/VIAME/sections/python_interface.html>`__, or call a detector
  directly from C++ or Python as shown in `using algorithms in code
  <https://viame.github.io/VIAME/sections/using_algorithms_in_code.html>`__.

********************************
Detecting Objects in the DIVE UI
********************************

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Run-Pipeline-Detector.jpg
   :width: 70%
   :align: center
   :alt: The DIVE Run Pipeline menu with the Detectors category open
   :target: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Run-Pipeline-Detector.jpg

The quickest way to run a detector is from DIVE, with no command line:

1. Open or import your images or video in DIVE.
2. Click **Run Pipeline** in the top bar and open the **Detectors** category.
3. Pick a detector. Names come from the pipeline file names, so
   ``detector_generic_proposals.pipe`` is listed as ``generic proposals``. Detectors
   from installed add-ons, such as the default fish detectors, appear once the add-on is installed, either from the **Add-Ons** tab of DIVE Desktop or as
   described on the `VIAME Add-Ons wiki <https://github.com/VIAME/VIAME/wiki/Installing-Add-Ons>`__, and models you train yourself
   are under **Trained**.
4. The detector runs as a job, which you can follow on the **Jobs** tab. When it
   finishes, its detections become the dataset's annotations, ready to review, correct
   and export.

Pipelines with a gear icon have settings you can change before running. The table below
helps choose a detector; the sections after it describe each one, and `Running Detectors
from the Command Line <#running-detectors-from-the-command-line>`__ covers the scripts
in this folder.

***************************
Choosing a Detection Method
***************************

+------------------------------+---------------------------------------------------------------------------------------------------------+
| Scenario                     | Recommended Approach                                                                                    |
+==============================+=========================================================================================================+
| No training data available   | `Video search`_ or `text queries`_ first, to build initial annotations                                  |
+------------------------------+---------------------------------------------------------------------------------------------------------+
| Very small dataset (50--200) | SVM classifier or adaptive trainer                                                                      |
+------------------------------+---------------------------------------------------------------------------------------------------------+
| Medium dataset (200--500)    | MIT-YOLO v9                                                                                             |
+------------------------------+---------------------------------------------------------------------------------------------------------+
| Large dataset (500+)         | RF-DETR                                                                                                 |
+------------------------------+---------------------------------------------------------------------------------------------------------+
| Unsure what to use           | The default training configuration, ``train_detector_default``, which picks a detector to suit the data |
+------------------------------+---------------------------------------------------------------------------------------------------------+

.. _Video search: https://viame.github.io/VIAME/sections/search_and_rapid_model_generation.html
.. _text queries: https://viame.github.io/VIAME/sections/text_query_and_vlm.html


***********************
Deep Learning Detectors
***********************

Deep learning detectors are the most common choice for production use. They learn to
recognize objects from annotated training data and typically require a GPU for both
training and inference. VIAME supports several deep learning detection frameworks.
For details on training these detectors, see the `object detector training examples`_.

Netharn Cascade Faster R-CNN (CFRNN)
-------------------------------------

The Netharn CFRNN detector uses a Cascade Faster R-CNN architecture with a ResNeXt-101 backbone, providing strong
accuracy across a wide range of object types and sizes. It is the most commonly used
detector in production VIAME deployments including fish detection, scallop detection,
and marine mammal surveys.

Key properties:

- Two-stage detector with cascade refinement for improved localization
- ResNeXt-101 backbone pretrained on ImageNet
- Input resolution: 640x640 (configurable)
- Automatic windowed/tiled inference for high-resolution imagery
- Supports continuing training from a previously trained checkpoint
- Handles mixed aspect ratios and high class imbalance well
- Best with 500+ annotations per class
- GPU required (PyTorch)

A grid/tiling variant is also available (Netharn CFRNN Grid) that is optimized for
small objects in dense scenes (20+ objects per frame). The tiled approach processes
overlapping image chips to better detect small targets.

RF-DETR (Real-Time Foundation DETR)
------------------------------------

RF-DETR is a transformer-based detector that uses a DETR (DEtection TRansformer)
architecture with a DINOv2 backbone. Its transformer attention mechanism makes it
particularly effective in dense scenes with frequent occlusion, where objects overlap
and partially obscure one another.

Key properties:

- Transformer-based end-to-end detector (no anchors or NMS needed during training)
- Three model sizes: nano (384px), base (560px), large (728px)
- EMA (Exponential Moving Average) for training stability
- Excels in dense scenes with overlapping objects and multi-scale variation
- Good choice for medium-to-large objects with sufficient training data (400+)
- GPU required (PyTorch)

MIT-YOLO (v9)
--------------

MIT-YOLO is a modern YOLO variant based on the YOLOv9-c architecture. It is a
single-stage detector optimized for speed and accuracy, making it a good choice
when fast inference is important or training data is moderate.

Key properties:

- Single-stage detector with fast inference
- YOLOv9-c architecture at 640x640 resolution
- Handles multi-scale variation well
- Well suited for real-time or near-real-time detection
- Moderate data requirements (200+ annotations per class recommended)
- GPU required (PyTorch)

Darknet YOLO
-------------

Darknet YOLO is a mature YOLO implementation supporting YOLOv4 and YOLOv7 variants
at various resolutions. It is widely used and well-tested in production VIAME
deployments, including arctic seal detection from aerial imagery.

Key properties:

- Multiple architecture variants: YOLOv4-CSP (small/medium), YOLOv7 (small)
- Configurable input resolution (512--832px)
- Supports windowed/tiled inference for high-resolution imagery
- Requires the Darknet YOLO add-on
- GPU required

MMDetection Cascade R-CNN
--------------------------

MMDetection provides access to the OpenMMLab detection framework, primarily used for
Cascade R-CNN with various backbones. It supports distributed training and advanced
features like EQLv2 loss for handling imbalanced class distributions.

Key properties:

- Cascade R-CNN architecture via OpenMMLab framework
- Supports multiple backbones including ConvNeXt
- Input resolution: up to 1333px
- Distributed training support (multi-GPU, Slurm, MPI)
- GPU required (PyTorch)

Detectron2 Faster R-CNN
------------------------

The Detectron2 Faster R-CNN detector uses Facebook's Detectron2 framework with a
ResNet-50 + FPN backbone.

Key properties:

- Two-stage Faster R-CNN with Feature Pyramid Network
- ResNet-50 backbone pretrained on COCO
- Input resolution: 800px (configurable)
- GPU required (PyTorch)

LitDet (Faster R-CNN, SSD, and Others)
----------------------------------------

LitDet provides PyTorch Lightning-based implementations of several detection
architectures with a focus on ease of use and reproducibility. The Faster R-CNN
variant works well for large objects and tall aspect ratios in sparse scenes.

Key properties:

- **Faster R-CNN**: ResNet-50 + FPN backbone at 640px -- best for large or tall objects
- **SSD**: VGG-16 backbone at 300px -- lightweight and fast
- Additional architectures: SSDLite, RetinaNet, FCOS
- Fine-tuning from COCO pretrained weights
- TensorBoard logging enabled by default
- GPU required (PyTorch)

Netharn Mask R-CNN
-------------------

Mask R-CNN extends Faster R-CNN with an additional branch for predicting segmentation
masks alongside bounding boxes. Use this when both detection boxes and pixel-level
masks are needed. Used in marine mammal surveys for precise animal outlines.

Key properties:

- Produces both bounding boxes and instance segmentation masks
- ResNet-50 backbone at 720px or 1280px
- Useful for training data that includes polygon annotations
- GPU required (PyTorch)


*****************************
Zero-Shot / Foundation Models
*****************************

These detectors use large pretrained vision models and can detect objects without
any task-specific training data.

HuggingFace Zero-Shot Detector
-------------------------------

The HuggingFace zero-shot detector uses a pretrained Grounding DINO model to detect
objects from text descriptions without any task-specific training data.

Key properties:

- **No training required** -- detects objects by text query
- Based on Grounding DINO (IDEA-Research/grounding-dino-tiny)
- Multi-scale detection with NMS post-processing
- Useful for quick exploration or bootstrapping annotations before training
- GPU recommended

MaskCut (Unsupervised Object Discovery)
-----------------------------------------

MaskCut uses DINO ViT (Vision Transformer) features to discover and segment objects
in images without any training or text prompts. It generates object masks through
an unsupervised spectral clustering approach.

Key properties:

- **No training or prompts required** -- fully unsupervised
- Uses DINOv2 backbone features (small or base)
- CRF post-processing for refined mask boundaries
- Useful for exploring what objects exist in unlabeled data
- GPU recommended


*************************
Novelty-Aware Detectors
*************************

These detectors extend standard detection with the ability to flag novel or
out-of-distribution objects that were not seen during training.

ReMax DINO Detector
--------------------

Combines a DINO (DEtection with Implicit Orientation) detector with ReMax novelty
scoring. Detects known object classes while also assigning a novelty probability
to each detection, flagging objects that may be from unseen categories.

Key properties:

- Open-set detection: identifies both known and unknown object classes
- DINO backbone with Swin Transformer
- Useful for survey work where unexpected species may appear
- Requires the learn add-on
- GPU required (PyTorch)

ReMax ConvNeXt Detector
------------------------

Similar to ReMax DINO but uses a ConvNeXt backbone via MMDetection. Also provides
novelty scoring alongside standard detection.

Key properties:

- Open-set detection with ConvNeXt modern CNN backbone
- MMDetection Cascade R-CNN architecture
- Requires the learn add-on
- GPU required (PyTorch)


**************************
Classical ML Detectors
**************************

SVM Classifier
---------------

The SVM (Support Vector Machine) classifier operates over detection proposals or
features extracted by another detector. It classifies proposal regions into object
categories using learned SVM models.

Key properties:

- Classical machine learning approach -- fast training and inference
- Can operate over fish-specific or generic object proposals
- Low data requirements (50+ annotations per class can be sufficient)
- No GPU required -- runs entirely on CPU
- Good as a quick baseline or for rapid prototyping
- Requires ``.svm`` model files in a ``trained_model`` directory


**********************************
Motion / Heuristic Detectors
**********************************

GMM Motion Detector
--------------------

The GMM (Gaussian Mixture Model) motion detector identifies moving objects by building
a statistical background model and detecting foreground regions that deviate from it.

Key properties:

- No training required -- unsupervised background subtraction
- Best for stationary camera scenarios with moving objects
- No GPU required
- Not suitable for static objects or moving cameras

Canny Edge Detector
---------------------

Detects circular and elliptical objects using Canny edge detection followed by contour
linking and circle fitting. Configurable edge thresholds and contour size filters.

Key properties:

- Detects circular/elliptical shapes via edge contours
- Configurable edge thresholds and size filtering
- No training required, no GPU required

Difference of Gaussians (DoG) Detector
----------------------------------------

Scale-space blob detector using a Gaussian pyramid with Difference of Gaussians.
Detects dark and bright blobs within specified size ranges using sub-pixel extrema
detection.

Key properties:

- Detects blob-like objects across multiple scales
- Configurable for dark blobs, bright blobs, or both
- No training required, no GPU required

Simple Hough Detector
----------------------

The Hough circle detector uses the OpenCV Hough Circle Transform to detect circular
objects in images. Primarily useful as a simple demonstration or for specialized
applications with circular targets.


*****************************************
Running Detectors from the Command Line
*****************************************

Each example script sources the VIAME setup script to configure paths, then runs a
detection pipeline via the ``viame`` tool. Pipelines read images from an input list
file and write detections to ``computed_detections.csv`` in VIAME CSV format.

Example CLI scripts in this folder include:

* ``run_generic_proposals`` -- run the generic object proposal detector
* ``run_fish_without_motion`` -- run the default fish detector (requires the default-fish add-on)
* ``run_gmm_motion`` -- run the GMM motion detector on video
* ``run_huggingface_zeroshot`` -- run the zero-shot detector (no training needed)

To run an example on Linux::

    ./run_generic_proposals.sh

Or on Windows::

    run_generic_proposals.bat

Detections are written to ``computed_detections.csv`` in the current directory. The
input images are specified in a text file (one image path per line), which can be
modified to point to your own imagery.

Detection parameters can be overridden from the command line using the ``-s`` flag::

    viame configs/pipelines/detector_generic_proposals.pipe \
          -s input:video_filename=my_images.txt


***************************
Domain-Specific Detectors
***************************

Several VIAME add-on packages include pretrained detectors for specific domains.
A full list of available add-ons is maintained on the `Model Zoo and Add-Ons`_ wiki page.

.. _Model Zoo and Add-Ons: https://github.com/VIAME/VIAME/wiki/Model-Zoo-and-Add-Ons

Example add-ons include:

- **Arctic Seals** -- YOLO models for seal detection in arctic regions
- **Sea Lion Models** -- aerial detection of sea lions and fur seals
- **HabCam Models** -- detectors for scallops, skates, and flatfish on the sea floor
- **EM Tuna Detectors** -- tuna detection from fishing vessel camera monitoring data
- **Community Fish Detection Models** -- fish detection models trained on aggregated datasets from multiple projects
- **MOUSS Deep 7 Bottomfish Models** -- Hawaiian deep-water fish detection and classification
- **SEFSC 100-200 Class Fish Models** -- detection and classification of ~140 fish species
- **SAM2/SAM3 Segmentation Models** -- automatic and text-based segmentation
- **ConvNext Low-Shot Models** -- training configurations designed for limited training data
- **Additional Darknet YOLO Architectures** -- extra YOLO framework options for training

These add-ons can be installed via the VIAME add-on manager. Once installed, their
detection pipelines become available both on the command line and in the GUI.


**********************
Improving Model Scores
**********************

When a trained detector does not score well enough, these are the things to try.
Which of them helps most depends on the problem, so they are not listed in any
order of importance. Measure each change on annotated sequences that were not used for training, as described in `scoring and
evaluation <https://viame.github.io/VIAME/sections/scoring_and_evaluation.html>`__.

**1. More varied training data.** By far the most frequent cause of poor detection
performance is training data drawn from too few sequences. Annotating more frames of
the same video adds little; annotating a larger variety of sequences adds a lot.
Aim to cover the different backgrounds, object orientations and distances, and
conditions (lighting, water clarity, depth, season, camera and platform) the model
will meet in use.

**2. Consolidate categories with few annotations.** Categories with only a small
number of annotations are learned poorly and can also pull down the scores of the
categories they are confused with. One option is to consolidate several categories
into one (for example, rare species into their genus or a group), which is done in
the labels file without editing the annotations: see `labels files
<https://viame.github.io/VIAME/sections/object_detector_training.html#labels-files>`__.

**3. A one-class detector followed by a classifier.** Instead of one detector that
both finds and names objects, train a detector with a single category for all fish
(or all objects of interest), then a separate classifier that re-labels each of its
detections. The detector then learns from every annotation, whichever category it
has, and the classifier only has to tell categories apart on image chips. The
one-class detector is trained by listing every category as a synonym of one name in
the labels file. The classifier is trained with ``train_reclassifier_default.conf``
and appears in pipeline files as a ``refine_detections`` process (the *refiner*)
placed after the detector.

**4. A fusion model.** The approaches above can be combined: a per-category
detector, a one-class detector and a reclassifier, with their outputs merged into
one set of detections. The ``gfit`` add-on pipelines are built this way. The
settings for merging the detectors are learned from annotated data with the
``viame ensemble`` tool: see `detector ensembles and fusion <https://viame.github.io/VIAME/sections/detector_ensembles.html>`__.

**5. Tracking, for video.** A tracker links the detections of one object across
frames, and the category scores can then be averaged along each track. One blurred
or badly posed frame then no longer decides the species. The default tracking
pipelines already do this. See the `object tracker training <https://viame.github.io/VIAME/sections/object_tracker_training.html#improving-tracking-results>`__.

Other things worth checking:

- **Complete annotation.** On every frame used for training, annotate every object
  of the trained categories. An object left unannotated is taught to the model as
  background.
- **Frames without objects.** Include some frames of empty background, particularly
  of backgrounds the detector raises false alarms on.
- **Consistent labels.** If annotators disagree on where a box ends or on which
  category a difficult object is, the model cannot do better than they do.
- **Object size.** Objects only a few pixels across after the image is resized to
  the network input are lost. Use a higher-resolution configuration or a tiling
  (windowed) one for small objects in large images.
- **Motion.** For video from a fixed or slowly moving camera, the motion detector
  configurations help with objects that are hard to see in one frame.
- **Score threshold.** Detections are written with low scores included. Pick the
  threshold used for counting from the precision-recall curve on held-out data, per
  category if needed.
- **Starting weights.** Fine-tuning from a model trained on similar imagery usually
  beats starting from generic weights when annotations are limited.

After all of the above, the remaining errors are sometimes a limitation of the
models themselves. Detection models are not perfect: small, blurred, heavily
occluded or camouflaged objects, and categories that differ only in fine detail,
can stay difficult however much data is added. This is true of the field as a
whole, not only of VIAME: the models here come from the broader open source
computer vision community, where detection methods are still improving year to
year. As newer ones are released they are added to VIAME, so it is worth
retraining on the same annotations when a new release adds model configurations.


.. dive-crosslink

******************
DIVE Documentation
******************

Detection pipelines are grouped in the DIVE menus by the first word of the pipeline file
name, and the canned detectors available on web and desktop are listed in `DIVE pipelines
and training`_. Detector output lands as editable annotations; see the `DIVE annotation
quickstart`_ for correcting it and `DIVE scoring`_ for comparing a detector against
ground truth.

.. _DIVE pipelines and training: https://viame.github.io/VIAME/sections/dive/Pipeline-Documentation.html
.. _DIVE annotation quickstart: https://viame.github.io/VIAME/sections/dive/Annotation-QuickStart.html
.. _DIVE scoring: https://viame.github.io/VIAME/sections/dive/Scoring.html


********************
Code and Build Flags
********************

Flags to enable when building VIAME from source for this example:

* ``VIAME_ENABLE_ONNX``
* ``VIAME_ENABLE_OPENCV``
* ``VIAME_ENABLE_PYTHON``
* ``VIAME_ENABLE_PYTORCH``
* ``VIAME_ENABLE_PYTORCH-HUGGINGFACE``
* ``VIAME_ENABLE_PYTORCH-RF-DETR``
* ``VIAME_ENABLE_VXL``

Add-ons providing the pipelines or models used: ``default-fish``, ``generic``.

Pipeline and configuration files:

* configs/add-ons/default-fish/detector_default_fish_no_motion.pipe
* configs/add-ons/generic/detector_generic_proposals.pipe
* configs/pipelines/detector_gmm_motion.pipe
* configs/pipelines/detector_huggingface_zeroshot.pipe

Source code:

* plugins/core/refine_detections_nms.cxx
* plugins/core/windowed_detector.cxx
* plugins/onnx/onnx_detector.py
* plugins/opencv/windowed_detector.cxx
* plugins/pytorch/huggingface_zeroshot_detector.py
* plugins/pytorch/rf_detr_detector.py
