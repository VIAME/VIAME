
=======================
Object Tracker Training
=======================

********
Overview
********

This document corresponds to the `object tracker training`_ example folder within a
VIAME desktop installation. VIAME provides a unified training interface for multiple
tracking algorithms. All tracker trainers accept the same input format and are invoked
through the ``viame train`` command with either a training configuration file or the
``-tt`` (tracker type) shorthand.

.. _object tracker training: https://github.com/VIAME/VIAME/blob/main/examples/object_tracker_training

For details on the available tracking algorithms themselves, see the
`object tracking examples`_. For training the upstream detection models used by
multi-target trackers, see the `object detector training examples`_.

.. _object tracking examples: https://github.com/VIAME/VIAME/blob/main/examples/object_tracking
.. _object detector training examples: https://github.com/VIAME/VIAME/blob/main/examples/object_detector_training

**Where this can be done:**

- **DIVE Desktop** and **VIAME Web** (DIVE in a web browser): train on annotated tracks
  from the training page or dialog, as described next.
- **Command line:** ``viame train``, or one of the scripts in this folder.

*********************************
Training a Tracker in the DIVE UI
*********************************

.. image:: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Training-Page.jpg
   :width: 70%
   :align: center
   :alt: The DIVE Desktop training page
   :target: https://raw.githubusercontent.com/VIAME/VIAME/main/docs/manual/_static/images/DIVE-Training-Page.jpg

Trackers can be trained on your own track annotations from DIVE, the same way as
detectors:

1. Annotate tracks, the same object linked across frames, in one or more datasets, or
   import existing track annotations. See the `DIVE annotation quickstart
   <https://viame.github.io/VIAME/sections/dive/Annotation-QuickStart.html>`__.
2. On DIVE Desktop, open the **Training** tab. On DIVE Web, select the datasets in the
   data browser and click **Run Training**.
3. Name the model (**Output Name** on desktop, **New Model Name** on web) and pick a
   **Configuration File**. Tracker configurations start with ``train_tracker``.
   ``train_tracker_default`` is a good place to start: it picks a tracker to suit your
   data, as described in `Default Tracker Training <#default-tracker-training>`__.
4. On desktop, add datasets with the **+** button next to each one, or **Select all**. A
   labels file, a time limit and training on annotated frames only are optional.
5. Click **Train on (N) Datasets**. Training runs as a job, which you can follow on the
   **Jobs** tab; depending on the configuration and the amount of data it takes from
   minutes to days.
6. When it finishes, the new tracker is listed under **Trained** in the **Run Pipeline**
   menu, ready to run on new data.

To hold datasets out of training for validation or testing, set their **Split** in the
library (desktop) or data browser (web) before training; see `training splits
<https://viame.github.io/VIAME/sections/dive/Pipeline-Documentation.html#train-validation-and-test-splits>`__.

********************************
Training from the Command Line
********************************

.. note::
   The ``viame train`` tracker training option (``-tt``) is a new addition and is
   currently in **beta**. It may change in future releases.

On the command line, tracker training is launched via::

    viame train -i /path/to/training/data --tracker tracker_type --threshold 0.0

Or using a configuration file directly::

    viame train -i /path/to/training/data -c train_tracker_config.conf --threshold 0.0

After training completes, the resulting model or parameters are saved to the
``trained_model.zip`` pack.


***************************
Training Data Format
***************************

Training data for tracker training uses annotated tracks (not just per-frame
detections). The data should be organized in the following directory structure::

    [root_training_dir]/
        folder1/
            image001.png
            image002.png
            image003.png
            groundtruth.csv
        folder2/
            image001.png
            image002.png
            groundtruth.csv

Each ``groundtruth.csv`` file should contain track annotations in VIAME CSV format,
where each detection includes a track ID linking it to other detections of the same
object across frames. Unlike detector training, no ``labels.txt`` file is necessary --
all annotated tracks are used for training regardless of class.

Supported image formats: .jpg, .jpeg, .tif, .tiff, .png, .bmp.
Supported video formats: .mp4, .mpg, .mpeg, .avi, .wmv, .mov, .webm.


***********************
Available Trainers
***********************

VIAME includes trainers for three categories of tracking algorithms:

#. **Parameter-estimation trainers** -- estimate optimal Kalman filter and matching
   parameters from groundtruth tracks (no neural network training)
#. **Re-ID model trainers** -- train appearance-matching neural networks for
   identifying objects across frames
#. **Deep learning tracker trainers** -- train full tracking networks (SRNN, SiamMask)


ByteTrack
----------

ByteTrack training estimates optimal Kalman filter parameters from groundtruth tracks.
No neural network is trained -- instead, the trainer analyzes motion statistics to
estimate position uncertainty weights, velocity uncertainty weights, detection
thresholds, and the track buffer size.

- **No GPU required** -- pure statistical parameter estimation
- Estimates: position/velocity uncertainty, detection thresholds, track buffer
- Outputs ``bytetrack_params.json`` with tuned parameters

Training::

    viame train -i training_data --tracker bytetrack --threshold 0.0

OC-SORT
--------

OC-SORT extends ByteTrack with velocity direction consistency (VDC). The trainer
estimates all ByteTrack parameters plus an additional VDC weight based on direction
change statistics in the groundtruth tracks.

- **No GPU required** -- parameter estimation with direction analysis
- Better than ByteTrack when objects frequently change direction
- Outputs ``ocsort_params.json`` with tuned parameters

Training::

    viame train -i training_data --tracker ocsort --threshold 0.0

TreeLink
--------

TreeLink replaces the hand-set association cost with a learned one. The trainer
builds (track, detection) pairs from a detector's output over the training clips,
labels them with the groundtruth track ids, and fits a gradient-boosted tree
ensemble giving the probability that a pair is the same object. The tracker's
gates are then searched by tracking held-out clips.

- **No GPU required** -- needs scikit-learn to fit; the tracker runs on numpy alone
- Uses box geometry and motion only, no appearance
- Give it detector output over the same clips with ``computed_detections`` (one
  VIAME CSV per clip, named after it); without that it is fitted on groundtruth
  boxes and keeps default gates
- Outputs ``tree_link_model.npz`` and ``tree_link_params.json``

Training::

    viame train -i training_data --tracker tree_link --threshold 0.0 \
      -s tracker_trainer:tree_link:computed_detections=detector_output

DeepSORT
---------

DeepSORT training involves training a Re-ID (re-identification) neural network that
learns to extract appearance features for matching detections across frames. The
network learns to distinguish individual objects by their visual appearance, enabling
recovery after occlusion.

- **GPU required** -- trains a ResNet-18 or ResNet-50 Re-ID backbone
- Requires larger objects for good crop features (min ~2048 pixel area)
- Crop size: 128x64 (HxW), embedding dimension: 512
- Default: 50 epochs, batch size 32, learning rate 0.0003

Training::

    viame train -i training_data --tracker deepsort --threshold 0.0

BoT-SORT
---------

BoT-SORT combines Re-ID model training (like DeepSORT) with camera motion
compensation (CMC). The trainer learns appearance features and estimates tracking
parameters tuned for scenarios with camera motion.

- **GPU required** -- trains a Re-ID backbone
- Camera motion compensation for moving cameras (ROVs, drones, handheld)
- EMA-based feature aggregation for temporal smoothness

Training::

    viame train -i training_data --tracker botsort --threshold 0.0

SRNN (Structured RNN)
----------------------

The SRNN trainer runs a complex multi-stage training pipeline involving:

1. Data preparation from groundtruth tracks
2. Siamese network training for visual similarity features
3. Feature extraction using the trained Siamese model
4. Individual LSTM training for Appearance (A), Interaction (I), and Motion (M) models
5. Combined SRNN model training

This is the most data-intensive tracker trainer, requiring 100+ annotated tracks
with long track lengths and many concurrent objects. It is the best choice for
complex tracking scenarios with frequent occlusions, interacting targets, and
dense scenes.

- **GPU required** -- multi-stage deep learning pipeline
- Needs substantial data (100+ annotated tracks recommended)
- Training timeout: 1 week default

Training::

    viame train -i training_data --tracker srnn --threshold 0.0

SiamMask
---------

SiamMask training trains a Siamese network for visual object tracking. The trainer
learns to match object templates across frames, producing both bounding boxes and
segmentation masks. This trains the user-initialized tracker (not the multi-target
tracker).

- **GPU required** -- trains a Siamese tracking network
- Default: 20 epochs, automatic batch size based on GPU memory
- Crop size: 511px (standard for SiamMask architecture)
- Can fine-tune from a pre-trained seed model
- Training timeout: 2 weeks default

Training::

    viame train -i training_data --tracker siammask --threshold 0.0


****************************
Default Tracker Training
****************************

``train_tracker_default.conf`` trains ByteTrack unless the groundtruth clearly
calls for frame registration. It measures how groundtruth boxes carry from one
state to the next, three ways:

- **iou**: the previous box as-is
- **motion**: the previous box moved by its constant-velocity prediction
- **registration**: the previous box moved by a camera transform (affine, or
  the median shift with few tracks) fit to the *other* tracks in that frame pair

The first that links at least 90% of box pairs at IoU 0.3 sets the regime, and
registration must also beat the constant-velocity prediction by 0.2. Then:

- targets that still move after registration train **BoT-SORT** with camera
  motion compensation (no Re-ID model, 10+ tracks, needs the PyTorch plugins)
- targets that stay put (under a quarter of a box size) train **homog_iou**, a
  pure registration IoU tracker for high-resolution, low-frame-rate imagery of
  fixed ground targets
- everything else trains ByteTrack, which is also the fallback if the chosen
  trainer fails

Objects that all swim or fly the same way look like camera motion to this
test, since it only sees the boxes. Registration also needs textured imagery;
open water will not register even when the groundtruth says it should.

Training::

    viame train -i training_data -c train_tracker_default.conf --threshold 0.0

The measurements and the chosen regime are written to
``tracking_data_statistics.json``.


******************************
Command Line Example Scripts
******************************

Training Scripts
-----------------

``train_bytetrack.sh`` / ``.bat``
    Train ByteTrack Kalman filter parameters from groundtruth tracks.

``train_ocsort.sh`` / ``.bat``
    Train OC-SORT parameters (ByteTrack + velocity direction consistency).

``train_tree_link.sh`` / ``.bat``
    Train the TreeLink link scorer and gates.

``train_deepsort.sh`` / ``.bat``
    Train a DeepSORT Re-ID appearance model.

``train_botsort.sh`` / ``.bat``
    Train a BoT-SORT Re-ID model with camera motion compensation.

``train_srnn.sh`` / ``.bat``
    Train the SRNN multi-stage tracking model.

``train_siammask.sh`` / ``.bat``
    Train a SiamMask visual tracking network.

``train_default.sh`` / ``.bat``
    Train ByteTrack, or a registration tracker when the data needs one.

``train_st_tracker_viame_csv.sh`` / ``.bat``
    Legacy SiamMask training script (calls trainer directly).


******************************
Improving Tracking Results
******************************

**1. Improve the detector first.** A multi-target tracker can only link the
detections it is given, so missed and false detections are the usual cause of
broken or spurious tracks. See `improving model scores <https://viame.github.io/VIAME/sections/object_detection.html#improving-model-scores>`__ in the object
detection documentation; as there, the most frequent fix is training data from a
larger variety of sequences.

**2. More varied track annotations.** Tracker parameters are fit to how objects move
between frames. Annotate tracks in sequences with different object speeds, densities,
camera motion and frame rates, not many tracks from one sequence.

**3. Species classification from tracks.** The tracking pipelines average the
category scores of the detections along each track (the ``track_classifier``
process, ``average_tot`` refiner), so a track is labelled from all of its frames
and not from its worst one. This often improves species classification more than
any change to the detector. It works with every approach in the detection
documentation, including a one-class detector followed by a classifier and a
fusion model.

Other things worth checking:

- **Complete, consistent tracks.** Annotate each object on every frame it is
  visible, with one track id from start to end. Tracks cut in two, or boxes missing
  on some frames, teach the tracker that objects vanish.
- **Frame rate.** Train and run at the same frame rate. Objects move further
  between frames when frames are skipped, and the learned motion limits no longer
  fit.
- **Detection threshold.** Trackers use low-score detections to keep a track
  through hard frames, so do not threshold the detector output before tracking.
  Threshold on the track score afterwards.
- **Moving cameras.** If the default training reports a registration regime, or
  tracks break whenever the camera moves, use a tracker with camera motion
  compensation (BoT-SORT).
- **Crowded scenes.** Where objects cross and occlude each other often, an
  appearance model (DeepSORT, BoT-SORT with Re-ID) reduces identity switches.
- **Scoring.** Detection scores do not show identity switches or fragmented tracks.
  Use the track metrics in `scoring and evaluation <https://viame.github.io/VIAME/sections/scoring_and_evaluation.html>`__ on held-out
  sequences.


.. dive-crosslink

******************
DIVE Documentation
******************

* `DIVE pipelines and training <https://viame.github.io/VIAME/sections/dive/Pipeline-Documentation.html>`__ covers launching training from the interface
* `DIVE annotation quickstart <https://viame.github.io/VIAME/sections/dive/Annotation-QuickStart.html>`__ covers creating the track annotations used for training


********************
Code and Build Flags
********************

Flags to enable when building VIAME from source for this example:

* ``VIAME_ENABLE_OPENCV``
* ``VIAME_ENABLE_PYTHON``
* ``VIAME_ENABLE_PYTORCH``
* ``VIAME_ENABLE_VXL``

Command line tools:

* tools/train.cxx -- ``viame train``

Pipeline and configuration files:

* configs/pipelines/train_tracker_default.conf

Source code:

* plugins/core/adaptive_detector_trainer.cxx
* plugins/core/adaptive_tracker_trainer.cxx
* plugins/core/auto_detect_transform.cxx
* plugins/core/bytetrack_trainer.py
* plugins/core/homog_iou_trainer.py
* plugins/core/tree_link_trainer.py
* plugins/opencv/warp_image_ocv.cxx
* plugins/pytorch/botsort_trainer.py
