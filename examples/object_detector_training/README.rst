
=================
Detector Training
=================

********
Overview
********

This document corresponds to the `object detector training`_ example folder within a
VIAME desktop installation. VIAME provides a unified training interface for multiple
object detection frameworks. All trainers accept the same input format and are invoked
through the ``viame train`` command with a training configuration file.

.. _object detector training: https://github.com/VIAME/VIAME/blob/main/examples/object_detector_training

For details on the available detection algorithms themselves, see the
`object detection examples`_.

.. _object detection examples: https://github.com/VIAME/VIAME/blob/main/examples/object_detection

In the **DIVE** interface, training can be launched from the training menu by selecting
a configuration. On the command line, training is launched via::

    viame train -i /path/to/training/data -c train_config.conf --threshold 0.0

After training completes, the resulting model is saved as a ``trained_model.zip``
pack holding the generated pipeline, model files, a model card and any evaluation
results. The trained model can then be run using ``run_trained_model`` scripts or
loaded in DIVE.


***************************
Training Data Format
***************************

Training data should be organized in the following directory structure::

    [root_training_dir]/
        labels.txt
        folder1/
            image001.png
            image002.png
            image003.png
            groundtruth.csv
        folder2/
            image001.png
            image002.png
            groundtruth.csv

Groundtruth annotations can be in any supported format (e.g. viame_csv, kw18, habcam).
The ``labels.txt`` file contains a list of output categories (one per line) for the
trained model.

Alternatively, training data can be specified explicitly using the ``--input-list``,
``--input-truth``, and ``--labels`` flags::

    viame train --input-list images.txt --input-truth annotations.csv \
                --labels labels.txt -c train_config.conf --threshold 0.0

Supported image formats include: .jpg, .jpeg, .tif, .tiff, .png, .sgi, .bmp, .pgm.
Supported video formats include: .mp4, .mpg, .mpeg, .avi, .wmv, .mov, .webm, .ogg.


************
Labels Files
************

The label file controls which categories are trained, allows synonyms for the
same category, and supports class hierarchies. ``viame train --labels FILE``
accepts ``.txt``, ``.csv``, and ``.json`` files. Without ``--labels``, training
looks for ``labels.txt``, ``labels.csv``, then ``labels.json`` in the input
directory, using the first file found.

**TXT synonyms and spaces:** Multiple names on the same line are treated as the
same output class. The first name becomes the output label. Put names containing
spaces in double or single quotes::

    "sport glove" "athletic glove"
    glove

This trains two output classes: ``sport glove`` (also matching ``athletic glove``
annotations) and ``glove``. Unquoted spaces still separate synonyms, so
``sport glove`` without quotes means the category ``sport`` with synonym ``glove``.
Annotation names themselves need no changes. ``#`` starts a comment outside quotes.
Inside quotes, escape a quote with a backslash or double it.

**Filtering:** Categories and synonyms omitted from the label file are excluded
from training. If no label file is supplied or discovered, training can use all
unique labels from the groundtruth.

**Hierarchies:** Parent-child relationships are separate from synonyms. A synonym
maps annotations onto the canonical output class; a parent remains a distinct
class, with its relationship available to trainers supporting hierarchical
classification. Parents may be declared after their children::

    "sport glove" "athletic glove" :parent="sport equipment"
    glove
    "sport equipment" gear

More than one ``:parent=`` field may be specified for a category.

**CSV:** Use one row per category, with the canonical name in the first field,
followed by synonyms and optional ``:parent=`` fields. There is no header row.
Spaces inside fields do not split names. The equivalent CSV file is::

    sport glove,athletic glove,:parent=sport equipment
    glove
    sport equipment,gear

Use CSV double quotes around fields containing commas or quotes; double an
embedded quote. Leading and trailing whitespace outside quoted fields is ignored.

**JSON:** Use a ``categories`` array with ``name`` and optional ``synonyms``,
``id``, and hierarchy fields. This follows DIVE's COCO hierarchy convention:
``supercategory`` names a parent, while ``parents`` supports multiple parents
when no nonempty ``supercategory`` is supplied::

    {
      "categories": [
        {
          "name": "sport glove",
          "synonyms": ["athletic glove"],
          "supercategory": "sport equipment"
        },
        {"name": "glove"},
        {"name": "sport equipment", "synonyms": ["gear"]}
      ]
    }

DIVE's ``typeHierarchy`` child-to-parent mapping can also supply the hierarchy
(with or without a ``categories`` array)::

    {
      "categories": [
        {"name": "sport glove", "synonyms": ["athletic glove"]},
        "glove",
        {"name": "sport equipment", "synonyms": ["gear"]}
      ],
      "typeHierarchy": {"sport glove": "sport equipment"}
    }

The ``synonyms`` array adds training aliases to the DIVE-compatible category
records. JSON also accepts a bare category array, including a simple list such as
``["sport glove", "glove"]``. Explicit integer IDs determine category ordering;
otherwise categories receive IDs in file order. Hierarchy-only nodes referenced
by JSON are added after the listed categories, as DIVE permits parents without
category records. Duplicate category/synonym names and cyclic hierarchies are
rejected.


************************
Monitoring Training Runs
************************

Long training runs can report their progress by email. Adding ``--monitor-email``
to ``viame train`` starts a background monitor next to the run::

    viame train -i training_data -c train_detector_default.conf --threshold 0.0 \
        --monitor-email you@example.com

The monitor sends a test message when it starts, then reports on detected errors
or deadlocks, training stage changes, validation statistics every few epochs, a
periodic heartbeat during long stages, and finally whether the run finished
normally, ended with an error, or stopped unexpectedly. A copy of the training
output is written to ``train.log`` in the output directory (``trained_model``
by default), alongside a ``monitor_status.log`` trail of every check.

Mail is sent through an SMTP server given by ``--monitor-smtp host[:port]`` (with
``--monitor-smtp-user`` and the ``VIAME_SMTP_PASSWORD`` environment variable when
the server needs a login), or through a local ``sendmail`` on Linux when no server
is configured. The server, user and sender address can also be set once through
the ``VIAME_SMTP_SERVER``, ``VIAME_SMTP_USER`` and ``VIAME_SMTP_FROM`` environment
variables, which is how the DIVE desktop and web training dialogs deliver mail
when an address is entered there. With neither an SMTP server nor ``sendmail``
available, the reports are still written to the status trail. ``--monitor-poll``
changes how often the run is checked (every 20 minutes by default).

The same monitor can follow a run that was started some other way, for example
a slurm job or a run under ``nohup``, using the ``viame monitor`` tool directly::

    viame monitor start -o trained_model -l train.log --job-id 12345 \
        --email you@example.com
    viame monitor start -o trained_model -l train.log --pid 4242 \
        --email you@example.com --smtp-server smtp.example.com:587
    viame monitor status trained_model
    viame monitor stop trained_model

The run is considered alive while its slurm job is queued, its process exists,
or, when neither is given, its log keeps changing (``--stale-minutes``). RF-DETR
runs are recognised by the ``metrics.csv`` they write and report validation mAP,
precision and recall; other trainers report the current stage and latest epoch
line parsed from the log. Run ``viame monitor start --help`` for the full list of
options, including the report interval and the pattern that marks a finished run.


***********************
Available Trainers
***********************

The table below summarizes the available detector training frameworks. Choose based
on your data size, object characteristics, and compute resources.

+--------------------+----------+----------+----------+---------------------------------------------+
| Framework          | Min Data | GPU Req. | Speed    | Best For                                    |
+====================+==========+==========+==========+=============================================+
| Netharn CFRNN      | 500+     | Yes      | Moderate | General purpose (default), mixed objects    |
+--------------------+----------+----------+----------+---------------------------------------------+
| Netharn CFRNN Grid | 300+     | Yes      | Moderate | Small objects, dense scenes (20+ obj/frame) |
+--------------------+----------+----------+----------+---------------------------------------------+
| RF-DETR            | 400+     | Yes      | Moderate | Dense scenes with occlusion, multi-scale    |
+--------------------+----------+----------+----------+---------------------------------------------+
| MIT-YOLO v9        | 200+     | Yes      | Fast     | Multi-scale objects, real-time inference    |
+--------------------+----------+----------+----------+---------------------------------------------+
| Darknet YOLO       | 200+     | Yes      | Fast     | Production, well-tested                     |
+--------------------+----------+----------+----------+---------------------------------------------+
| Detectron2 FRCNN   | 300+     | Yes      | Moderate | General purpose                             |
+--------------------+----------+----------+----------+---------------------------------------------+
| LitDet FRCNN       | 300+     | Yes      | Moderate | Large/tall objects, sparse scenes           |
+--------------------+----------+----------+----------+---------------------------------------------+
| LitDet SSD         | 300+     | Yes      | Fast     | Lightweight / fast inference                |
+--------------------+----------+----------+----------+---------------------------------------------+
| Netharn Mask R-CNN | 500+     | Yes      | Slow     | Instance segmentation with masks            |
+--------------------+----------+----------+----------+---------------------------------------------+
| MMDetection        | 500+     | Yes      | Moderate | Advanced configs, distributed training      |
+--------------------+----------+----------+----------+---------------------------------------------+
| SVM                | 50+      | No       | Fast     | Small datasets, CPU-only, quick baseline    |
+--------------------+----------+----------+----------+---------------------------------------------+
| Adaptive           | 50+      | Varies   | Varies   | Auto-selects best trainer(s)                |
+--------------------+----------+----------+----------+---------------------------------------------+

The "Min Data" column indicates the recommended minimum number of annotations per
class for reasonable results. More data generally improves performance.


Netharn Cascade Faster R-CNN (Default)
---------------------------------------

The default detector trainer in VIAME. Uses a Cascade Faster R-CNN with ResNeXt-101
backbone at 640x640 resolution. Provides strong accuracy across diverse object types.

- Automatic batch size and learning rate selection
- Windowed/tiled processing for high-resolution imagery
- Complex data augmentation (flips, color jitter, scale variation)
- Supports continuing training from a previously trained model

Training::

    viame train -i training_data -c train_detector_netharn_cfrnn.conf --threshold 0.0

Continue training from a checkpoint::

    viame train -i training_data -c train_detector_netharn_cfrnn.conf \
        --init-weights trained_model.zip \
        --threshold 0.0

SLEAP-NN head/tail keypoints on existing detections
---------------------------------------------------

``train_reclassifier_sleap_head_tail.conf`` trains a small SLEAP-NN U-Net to
predict head/tail points inside each supplied detection box. Inference runs as
``refine_detections`` with ``refiner:type=sleap``; it preserves the detections'
boxes, classes, confidence, and other metadata while attaching named keypoints.
It does not require an OpenMMLab package or pretrained model download.

Build with ``VIAME_ENABLE_PYTORCH-SLEAP=ON``. The submodule at
``packages/pytorch-libs/sleap-nn`` is pinned to v0.3.3 and requires Python
3.11--3.13, PyTorch/TorchVision, and OpenCV. The superbuild installs the native
training/inference runtime; SLEAP's notebook applications are not required.
Python 3.10 and 3.14 builds must leave this optional feature disabled.

Training::

    viame train -i training_data \
        -c train_reclassifier_sleap_head_tail.conf --threshold 0.0

Use the usual VIAME training directory layout with bounding boxes and CSV
``(kp) head x y`` / ``(kp) tail x y`` attributes, or equivalent named COCO
keypoints. Names match case-insensitively. Each retained training/validation
crop needs at least one visible configured point; missing points occupy NaN
slots in SLEAP labels. Frames are split before cropping, so crops from the same
frame cannot appear in both training and validation. Supply enough annotated
frames for both splits.

Training and inference use the same aspect-preserving affine crop, with
``crop_padding=1.25`` and 256x256 RGB inputs by default. The training data
contains one target instance per crop, even when neighboring animals appear
in the image. This uses SLEAP's ``single_instance`` model on box crops, avoiding
its centered-instance trainer's recentering around labeled landmarks. Rotation,
scale, translation, brightness, and contrast augmentation are enabled during
training. Do not wrap this trainer in OpenCV windowed scaling/chipping: those
operations do not consistently transform named keypoints.

Training produces ``trained_keypoints.pt`` inside ``trained_model.zip``, a generated
pipeline, and ``keypoint_metrics.json``. The model is self-contained: it records
its native architecture, weights, ordered names, and crop settings. Detailed
native checkpoints and logs remain under ``deep_training/sleap-*/model/training``.
Each invocation uses a fresh run directory. To fine-tune an exported model::

    viame train -i training_data -c train_reclassifier_sleap_head_tail.conf \
        -s detector_trainer:sleap:seed_model=/absolute/path/to/trained_keypoints.pt \
        --threshold 0.0

The seed must match the configured architecture and keypoint order. This is
weight initialization, not optimizer/epoch resumption. To train more landmarks,
set ``detector_trainer:sleap:keypoint_names=head,tail,dorsal`` and provide the
corresponding named annotations; adding output slots requires a fresh model.

Inference on existing detections uses the pipeline generated by training
(from ``templates/utility_add_keypoints_sleap.pipe``), which already names the
trained weight::

    viame run -i input_list.txt -p trained_model.zip/detector.pipe \
        -s detection_reader:file_name=detections.csv \
        -s detector_writer:file_name=computed_detections.csv

The image list and detections must have corresponding frame order. Output goes
to ``computed_detections.csv``. ``batch_size`` controls crops per inference call.
``overwrite_existing=false`` fills only missing configured slots; true replaces
those slots while preserving unrelated points. Low-scoring and out-of-image
predictions are omitted. ``keypoint_threshold=0.1`` thresholds native heatmap
peak scores, which are not calibrated visibility probabilities.

The validation report includes labeled/predicted counts, mean point error
normalized by the unpadded box diagonal, and PCK@0.05 (fraction of labeled
points predicted within 5% of that diagonal). Missing predictions count as
failures in PCK. To evaluate another exported model against the retained
validation crops::

    python -m viame.pytorch.sleap_launcher deep_training/sleap-RUN/request.json \
        --evaluate trained_model/trained_keypoints.pt --output keypoint_metrics.json

after unpacking the pack with ``unzip trained_model.zip -d trained_model``.

The default trainer uses one selected GPU (or CPU). Increasing inference batch
size is supported; distributed training and mask prediction are outside this
wrapper's current scope.


Netharn RF-DETR masks, keypoints, and native checkpoints
--------------------------------------------------------

Use ``train_detector_netharn_rf_detr_l_seg_kp_1728.conf`` for boxes, masks,
and head/tail keypoints. It uses 1728x960 network inputs and inherits the
netharn box recipe's data split. The recipe disables outer OpenCV scaling
(which does not transform
keypoints) and uses a separate cache; netharn samples windows and transforms
all annotation types together. When enabling keypoints in another config,
also set the outer trainer's ``mode=disabled``.
It uses the native RFDETRSegLarge architecture,
including its 12-pixel patches, five decoder layers, and 200 queries.
The netharn wrapper retains its single query group and netharn optimizer,
scheduler, augmentation, and checkpointing; this is not an identical native
RF-DETR training schedule.

To fine-tune a native RF-DETR segmentation checkpoint with netharn::

    viame train -i training_data \
        -c train_detector_netharn_rf_detr_l_seg_kp_1728.conf \
        -s detector_trainer:ocv_windowed:trainer:netharn:native_seed_model=/absolute/path/to/model.pth \
        --threshold 0.0

``native_seed_model`` accepts a native RF-DETR checkpoint (including exported
``.pth``/``.pt`` weights or a Lightning ``.ckpt``). It uses RF-DETR's weight
loader to adapt query embeddings, positional embeddings, and class-head sizes.
It starts a new netharn optimization run; optimizer, epoch, scheduler, and EMA
state are not resumed. Use a fresh training directory/identifier to avoid
netharn automatically resuming an existing run. ``seed_model`` remains the
option for netharn seeds; the two seed options are mutually exclusive, and a
missing native seed path is an error.

Match ``arch`` and ``segmentation_head`` to the seed architecture. Adding a
keypoint head to a segmentation seed is supported: the new head starts fresh.
A detection Large checkpoint and a SegLarge checkpoint have different backbones
and decoder shapes and are not interchangeable. Preserve class order and,
for an existing keypoint head, keypoint slot order. The loader adapts class
counts but does not remap class names; a class-name/order mismatch emits a warning.

The following options can also be applied to the existing netharn RF-DETR recipe
under ``detector_trainer:ocv_windowed:trainer:netharn``:

- ``segmentation_head=True`` selects a segmentation architecture and mask losses.
- ``keypoints=True`` enables keypoint coordinate and visibility losses, with or
  without segmentation.
- ``keypoint_names=head,tail`` defines ordered, case-insensitive point names.
- ``native_seed_model=/path/to/checkpoint.pth`` initializes from a native run.

Mask training requires a polygon or mask for every non-ignored object. Keypoints
use the CSV ``(kp) head x y`` / ``(kp) tail x y`` attributes (or equivalent COCO
annotations). Missing or cropped-out points get visibility zero. A run with no
visible training points matching the configured names is rejected. Regenerate
an existing augmentation cache if it predates the mask/keypoint annotations.
Use the VIAME build's COCO writer that preserves polygons and named keypoints.
Netharn's existing validation metrics remain box-based; this recipe does not add
COCO mask AP or keypoint OKS evaluation.


Netharn CFRNN Grid (Tiling Mode)
---------------------------------

A variant of the default CFRNN trainer that processes overlapping image tiles instead
of resizing the full image. This is critical for detecting small objects in
high-resolution imagery where targets would be lost during downscaling. The grid
trainer extracts overlapping chips at the native resolution and merges detections.

- Optimized for small objects (under ~30px) in dense scenes
- Configurable chip size and step (overlap between tiles)
- 20 or 40 epoch variants available for faster training
- Best when objects per frame exceed 20

Training::

    viame train -i training_data -c train_detector_netharn_cfrnn.grid_only.conf --threshold 0.0

RF-DETR
--------

Transformer-based DETR detector available in three sizes:

- **Nano** (384px) -- smallest model, fastest training, lower accuracy
- **Base** (560px) -- good balance of speed and accuracy
- **Large** (728px) -- highest accuracy, most compute intensive

Key training parameters: batch size 4, gradient accumulation 4 steps, EMA enabled.
RF-DETR's transformer attention mechanism makes it particularly effective in dense
scenes with overlapping objects and multi-scale variation. It handles occlusion well
compared to anchor-based detectors.

Training::

    viame train -i training_data -c train_detector_rf_detr_default.conf --threshold 0.0

For 16-bit imagery (e.g. thermal/IR), use the ``--normalize-16bit`` flag::

    viame train --input-list images.txt --input-truth annotations.csv \
        --labels labels.txt -c train_detector_rf_detr_default.conf \
        --normalize-16bit --threshold 0.0

DEIMv2
------

Single-frame DETR-style detector with a DINOv3 backbone (sizes s, m, l, x) or an
HGNetv2 backbone (atto, femto, pico, n), available when VIAME is built with
``VIAME_ENABLE_PYTORCH-DEIMV2``. Training runs the upstream solver in a child process,
one per GPU, and exports the best checkpoint as an ONNX package, so the generated
``detector.pipe`` uses the ``onnx`` detector and needs no PyTorch at run time. Frames
are resized to a square input without keeping their aspect.

Pretrained weights: the configurations fine-tune from the COCO-pretrained DEIMv2-X
weights. The build downloads them into ``configs/pipelines/models/`` when
``VIAME_DOWNLOAD_MODELS-DEIMV2`` is on (the default once ``VIAME_ENABLE_PYTORCH-DEIMV2``
is on). Nothing is downloaded at train time, so for another size put its file where
``deimv2:seed_model`` points; an upstream ``.pth`` checkpoint, a Hugging Face
``.safetensors`` release (https://huggingface.co/Intellindust) or the
``trained_detector.pth`` of an earlier run are all accepted.

Training::

    viame train -i training_data -c train_detector_deimv2_x_1024.conf
    viame train -i training_data -c train_detector_deimv2_x_1280.conf

Useful settings, under ``detector_trainer:ocv_windowed:trainer:deimv2``:

- ``variant``, ``resolution`` -- model size and square input side (a multiple of 32).
- ``max_epochs``, ``no_aug_epochs`` -- epochs with augmentation, then epochs without it
  restarted from the best checkpoint so far; the better of the two stages is exported.
- ``batch_size``, ``gpu_count`` -- total frames per step over all GPUs, and how many
  GPUs to use (-1 for every visible one).
- ``learning_rate``, ``backbone_learning_rate`` -- empty keeps the variant's own.

The submodule is pinned to the last upstream commit under the Apache 2.0 license;
later upstream commits are licensed for non-commercial use only.

YOLOV++ (video)
---------------

Video object detector built on YOLOX, available when VIAME is built with
``VIAME_ENABLE_PYTORCH-YOLOV``. Each frame's proposals are re-scored by an attention
head over the proposals of other frames of the same sequence, which helps on objects
that are blurred, small or low in contrast in a single frame. Training runs the
method's two stages in one call: the YOLOX base detector is fine-tuned on the frames
(stage 1), then frozen while the aggregation head is trained on batches of frames from
one sequence (stage 2). The input frames must be grouped in one folder per sequence,
in temporal order by file name.

Pretrained weights: stage 1 starts from the COCO-pretrained YOLOX weights matching
``yolov:model_size``, which are release assets of the YOLOX repository. The build
downloads the YOLOX-L file into ``configs/pipelines/models/`` when
``VIAME_DOWNLOAD_MODELS-YOLOV`` is on (the default once ``VIAME_ENABLE_PYTORCH-YOLOV``
is on). Nothing is downloaded at train time, so for another size put the file where
``yolov:seed_model`` points:

- YOLOX-L (default): https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth
- YOLOX-S / M / X: the same URL with ``yolox_s.pth``, ``yolox_m.pth`` or ``yolox_x.pth``

Training::

    viame train --input-list training_frames.txt -c train_detector_yolov_l_1728_video.conf

Useful settings, under ``detector_trainer:ocv_windowed:trainer:yolov``:

- ``base_model`` -- an already fine-tuned YOLOX base detector (the
  ``yolov_output/base_best.pth`` of an earlier run). Skips stage 1.
- ``base_epochs``, ``video_epochs`` -- length of each stage. ``video_epochs = 0`` stops
  after stage 1 and outputs the single-frame base detector.
- ``temporal_offsets`` -- empty uses the method's own sampling (random frames of the
  sequence in training, a random draw of ``reference_frames`` out of the last
  ``memory_frames`` frames at inference). Offsets such as ``-1,-2`` (frames) or
  ``-1s,-2s`` (seconds) aggregate each frame with exactly those past frames instead;
  they are read from the frame's folder and need no labels.
- ``resolution``, ``base_batch_size``, ``video_frames_per_batch``, ``max_proposals`` --
  the memory controls.

The trained detector (``yolov`` in the generated ``detector.pipe``) runs online: it is
handed one frame at a time, keeps the proposal features of past frames and never looks
ahead. Run it on whole frames of one sequence at the frame rate it was trained at. It
needs a CUDA device and trains on a single GPU.

MIT-YOLO v9
-------------

Modern YOLO variant using the YOLOv9-c architecture at 640x640 resolution. Offers
fast training and inference with competitive accuracy. A good choice when training
data is moderate (200+ annotations) and fast inference is important.

Training::

    viame train -i training_data -c train_detector_mit_yolo_v9_c_640.conf --threshold 0.0

Darknet YOLO
--------------

Mature YOLO implementation supporting YOLOv4 and YOLOv7 at various resolutions
(512--832px). Well-tested in production. Requires the Darknet YOLO add-on.

Training::

    viame train -i training_data -c train_detector_darknet_yolo_640.conf --threshold 0.0

Detectron2 Faster R-CNN
------------------------

Facebook's Detectron2 framework with ResNet-50 + FPN backbone at 800px. Uses
COCO-pretrained weights as initialization.

Training::

    viame train -i training_data -c train_detector_detectron2_frcnn.conf --threshold 0.0

LitDet Faster R-CNN / SSD
---------------------------

PyTorch Lightning-based implementations with built-in TensorBoard logging.

- **Faster R-CNN**: ResNet-50 + FPN at 640px, fine-tuned from COCO weights
- **SSD**: VGG-16 at 300px, lightweight and fast

Training::

    viame train -i training_data -c train_detector_litdet_frcnn.conf --threshold 0.0
    viame train -i training_data -c train_detector_litdet_ssd.conf --threshold 0.0

PTSEFormer (video)
-------------------

Video object detector (`PTSEFormer <https://github.com/Hon-Wong/PTSEFormer>`_,
ECCV 2022): a Deformable-DETR style network with a ResNet backbone that
enhances each frame with reference frames from the same sequence. Training
samples a frame plus reference frames from its own folder, so the input must be
per-sequence folders (or videos) in temporal order, with windowing disabled. The
trained detector keeps the encoded features of the frames it has already seen
and uses only those as references, so the generated ``detector.pipe`` runs
online like any single-frame detector. Build with
``VIAME_ENABLE_PYTORCH-PTSEFORMER``.

Nothing is downloaded at training time. Put one of these seed weights in
``configs/pipelines/models/`` (or point ``ptseformer:seed_model`` at it):

- ``ptseformer_r101_vid.pth`` -- the released ResNet-101 ImageNet-VID model,
  linked from the upstream README
  (https://drive.google.com/file/d/1-rNHCRdld3iW2tVwPuZrN9o8QRm-aBYj). Every
  layer loads except the class head. This is what the config expects.
- A torchvision ImageNet backbone,
  https://download.pytorch.org/models/resnet101-63fe2227.pth or
  https://download.pytorch.org/models/resnet50-0676ba61.pth (set
  ``ptseformer:backbone = resnet50``). Only the backbone loads; the transformer
  starts from random weights and needs a longer schedule.
- A Deformable-DETR COCO checkpoint from
  https://github.com/fundamentalvision/Deformable-DETR (ResNet-50, so set
  ``ptseformer:backbone = resnet50``). The backbone, input projections, the
  first two encoder and decoder layers, the box head and the queries load; the
  temporal enhancement stages start from random weights.

Training::

    viame train --input-list sequence_folders.txt -c train_detector_ptseformer_r101_1728.conf

The default config trains at 960x1728 with two reference frames drawn at random
from the preceding 0.6 seconds, which needs about 10 GB of GPU memory per
process; all visible GPUs are used. ``ptseformer:temporal_offsets = -1,-2``
(frames) or ``-1s,-2s`` (seconds) fixes the reference frames instead.

SVM Classifier
---------------

Classical SVM classifier that operates on top of proposal detections. Very fast to
train and runs on CPU. Best for small datasets or rapid prototyping. Two variants
are available:

- **Over fish detections**: classifies proposals from a fish-specific detector
- **Over generic detections**: classifies proposals from a generic proposal detector

Training::

    viame train -i training_data -c train_detector_svm_over_generic_detections.conf --threshold 0.0


****************************
Default (Automatic) Training
****************************

``train_detector_default.conf`` analyzes the training data and trains the single
detector that best fits it. The trainer considers:

- Annotation counts (total and per-class)
- Object sizes (mean, percentiles, distribution)
- Aspect ratios, scale variance, density, overlap
- Presence of mask/polygon and keypoint annotations
- Source image resolution
- How well the stock generic detector already covers the data

The candidates, in the order they are considered, are an SVM over the stock
detector's proposals (tiny datasets the stock detector already finds objects
in, measured by running it), a keypoint RF-DETR, a segmentation RF-DETR, a
1728x960 RF-DETR for high-resolution imagery, and a 720px RF-DETR otherwise.

Training::

    viame train -i training_data -c train_detector_default.conf --threshold 0.0

When the groundtruth contains tracks, a bytetrack tracker is also trained over
the detector's output and written out as ``tracker.pipe``.

The trainer outputs a ``training_data_statistics.json`` file with the computed
dataset statistics, including which branch was selected and why.


**********************
Choosing a Detector
**********************

When deciding which detector to train, consider your dataset size, the characteristics
of the objects you want to detect, and your compute constraints. The adaptive trainer
uses the criteria below internally to auto-select trainers, but understanding them
can help you make a manual choice.

**By dataset size:**

- **Small (50--200 annotations per class):** Use the **SVM** classifier or the
  **adaptive** trainer. SVM requires very little data and trains on CPU.
- **Medium (200--500 per class):** **MIT-YOLO v9** or **Darknet YOLO** train
  efficiently with moderate data. **LitDet FRCNN** is also viable at 300+.
- **Large (500+ per class):** **Netharn CFRNN** (default) or **RF-DETR** are
  recommended for highest accuracy.

**By object characteristics:**

- **Small objects in large images:** Use **Netharn CFRNN Grid** (tiling mode), which
  processes overlapping image chips to better detect small targets. Best when objects
  are under ~30px and there are many per frame.
- **Dense scenes with occlusion (20+ objects per frame):** **RF-DETR** excels here --
  its transformer attention handles overlapping objects well. **Netharn CFRNN Grid**
  is also effective for dense small-object scenes.
- **Large or tall objects in sparse scenes:** **LitDet Faster R-CNN** is optimized for
  large objects (900+ pixel area) with tall aspect ratios and low object density.
- **Multi-scale objects (large size variation):** **MIT-YOLO v9** and **RF-DETR** both
  handle significant scale variation well.
- **Mixed aspect ratios:** **Netharn CFRNN** and **RF-DETR** are robust to varying
  aspect ratios.

**By compute constraints:**

- **Real-time inference needed:** **MIT-YOLO v9**, **LitDet SSD**, or **Darknet YOLO**
  offer the fastest inference.
- **No GPU available:** **SVM** is the only trainer that runs entirely on CPU.
- **Distributed multi-GPU training:** **MMDetection** supports Slurm and MPI-based
  distributed training.

**By output type:**

- **Instance segmentation (masks) needed:** **Netharn Mask R-CNN** produces pixel-level
  masks alongside bounding boxes.
- **Novelty detection (unknown classes):** Use **ReMax DINO** or **ReMax ConvNeXt**
  from the learn add-on to flag out-of-distribution objects.

**Unsure what to use:**
Run the **adaptive** trainer -- it will analyze your data statistics (object sizes,
density, aspect ratios, scale variance, overlap) and select the best option(s)
automatically, training up to 3 models sequentially.


***************
Example Scripts
***************

Training Scripts
-----------------

``train_default.sh`` / ``.bat``
    Train a detector using the default configuration (currently Netharn CFRNN).

``train_netharn_cfrnn.sh`` / ``.bat``
    Train a Netharn Cascade Faster R-CNN detector.

``train_rf_detr_default.sh`` / ``.bat``
    Train an RF-DETR detector with the default recipe, which auto-selects
    boxes or segmentation from the annotations.

``train_rf_detr_n_384.sh`` / ``.bat``
    Train an RF-DETR nano model at 384px resolution.

``train_rf_detr_l_728.sh`` / ``.bat``
    Train an RF-DETR large model at 728px resolution.

``train_rf_detr_default_16bit.sh`` / ``.bat``
    Train an RF-DETR detector on 16-bit (thermal/IR) imagery.

``train_mit_yolo_v9_c_640.sh`` / ``.bat``
    Train a MIT-YOLO v9-c detector at 640px resolution.

``train_darknet_yolo.sh`` / ``.bat``
    Train a Darknet YOLO detector (requires Darknet add-on).

``train_detectron2_frcnn.sh`` / ``.bat``
    Train a Detectron2 Faster R-CNN detector.

``train_litdet_frcnn.sh`` / ``.bat``
    Train a LitDet Faster R-CNN detector.

``train_litdet_ssd.sh`` / ``.bat``
    Train a LitDet SSD detector.

``train_svm_over_fish_dets.sh`` / ``.bat``
    Train an SVM classifier over fish detection proposals.

``train_svm_over_generic_dets.sh`` / ``.bat``
    Train an SVM classifier over generic detection proposals.

``continue_training_cfrnn.sh`` / ``.bat``
    Continue training a Netharn CFRNN model from an existing checkpoint.

Inference Scripts
------------------

``run_trained_model.sh`` / ``.bat``
    Run a trained detector model on new imagery. Uses ``detector.pipe`` inside the
    ``trained_model.zip`` pack produced by training, or an unpacked ``trained_model`` folder.
    Supports multi-GPU processing via the ``TOTAL_GPU_COUNT`` and ``PIPES_PER_GPU``
    options.


.. dive-crosslink

******************
DIVE Documentation
******************

DIVE runs these same training configurations from its training menu on both web and
desktop. See `DIVE pipelines and training`_ for the available configurations, the
optional ``labels.txt`` behavior, and the option to train on annotated frames only.

.. _DIVE pipelines and training: https://viame.github.io/VIAME/sections/dive/Pipeline-Documentation.html


********************
Code and Build Flags
********************

Flags to enable when building VIAME from source for this example:

* ``VIAME_ENABLE_OPENCV``
* ``VIAME_ENABLE_PYTHON``
* ``VIAME_ENABLE_PYTORCH``
* ``VIAME_ENABLE_PYTORCH-RF-DETR``
* ``VIAME_ENABLE_VXL``

Add-ons providing the pipelines or models used: ``darknet``, ``default-fish``, ``generic``, ``habcam``.

Command line tools:

* tools/run.py -- ``viame run``
* tools/train.cxx -- ``viame train``

Pipeline and configuration files:

* configs/pipelines/train_detector_netharn_cfrnn.conf
* configs/add-ons/darknet/train_detector_darknet_yolo_640.conf
* configs/add-ons/darknet/train_detector_darknet_yolo_704.habcam.conf
* configs/pipelines/train_detector_default.conf
* configs/pipelines/train_detector_detectron2_frcnn.conf
* configs/pipelines/train_detector_litdet_frcnn.conf
* configs/pipelines/train_detector_litdet_ssd.conf
* configs/pipelines/train_detector_mit_yolo_v9_c_640.conf
* configs/add-ons/habcam/train_detector_netharn_cfrnn.habcam.conf
* configs/pipelines/train_detector_rf_detr_default.conf
* configs/pipelines/train_detector_rf_detr_n_384.conf
* configs/pipelines/train_reclassifier_sleap_head_tail.conf
* configs/add-ons/default-fish/train_detector_svm_over_fish_detections.conf
* configs/add-ons/generic/train_detector_svm_over_generic_detections.conf
* configs/pipelines/train_detector_netharn_rf_detr_l_seg_kp_1728.conf
* configs/pipelines/train_detector_netharn_cfrnn.grid_only.conf

Source code:

* plugins/core/adaptive_detector_trainer.cxx
* plugins/core/adaptive_tracker_trainer.cxx
* plugins/core/auto_detect_transform.cxx
* plugins/opencv/random_hue_shift.cxx
* plugins/opencv/split_image_habcam.cxx
* plugins/opencv/split_image_horizontally.cxx
* plugins/opencv/warp_image_ocv.cxx
* plugins/opencv/windowed_trainer.cxx
* plugins/pytorch/rf_detr_detector.py
* plugins/pytorch/rf_detr_trainer.py
* plugins/pytorch/sleap_trainer.py
