
===============================
Detector Ensembles and Fusion
===============================

An ensemble runs two or more detectors over the same imagery and merges their
detections into one set. Detectors that make different mistakes cover for each other,
so the merged output usually scores higher than any of its members. The cost is
running every member on every frame.

It is one of the options listed under `improving model scores <https://viame.github.io/VIAME/sections/object_detection.html#improving-model-scores>`__ in the object detection documentation, and
is worth trying once more varied training data has stopped helping.

*****************
What to Combine
*****************

The members should differ in a way that matters:

- **A per-category detector and a one-class detector.** The one-class detector,
  trained with every category mapped to a single name, tends to find more objects;
  the per-category detector contributes the category scores.
- **A reclassifier.** A classifier trained with ``train_reclassifier_default.conf`` re-labels
  detections from image chips. It is a ``refine_detections`` process (the *refiner*)
  and can be applied to the one-class detector before merging, or to the merged
  detections.
- **Different inputs or architectures.** For example a colour-image detector and a
  motion detector, or two network types trained on the same data.

The ``gfit`` add-on is a worked example: a group-level detector and a motion detector are
merged, then reclassified to groups and to species (``configs/add-ons/gfit/detector_gfit_species_v3.pipe``
and the files it includes). ``common_fish_detector_motion_fusion.pipe``
in the ``default-fish`` add-on merges two detectors with fixed, equal weights.

******************************
Learning the Fusion Settings
******************************

How much to trust each member, and how much two boxes must overlap to be treated as
the same object, are learned from annotated data with ``viame ensemble``:

1. Set aside annotated sequences that were **not** used to train any member. Members
   look better than they are on their own training data, and the learned weights
   would favour whichever one memorised it best.
2. Run each member over those sequences, writing one detection CSV per sequence
   with low-score detections included.
3. Run the tool with the truth files and one ``-computed`` group per member, files in
   the same sequence order::

    viame ensemble \
      -truth seq1_truth.csv seq2_truth.csv \
      -computed seq1_det1.csv seq2_det1.csv \
      -computed seq1_det2.csv seq2_det2.csv \
      --calibrate --stack \
      -output-config fusion_params.pipe

The tool searches the fusion method (weighted boxes fusion, non-maximum weighted,
soft NMS, NMS, or probabilistic ensembling of the full category scores), the
per-member weights and the overlap threshold for the highest mean average precision.
A fifth of the sequences are held out of the search by default
(``--validation-fraction``) and the score on them is reported.

- ``--calibrate`` also learns a score calibration per member and category, so that
  a score of 0.8 means the same from each member.
- ``--stack`` also learns a re-scorer that raises detections several members agree on.
- ``-labels`` takes a file of category synonyms for members trained with slightly
  different category names. Members trained at different levels of a hierarchy
  (species and groups) use ``-label-dic``, ``-pseudo-dic`` and ``-pseudo-ind``.

***********************
Building the Pipeline
***********************

The tool writes ``fusion_params.pipe``, a ``merge_detection_sets`` process using the ``nms_fusion``
merger with the learned settings, plus ``fusion_calibration.json`` and ``fusion_rescore.json``
when those options were used. It does not write a complete pipeline. Copy the process
into a pipeline file that runs the members, and connect each member to the numbered
input ports in the same order as the ``-computed`` groups::

    process merger
      :: merge_detection_sets
      :merger:type                       nms_fusion
      :merger:nms_fusion:fusion_type     wbf
      :merger:nms_fusion:fusion_weights  [ 1.0, 0.6 ]
      :merger:nms_fusion:iou_thr         0.55
      ...

    connect from detector1.detected_object_set
            to   merger.detected_object_set1
    connect from detector2.detected_object_set
            to   merger.detected_object_set2

A reclassifier applied to the merged detections is a ``refine_detections`` process connected
after the merger. Score the finished pipeline on the held-out sequences against each
member on its own, as in `scoring and evaluation <https://viame.github.io/VIAME/sections/scoring_and_evaluation.html>`__, before adopting it.
