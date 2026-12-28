// This file is part of VIAME, and is distributed under the
// OSI-approved BSD 3-Clause License. See top-level LICENSE file or
// https://github.com/VIAME/VIAME/blob/master/LICENSE for details.

/// \file
/// \brief Model evaluation utilities for computing detection and tracking metrics

#ifndef VIAME_EVALUATION_EVALUATE_MODELS_H
#define VIAME_EVALUATION_EVALUATE_MODELS_H

#include "viame_evaluation_export.h"

#include <map>
#include <memory>
#include <string>
#include <set>
#include <vector>

namespace viame
{

// ----------------------------------------------------------------------------
/// \brief Configuration options for model evaluation
struct VIAME_EVALUATION_EXPORT evaluation_config
{
  /// IoU threshold for matching detections to ground truth (default: 0.5)
  double iou_threshold = 0.5;

  /// Minimum confidence threshold for detections (default: 0.0, use all)
  double confidence_threshold = 0.0;

  /// Whether to compute tracking metrics (requires track IDs)
  bool compute_tracking_metrics = true;

  /// Whether to compute per-class metrics in addition to overall metrics
  bool compute_per_class_metrics = false;

  /// Class-name synonyms, alternate name -> canonical name. Applied to both
  /// computed and groundtruth as they load, so a model trained on one
  /// vocabulary can be scored against groundtruth written in another without
  /// rewriting either file.
  std::map< std::string, std::string > label_synonyms;

  /// If non-empty, only frames whose identifier appears here are scored.
  /// Everything else is dropped from both sides, so the excluded frames
  /// contribute neither detections nor missed groundtruth.
  std::set< std::string > frame_whitelist;

  /// Rank and threshold on the detection confidence column rather than on the
  /// per-class score. The two are equal for most detectors; they differ when a
  /// detector reports an objectness separate from its class posterior.
  bool use_aux_confidence = false;

  /// Consider only each detection's highest-scoring class. Off by default, so
  /// a detection carrying several (class, score) pairs is offered to each of
  /// those classes during per-class scoring.
  bool top_class_only = false;

  /// Class name to report for detections that carry none.
  std::string default_label;

  /// Input file format. "viame_csv" uses the built-in parser; any other value
  /// names a kwiver detected_object_set_input implementation (coco, cvat,
  /// dive, habcam, yolo, ...) and is read through that instead.
  std::string input_format = "viame_csv";

  /// Geometry used to match computed objects to groundtruth: "box" overlaps
  /// bounding boxes, "polygon" overlaps the (poly) outlines when both sides
  /// carry one and falls back to the box for any pair that does not. Every
  /// metric downstream of matching, AP included, follows the choice.
  std::string match_mode = "box";

  /// A head or tail keypoint counts as correct when it lies within this
  /// fraction of the groundtruth reference length (its head-to-tail distance,
  /// else its length column, else its box diagonal) of the true point.
  double keypoint_threshold = 0.1;

  /// MaxN counts a computed track on every frame from its first to its last
  /// state, including frames where it has none (annotators interpolate these).
  bool maxn_fill_gaps = true;

  /// A MaxN pair passes when the computed count is within
  /// floor( maxn_count_tolerance * groundtruth MaxN ) of the groundtruth MaxN.
  double maxn_count_tolerance = 0.2;

  /// Seconds either side of a groundtruth peak frame within which the
  /// computed count must also reach the tolerance for the pair to pass.
  double maxn_time_margin = 1.0;

  /// Frame rate for the time margin when a sequence's files carry no
  /// "# metadata, fps: N" line (groundtruth file first, then computed).
  double maxn_frame_rate = 5.0;

  /// Seconds at which maxn_frame_distance saturates; also charged to a
  /// (sequence, class) pair with no proposed frame.
  double maxn_distance_cap = 10.0;

  /// Share of maxn_weighted_error given to a missed frame; the rest goes to
  /// the capped count error.
  double maxn_frame_weight = 2.0 / 3.0;

  /// If non-empty, MaxN is counted for these classes alone (canonical names)
  std::set< std::string > maxn_classes;

  /// Classes left out of MaxN on both sides, such as an "unknown" label
  std::set< std::string > maxn_ignore_classes;
};

// ----------------------------------------------------------------------------
/// \brief Result structure containing all computed metrics
///
/// This structure organizes metrics into logical categories for easier access.
/// All metrics are also available in the combined `all_metrics` map.
struct VIAME_EVALUATION_EXPORT evaluation_results
{
  /// Combined map of all metric names to values
  std::map< std::string, double > all_metrics;

  // -- Detection metrics --

  /// True positives count
  double true_positives = 0.0;
  /// False positives count
  double false_positives = 0.0;
  /// False negatives count (missed detections)
  double false_negatives = 0.0;
  /// Precision = TP / (TP + FP)
  double precision = 0.0;
  /// Recall = TP / (TP + FN)
  double recall = 0.0;
  /// F1 score = 2 * precision * recall / (precision + recall)
  double f1_score = 0.0;
  /// Matthews Correlation Coefficient (approximated from precision/recall,
  /// since true negatives are undefined for detection)
  double mcc = 0.0;
  /// Average Precision (all-point interpolated area under the PR curve, using
  /// confidence-ordered matching at the configured IoU threshold)
  double average_precision = 0.0;
  /// AP under any-overlap matching: a detection counts as a hit if it
  /// touches its groundtruth box at all. Reported as mAP@any. Localisation
  /// quality is deliberately not judged here, so this isolates whether the
  /// animal was found from whether its box was drawn tightly -- the useful
  /// question for detectors feeding a downstream refiner or fusion.
  double ap_any = 0.0;
  /// AP at IoU threshold 0.5
  double ap50 = 0.0;
  /// AP at IoU threshold 0.75
  double ap75 = 0.0;
  /// AP averaged over IoU 0.5:0.95 (COCO-style mAP)
  double ap50_95 = 0.0;
  /// False Discovery Rate = FP / (FP + TP)
  double false_discovery_rate = 0.0;
  /// Miss Rate = FN / (FN + TP), complementary to recall
  double miss_rate = 0.0;

  // -- Localization quality metrics --

  /// Mean IoU of all true positive matches
  double mean_iou = 0.0;
  /// Median IoU of true positive matches
  double median_iou = 0.0;
  /// Mean center distance between matched boxes (pixels)
  double mean_center_distance = 0.0;
  /// Mean relative size error between matched boxes
  double mean_size_error = 0.0;

  // -- Segmentation metrics (matched pairs where both sides carry a polygon) --

  /// Number of matched pairs with polygons on both sides
  double polygon_pairs = 0.0;
  /// Mean polygon IoU over those pairs
  double mean_polygon_iou = 0.0;
  /// Median polygon IoU over those pairs
  double median_polygon_iou = 0.0;

  // -- Keypoint metrics (matched pairs where both sides carry the keypoint) --

  /// Matched pairs contributing at least one keypoint comparison
  double keypoint_pairs = 0.0;
  /// Mean head keypoint error in pixels
  double head_mean_error = 0.0;
  /// Mean tail keypoint error in pixels
  double tail_mean_error = 0.0;
  /// Mean keypoint error in pixels, head and tail together
  double keypoint_mean_error = 0.0;
  /// Fraction of head keypoints within the configured threshold (PCK)
  double head_pck = 0.0;
  /// Fraction of tail keypoints within the configured threshold (PCK)
  double tail_pck = 0.0;
  /// Fraction of all keypoints within the configured threshold (PCK)
  double keypoint_pck = 0.0;

  // -- Length measurement metrics (matched pairs with a length on both sides,
  //    from the length column or else the head-to-tail distance) --

  /// Matched pairs contributing a length comparison
  double length_pairs = 0.0;
  /// Mean absolute length error
  double length_mae = 0.0;
  /// Mean absolute percentage length error, relative to groundtruth
  double length_mape = 0.0;
  /// Root mean square length error
  double length_rmse = 0.0;
  /// Mean signed length error (computed minus groundtruth)
  double length_bias = 0.0;

  // -- MOT tracking metrics --

  /// Multiple Object Tracking Accuracy
  double mota = 0.0;
  /// Multiple Object Tracking Precision. NOTE: expressed here as the mean IoU
  /// of matches (higher is better). MOTChallenge/py-motmetrics instead report
  /// the mean 1-IoU distance, so their MOTP is (1 - this value).
  double motp = 0.0;
  /// ID F1 score (global ID association quality)
  double idf1 = 0.0;
  /// ID Precision
  double idp = 0.0;
  /// ID Recall
  double idr = 0.0;
  /// Number of ID switches
  double id_switches = 0.0;
  /// Number of track fragmentations
  double fragmentations = 0.0;
  /// Mostly tracked objects (tracked >= 80% of lifespan)
  double mostly_tracked = 0.0;
  /// Partially tracked objects (tracked 20-80% of lifespan)
  double partially_tracked = 0.0;
  /// Mostly lost objects (tracked < 20% of lifespan)
  double mostly_lost = 0.0;
  /// Number of track transfers (predicted track switches to different GT)
  double num_transfer = 0.0;
  /// Number of track ascends (predicted track takes over from another on same GT)
  double num_ascend = 0.0;
  /// Number of track migrations (GT handed off between predicted tracks)
  double num_migrate = 0.0;

  // -- HOTA metrics (Higher Order Tracking Accuracy) --

  /// HOTA score (geometric mean of DetA and AssA, averaged over thresholds)
  double hota = 0.0;
  /// Detection Accuracy (balanced detection metric)
  double deta = 0.0;
  /// Association Accuracy (measures association quality)
  double assa = 0.0;
  /// Localization Accuracy (average IoU of true positives)
  double loca = 0.0;

  // -- KWANT-style tracking metrics --

  /// Average track continuity (1 = no breaks)
  double avg_track_continuity = 0.0;
  /// Average track purity (fraction dominated by single GT)
  double avg_track_purity = 0.0;
  /// Average target continuity
  double avg_target_continuity = 0.0;
  /// Average target purity
  double avg_target_purity = 0.0;
  /// Track probability of detection
  double track_pd = 0.0;
  /// Track false alarm rate
  double track_fa = 0.0;

  // -- Track quality metrics --

  /// Average length of computed tracks (in frames)
  double avg_track_length = 0.0;
  /// Average length of ground truth tracks (in frames)
  double avg_gt_track_length = 0.0;
  /// Average fraction of GT track covered by best matching computed track
  double track_completeness = 0.0;
  /// Average length of gaps within fragmented tracks
  double avg_gap_length = 0.0;

  // -- MaxN count metrics (per sequence and class, summed over sequences) --

  /// Sum over sequences and classes of |groundtruth MaxN - computed MaxN|
  double maxn_error = 0.0;
  /// Summed groundtruth MaxN (most objects of a class on any one frame)
  double maxn_truth = 0.0;
  /// Summed computed MaxN, counted from tracks labelled by weighted vote
  double maxn_computed = 0.0;
  /// (sequence, class) pairs with groundtruth present and nothing computed
  double maxn_missed = 0.0;
  /// (sequence, class) pairs with something computed and no groundtruth
  double maxn_phantom = 0.0;
  /// MaxN error with every object treated as one class
  double maxn_all_error = 0.0;
  /// Mean over (sequence, class) pairs of min( 1, error / max( truth, 1 ) )
  double maxn_rel_error = 0.0;
  /// (sequence, class) pairs with a non-zero MaxN on either side
  double maxn_pairs = 0.0;
  /// Pairs within the count tolerance, overall and near a groundtruth peak
  double maxn_passed = 0.0;
  /// maxn_passed / maxn_pairs
  double maxn_pass_rate = 0.0;

  // -- MaxN frame metrics: is the frame of the computed peak worth reviewing --

  /// (sequence, class) pairs with a non-zero groundtruth MaxN
  double maxn_truth_pairs = 0.0;
  /// Truth pairs whose proposed frame is within the margin of a truth peak
  double maxn_frame_hits = 0.0;
  /// maxn_frame_hits / maxn_truth_pairs
  double maxn_frame_hit_rate = 0.0;
  /// Mean share of the groundtruth MaxN in view near the proposed frame
  double maxn_frame_recall = 0.0;
  /// Mean seconds from the proposed frame to a truth peak, capped
  double maxn_frame_distance = 0.0;
  /// maxn_frame_weight of the frame miss rate plus the rest of maxn_rel_error
  double maxn_weighted_error = 0.0;
  /// The same three per sequence with every object treated as one class
  double maxn_all_frame_hit_rate = 0.0;
  double maxn_all_frame_recall = 0.0;
  double maxn_all_frame_distance = 0.0;

  // -- Normalized rates --

  /// Mostly tracked ratio (fraction of GT tracks)
  double mt_ratio = 0.0;
  /// Partially tracked ratio (fraction of GT tracks)
  double pt_ratio = 0.0;
  /// Mostly lost ratio (fraction of GT tracks)
  double ml_ratio = 0.0;
  /// False Alarms per Frame
  double faf = 0.0;

  // -- Classification metrics --

  /// Classification accuracy among true positives
  double classification_accuracy = 0.0;
  /// Mean AP across all classes with ground truth (true mAP; requires
  /// compute_per_class_metrics)
  double mean_ap = 0.0;

  // -- Additional statistics --

  /// Total number of ground truth objects
  double total_gt_objects = 0.0;
  /// Total number of computed detections
  double total_computed = 0.0;
  /// Total number of frames evaluated
  double total_frames = 0.0;
  /// Total unique ground truth track IDs
  double total_gt_tracks = 0.0;
  /// Total unique computed track IDs
  double total_computed_tracks = 0.0;

  // -- Per-class metrics (if enabled) --

  /// Per-class metric maps: class_name -> metric_name -> value
  std::map< std::string, std::map< std::string, double > > per_class_metrics;

  /// Populate the all_metrics map from individual fields
  void populate_all_metrics();
};

// ----------------------------------------------------------------------------
/// \brief One computed or groundtruth object's fate under the last matching
///
/// Identifiers are the ones read from the input, not the evaluator's internal
/// remapped keys, so a consumer can find the object again in its own data.
struct VIAME_EVALUATION_EXPORT match_record
{
  int sequence = 0;            ///< Index of the file pair the object came from
  std::string frame_name;      ///< Image or video identifier
  int frame_id = -1;           ///< Frame number as it appeared in the input
  std::string status;          ///< "tp", "fp" or "fn"
  int computed_id = -1;        ///< Computed track/detection id, -1 for a fn
  int gt_id = -1;              ///< Groundtruth track/detection id, -1 for a fp
  double iou = 0.0;            ///< Match overlap, 0 for fp and fn
  double confidence = 0.0;     ///< Computed confidence, 0 for a fn
  std::string computed_class;  ///< Empty for a fn
  std::string gt_class;        ///< Empty for a fp
};

// ----------------------------------------------------------------------------
/// \brief A single point on a precision-recall curve
struct VIAME_EVALUATION_EXPORT pr_curve_point
{
  double recall = 0.0;
  double precision = 0.0;
  double confidence = 0.0;  ///< Confidence threshold at this point
  double f1 = 0.0;          ///< F1 score at this point
  int tp = 0;               ///< True positives at this threshold
  int fp = 0;               ///< False positives at this threshold
  int fn = 0;               ///< False negatives at this threshold
};

// ----------------------------------------------------------------------------
/// \brief Precision-recall curve data for a single class or overall
struct VIAME_EVALUATION_EXPORT pr_curve_data
{
  std::string class_name;   ///< Class name (empty for overall curve)
  std::vector< pr_curve_point > points;
  double average_precision = 0.0;  ///< Area under the PR curve
  double max_f1 = 0.0;             ///< Maximum F1 score on the curve
  double best_threshold = 0.0;     ///< Confidence threshold at max F1
};

// ----------------------------------------------------------------------------
/// \brief Confusion matrix data
struct VIAME_EVALUATION_EXPORT confusion_matrix_data
{
  /// Ordered list of class names (row/column labels)
  std::vector< std::string > class_names;

  /// Matrix[i][j] = count of GT class i predicted as class j
  /// Last row/column is "background" (false negatives / false positives)
  std::vector< std::vector< int > > matrix;

  /// Normalized matrix (each row sums to 1.0)
  std::vector< std::vector< double > > normalized_matrix;

  /// Per-class accuracy (diagonal / row sum)
  std::map< std::string, double > per_class_accuracy;

  /// Overall accuracy (sum of diagonal / total)
  double overall_accuracy = 0.0;
};

// ----------------------------------------------------------------------------
/// \brief DET curve point (detection error tradeoff / detection ROC)
///
/// \note True negatives are undefined for object detection, so the x axis is
///       false alarms per frame (unbounded) rather than a false positive rate.
struct VIAME_EVALUATION_EXPORT roc_curve_point
{
  double false_alarms_per_frame = 0.0;  ///< FP / number of frames
  double true_positive_rate = 0.0;      ///< TP / (TP + FN) = recall = Pd
  double confidence = 0.0;
};

// ----------------------------------------------------------------------------
/// \brief DET curve data
struct VIAME_EVALUATION_EXPORT roc_curve_data
{
  std::string class_name;
  std::vector< roc_curve_point > points;

  /// Mean probability of detection over the observed false alarm range: the
  /// area under the curve normalized by the maximum false alarm rate, so it is
  /// bounded in [0, 1]. This is NOT a classification AUC.
  double mean_pd = 0.0;

  /// Highest false alarms per frame reached by the curve (its x extent)
  double max_false_alarms_per_frame = 0.0;
};

// ----------------------------------------------------------------------------
/// \brief Container for all plot data from an evaluation
struct VIAME_EVALUATION_EXPORT evaluation_plot_data
{
  /// Overall precision-recall curve
  pr_curve_data overall_pr_curve;

  /// Per-class precision-recall curves
  std::map< std::string, pr_curve_data > per_class_pr_curves;

  /// Confusion matrix
  confusion_matrix_data confusion_matrix;

  /// Overall ROC curve (detection operating characteristic)
  roc_curve_data overall_roc_curve;

  /// Per-class ROC curves
  std::map< std::string, roc_curve_data > per_class_roc_curves;

  /// KWANT-style track purity histogram data
  /// Bins: [0-10%, 10-20%, ..., 90-100%] -> count of tracks
  std::vector< int > track_purity_histogram;

  /// KWANT-style track continuity histogram
  std::vector< int > track_continuity_histogram;

  /// Track length distribution histogram
  std::map< int, int > track_length_histogram;  ///< length -> count

  /// IoU distribution histogram for true positives
  std::vector< int > iou_histogram;  ///< Bins of 0.05 from 0 to 1
};

// ----------------------------------------------------------------------------
/// \brief Main evaluation class for computing detection and tracking metrics
///
/// This class evaluates computed detections/tracks against ground truth files
/// and produces comprehensive metrics including:
/// - Standard detection metrics (precision, recall, F1, MCC, AP)
/// - MOT metrics (MOTA, MOTP, IDF1, ID switches, fragmentations)
/// - HOTA metrics (HOTA, DetA, AssA, LocA)
/// - KWANT-style metrics (continuity, purity, Pd, FA)
///
/// Supported input formats:
/// - VIAME CSV format
///
/// Example usage:
/// \code
/// viame::model_evaluator evaluator;
/// evaluator.set_config(config);
///
/// std::vector<std::string> computed_files = {"detections.csv"};
/// std::vector<std::string> groundtruth_files = {"groundtruth.csv"};
///
/// auto results = evaluator.evaluate(computed_files, groundtruth_files);
/// for (const auto& metric : results.all_metrics)
/// {
///   std::cout << metric.first << ": " << metric.second << std::endl;
/// }
/// \endcode
class VIAME_EVALUATION_EXPORT model_evaluator
{
public:
  /// Constructor
  model_evaluator();

  /// Destructor
  ~model_evaluator();

  /// Copy constructor (deleted - use move semantics)
  model_evaluator( const model_evaluator& ) = delete;

  /// Move constructor
  model_evaluator( model_evaluator&& ) noexcept;

  /// Copy assignment (deleted - use move semantics)
  model_evaluator& operator=( const model_evaluator& ) = delete;

  /// Move assignment
  model_evaluator& operator=( model_evaluator&& ) noexcept;

  /// \brief Set the evaluation configuration
  /// \param config Configuration options for evaluation
  void set_config( const evaluation_config& config );

  /// \brief Get the current evaluation configuration
  /// \returns Current configuration
  evaluation_config get_config() const;

  /// \brief Evaluate computed detections/tracks against ground truth
  ///
  /// This is the main evaluation function. It reads the input files,
  /// matches computed detections to ground truth, and computes all
  /// configured metrics.
  ///
  /// \param computed_files Vector of paths to computed detection/track files
  /// \param groundtruth_files Vector of paths to ground truth files
  /// \returns evaluation_results containing all computed metrics
  ///
  /// \note Files are paired by index - computed_files[i] is evaluated against
  ///       groundtruth_files[i]. The vectors must have the same size.
  evaluation_results evaluate(
    const std::vector< std::string >& computed_files,
    const std::vector< std::string >& groundtruth_files );

  /// \brief Re-evaluate data already loaded by evaluate(), at a different
  /// confidence threshold and optionally restricted to a single class.
  ///
  /// A threshold sweep asks the same question a hundred times over, so this
  /// exists to avoid re-parsing the inputs each time: evaluate() loads once
  /// and this filters the loaded copy.
  ///
  /// \param confidence_threshold Minimum confidence for computed detections
  /// \param class_filter Score only this class, both sides, if non-empty
  /// \returns evaluation_results for the filtered subset
  evaluation_results evaluate_loaded(
    double confidence_threshold,
    const std::string& class_filter = std::string() );

  /// \brief Get the results as a simple string-to-double map
  ///
  /// Convenience function that returns just the all_metrics map from
  /// the evaluation results.
  ///
  /// \param computed_files Vector of paths to computed detection/track files
  /// \param groundtruth_files Vector of paths to ground truth files
  /// \returns Map of metric names to values
  std::map< std::string, double > evaluate_to_map(
    const std::vector< std::string >& computed_files,
    const std::vector< std::string >& groundtruth_files );

  // -------------------------------------------------------------------------
  // Plotting data generation
  // -------------------------------------------------------------------------

  /// \brief Generate all plot data from the current evaluation
  ///
  /// Must be called after evaluate(). Generates PR curves, confusion matrix,
  /// ROC curves, and histogram data.
  ///
  /// \returns Container with all plot data
  evaluation_plot_data generate_plot_data();

  /// \brief Every object's status under the most recent matching
  ///
  /// Reflects whichever of evaluate() or evaluate_loaded() ran last, so a
  /// sweep must call this before moving to its next threshold if it wants
  /// that threshold's assignments.
  ///
  /// \returns One record per matched pair, false positive and false negative
  std::vector< match_record > get_matches() const;

  /// \brief Generate precision-recall curve for overall detections
  ///
  /// One point is emitted per distinct confidence value, in descending
  /// confidence order.
  ///
  /// \returns PR curve data with points sorted by increasing recall
  pr_curve_data generate_pr_curve();

  /// \brief Generate per-class precision-recall curves
  /// \returns Map of class name to PR curve data
  std::map< std::string, pr_curve_data > generate_per_class_pr_curves();

  /// \brief Generate confusion matrix from matched detections
  /// \returns Confusion matrix with class labels and counts
  confusion_matrix_data generate_confusion_matrix();

  /// \brief Generate the detection ROC / DET curve (Pd vs false alarms/frame)
  /// \returns DET curve data
  roc_curve_data generate_roc_curve();

  // -------------------------------------------------------------------------
  // Plot data export functions
  // -------------------------------------------------------------------------

  /// \brief Export PR curve data to CSV file
  /// \param curve The PR curve data to export
  /// \param filepath Output file path
  /// \returns true on success
  static bool export_pr_curve_csv( const pr_curve_data& curve,
                                   const std::string& filepath );

  /// \brief Export confusion matrix to CSV file
  /// \param matrix The confusion matrix to export
  /// \param filepath Output file path
  /// \returns true on success
  static bool export_confusion_matrix_csv( const confusion_matrix_data& matrix,
                                           const std::string& filepath );

  /// \brief Export all plot data to a directory
  ///
  /// Creates multiple files:
  /// - pr_curve_overall.csv
  /// - pr_curve_<class>.csv for each class
  /// - confusion_matrix.csv
  /// - roc_curve_overall.csv
  /// - histograms.csv
  ///
  /// \param plot_data The plot data to export
  /// \param output_dir Directory to write files to
  /// \returns true on success
  static bool export_plot_data( const evaluation_plot_data& plot_data,
                                const std::string& output_dir );

  /// \brief Export plot data to JSON format
  /// \param plot_data The plot data to export
  /// \param filepath Output JSON file path
  /// \returns true on success
  static bool export_plot_data_json( const evaluation_plot_data& plot_data,
                                     const std::string& filepath );

private:
  class priv;
  std::unique_ptr< priv > d;
};

// ----------------------------------------------------------------------------
/// \brief Convenience function to evaluate models without creating an evaluator
///
/// This function creates a temporary model_evaluator with the given config
/// and returns the results as a map.
///
/// \param computed_files Vector of paths to computed detection/track files
/// \param groundtruth_files Vector of paths to ground truth files
/// \param config Evaluation configuration (optional, uses defaults if not provided)
/// \returns Map of metric names to values
VIAME_EVALUATION_EXPORT
std::map< std::string, double > evaluate_models(
  const std::vector< std::string >& computed_files,
  const std::vector< std::string >& groundtruth_files,
  const evaluation_config& config = evaluation_config() );

} // namespace viame

#endif // VIAME_EVALUATION_EVALUATE_MODELS_H
