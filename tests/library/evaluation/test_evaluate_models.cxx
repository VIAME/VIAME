/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#include <gtest/gtest.h>

#include <viame/evaluation/evaluate_models.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// =============================================================================
// Test fixture: writes VIAME CSV files to a scratch directory
// =============================================================================

class evaluate_models_test : public ::testing::Test
{
protected:
  void SetUp() override
  {
    m_dir = fs::temp_directory_path() /
            ( "viame_eval_test_" +
              std::to_string( reinterpret_cast< uintptr_t >( this ) ) );
    fs::create_directories( m_dir );
  }

  void TearDown() override
  {
    std::error_code ec;
    fs::remove_all( m_dir, ec );
  }

  /// One VIAME CSV row
  struct row
  {
    int track_id;
    int frame_id;
    double x1, y1, x2, y2;
    double confidence;
    std::string class_name;
  };

  /// Write rows to a VIAME CSV and return its path
  std::string write_csv( const std::string& name,
                         const std::vector< row >& rows,
                         double fps = 0.0 )
  {
    const std::string path = ( m_dir / name ).string();

    std::ofstream file( path );
    file << "# 1: Detection or Track Id, 2: Video or Image String, "
         << "3: Frame Number, 4-7: Bounding Box, 8: Confidence, "
         << "9: Length, 10+: Class name / score pairs\n";
    if( fps > 0.0 )
    {
      file << "# metadata, fps: " << fps << "\n";
    }

    for( const auto& r : rows )
    {
      file << r.track_id << ","
           << "frame_" << r.frame_id << ".png,"
           << r.frame_id << ","
           << r.x1 << "," << r.y1 << "," << r.x2 << "," << r.y2 << ","
           << r.confidence << ",0,"
           << r.class_name << "," << r.confidence << "\n";
    }

    return path;
  }

  /// count same-class tracks, each with a state on every frame first..last
  static std::vector< row > school( int count, int first, int last,
                                    const std::string& class_name = "fish",
                                    int first_track = 1 )
  {
    std::vector< row > rows;
    for( int i = 0; i < count; ++i )
    {
      for( int frame = first; frame <= last; ++frame )
      {
        rows.push_back( { first_track + i, frame, 10.0 + 50 * ( first_track + i ),
                          10, 30.0 + 50 * ( first_track + i ), 30, 0.9,
                          class_name } );
      }
    }
    return rows;
  }

  /// A box that overlaps the given box exactly (IoU of 1)
  static row box( int track_id, int frame_id, double confidence,
                  const std::string& class_name = "fish",
                  double x = 10 )
  {
    return { track_id, frame_id, x, 10, x + 20, 30, confidence, class_name };
  }

  viame::evaluation_results evaluate(
    const std::vector< std::string >& computed,
    const std::vector< std::string >& truth,
    const viame::evaluation_config& config = viame::evaluation_config() )
  {
    viame::model_evaluator evaluator;
    evaluator.set_config( config );
    return evaluator.evaluate( computed, truth );
  }

  fs::path m_dir;
};

// =============================================================================
// Average precision
// =============================================================================

// A perfect detector scores an AP of one, and AP agrees with AP@50 at the
// default IoU threshold (both use confidence-ordered, all-point interpolation)
TEST_F( evaluate_models_test, ap_perfect_detector )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0 ), box( 2, 1, 1.0 ), box( 3, 2, 1.0 ) } );
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9 ), box( 2, 1, 0.8 ), box( 3, 2, 0.7 ) } );

  auto results = evaluate( { computed }, { truth } );

  EXPECT_DOUBLE_EQ( 3.0, results.true_positives );
  EXPECT_DOUBLE_EQ( 0.0, results.false_positives );
  EXPECT_DOUBLE_EQ( 0.0, results.false_negatives );
  EXPECT_NEAR( 1.0, results.average_precision, 1e-9 );
  EXPECT_NEAR( results.ap50, results.average_precision, 1e-9 );
}

// Hand-computed AP: two of three detections are true positives, and the
// false positive outranks the second true positive.
//
// Ordered by confidence: TP(0.9), FP(0.8), TP(0.7)
//   after 1: precision 1/1 = 1.000, recall 1/2 = 0.5
//   after 2: precision 1/2 = 0.500, recall 1/2 = 0.5
//   after 3: precision 2/3 = 0.667, recall 2/2 = 1.0
// Interpolating precision right to left gives [1.0, 0.667, 0.667], so
// AP = 1.0 * 0.5 + 0.667 * 0.0 + 0.667 * 0.5 = 0.8333...
TEST_F( evaluate_models_test, ap_hand_computed )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0 ), box( 2, 1, 1.0 ) } );
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9 ),                     // true positive
    { 2, 0, 500, 500, 520, 520, 0.8, "fish" },  // false positive, no overlap
    box( 3, 1, 0.7 ) } );                 // true positive

  auto results = evaluate( { computed }, { truth } );

  EXPECT_DOUBLE_EQ( 2.0, results.true_positives );
  EXPECT_DOUBLE_EQ( 1.0, results.false_positives );
  EXPECT_NEAR( 0.5 + ( 2.0 / 3.0 ) * 0.5, results.average_precision, 1e-9 );
}

// AP@[0.5:0.95] must average all ten thresholds including 0.95. A float
// accumulation loop silently drops the last, strictest one.
TEST_F( evaluate_models_test, ap50_95_includes_strictest_threshold )
{
  // A box offset far enough that IoU is high but below 0.95
  auto truth = write_csv( "truth.csv", { { 1, 0, 0, 0, 100, 100, 1.0, "fish" } } );
  auto computed = write_csv( "computed.csv", { { 1, 0, 4, 0, 104, 100, 0.9, "fish" } } );

  auto results = evaluate( { computed }, { truth } );

  // IoU here is 96/104 = 0.923, so AP is one at every threshold up to 0.90 and
  // zero at 0.95. Averaging ten thresholds gives 0.9; averaging only the nine
  // up to 0.90 would wrongly give 1.0.
  EXPECT_NEAR( 1.0, results.ap50, 1e-9 );
  EXPECT_NEAR( 0.9, results.ap50_95, 1e-9 );
}

// =============================================================================
// Per-class metrics
// =============================================================================

// Per-class AP must be reported, and mean AP must be the mean of those values
// (not a mean of F1 scores, and not silently skipping zero-AP classes)
TEST_F( evaluate_models_test, per_class_ap_and_mean_ap )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0, "fish" ),
    box( 2, 1, 1.0, "fish" ),
    box( 3, 2, 1.0, "crab" ) } );

  // Every fish is found; the crab is missed entirely
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9, "fish" ),
    box( 2, 1, 0.8, "fish" ) } );

  viame::evaluation_config config;
  config.compute_per_class_metrics = true;

  auto results = evaluate( { computed }, { truth }, config );

  ASSERT_EQ( 1u, results.per_class_metrics.count( "fish" ) );
  ASSERT_EQ( 1u, results.per_class_metrics.count( "crab" ) );

  const auto& fish = results.per_class_metrics.at( "fish" );
  const auto& crab = results.per_class_metrics.at( "crab" );

  ASSERT_EQ( 1u, fish.count( "average_precision" ) );
  ASSERT_EQ( 1u, crab.count( "average_precision" ) );

  EXPECT_NEAR( 1.0, fish.at( "average_precision" ), 1e-9 );
  EXPECT_NEAR( 0.0, crab.at( "average_precision" ), 1e-9 );

  // The wholly missed class must drag the mean down, not be dropped from it
  EXPECT_NEAR( 0.5, results.mean_ap, 1e-9 );
}

// =============================================================================
// Ground truth handling
// =============================================================================

// The confidence threshold applies to computed detections only. Ground truth
// routinely carries a placeholder confidence, and filtering it would delete
// false negatives and inflate recall.
TEST_F( evaluate_models_test, confidence_threshold_never_filters_ground_truth )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 0.0 ), box( 2, 1, 0.0 ), box( 3, 2, 0.0 ) } );
  auto computed = write_csv( "computed.csv", { box( 1, 0, 0.9 ) } );

  viame::evaluation_config config;
  config.confidence_threshold = 0.5;

  auto results = evaluate( { computed }, { truth }, config );

  EXPECT_DOUBLE_EQ( 3.0, results.total_gt_objects );
  EXPECT_DOUBLE_EQ( 1.0, results.true_positives );
  EXPECT_DOUBLE_EQ( 2.0, results.false_negatives );
  EXPECT_NEAR( 1.0 / 3.0, results.recall, 1e-9 );
}

// =============================================================================
// Multiple sequences
// =============================================================================

// Frame and track IDs repeat across sequences. Scoring two file pairs must not
// match one sequence's detections against another's ground truth.
TEST_F( evaluate_models_test, sequences_do_not_share_frame_ids )
{
  auto truth_a = write_csv( "truth_a.csv", { box( 1, 0, 1.0 ) } );
  auto computed_a = write_csv( "computed_a.csv", { box( 1, 0, 0.9 ) } );

  // Same frame numbers and track IDs, but boxes nowhere near sequence A's
  auto truth_b = write_csv( "truth_b.csv", {
    { 1, 0, 500, 500, 520, 520, 1.0, "fish" } } );
  auto computed_b = write_csv( "computed_b.csv", {
    { 1, 0, 500, 500, 520, 520, 0.9, "fish" } } );

  auto results = evaluate( { computed_a, computed_b }, { truth_a, truth_b } );

  // Each sequence matches within itself: two frames, two true positives, and
  // no cross-sequence false positives or negatives
  EXPECT_DOUBLE_EQ( 2.0, results.total_frames );
  EXPECT_DOUBLE_EQ( 2.0, results.true_positives );
  EXPECT_DOUBLE_EQ( 0.0, results.false_positives );
  EXPECT_DOUBLE_EQ( 0.0, results.false_negatives );
}

// =============================================================================
// Matthews correlation coefficient
// =============================================================================

// MCC is approximated from precision and recall, since true negatives are
// undefined for detection. A perfect detector scores one; substituting TN = 0
// into the textbook formula would instead yield a negative value here.
TEST_F( evaluate_models_test, mcc_is_positive_for_a_good_detector )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0 ), box( 2, 1, 1.0 ), box( 3, 2, 1.0 ) } );
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9 ), box( 2, 1, 0.8 ), box( 3, 2, 0.7 ) } );

  auto results = evaluate( { computed }, { truth } );

  EXPECT_NEAR( 1.0, results.mcc, 1e-9 );
}

TEST_F( evaluate_models_test, mcc_matches_precision_recall_approximation )
{
  auto truth = write_csv( "truth.csv", { box( 1, 0, 1.0 ), box( 2, 1, 1.0 ) } );
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9 ),                            // true positive
    { 2, 0, 500, 500, 520, 520, 0.8, "fish" } }  // false positive
  );

  auto results = evaluate( { computed }, { truth } );

  const double p = results.precision;  // 1 / 2
  const double r = results.recall;     // 1 / 2
  const double expected = std::sqrt( p * r ) -
                          std::sqrt( ( 1.0 - p ) * ( 1.0 - r ) );

  EXPECT_NEAR( expected, results.mcc, 1e-9 );
  EXPECT_NEAR( 0.0, results.mcc, 1e-9 );
}

// =============================================================================
// Plot generation
// =============================================================================

// A frame holding ground truth but no detections at all is absent from the
// computed frame index; generating a confusion matrix must tolerate that
// rather than throwing out of a map lookup.
TEST_F( evaluate_models_test, plots_survive_a_frame_with_no_detections )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0 ), box( 2, 1, 1.0 ), box( 3, 2, 1.0 ) } );

  // Nothing at all on frame 1
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9 ), box( 3, 2, 0.7 ) } );

  viame::model_evaluator evaluator;
  auto results = evaluator.evaluate( { computed }, { truth } );

  EXPECT_DOUBLE_EQ( 1.0, results.false_negatives );

  viame::evaluation_plot_data plot_data;
  ASSERT_NO_THROW( plot_data = evaluator.generate_plot_data() );

  EXPECT_FALSE( plot_data.confusion_matrix.class_names.empty() );
  EXPECT_FALSE( plot_data.overall_pr_curve.points.empty() );
}

// The detection ROC plots false alarms per frame, which is unbounded, so its
// summary statistic is the area normalized by that range and must stay in [0, 1]
TEST_F( evaluate_models_test, roc_curve_mean_pd_is_normalized )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0 ), box( 2, 1, 1.0 ) } );

  // Two hits plus four false alarms spread over two frames
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9 ),
    box( 2, 1, 0.8 ),
    { 3, 0, 200, 200, 220, 220, 0.7, "fish" },
    { 4, 0, 300, 300, 320, 320, 0.6, "fish" },
    { 5, 1, 400, 400, 420, 420, 0.5, "fish" },
    { 6, 1, 500, 500, 520, 520, 0.4, "fish" } } );

  viame::model_evaluator evaluator;
  evaluator.evaluate( { computed }, { truth } );

  const auto roc = evaluator.generate_roc_curve();

  ASSERT_FALSE( roc.points.empty() );

  // Four false alarms over two frames
  EXPECT_NEAR( 2.0, roc.max_false_alarms_per_frame, 1e-9 );

  // The curve is anchored at the origin
  EXPECT_NEAR( 0.0, roc.points.front().false_alarms_per_frame, 1e-9 );
  EXPECT_NEAR( 0.0, roc.points.front().true_positive_rate, 1e-9 );

  EXPECT_GE( roc.mean_pd, 0.0 );
  EXPECT_LE( roc.mean_pd, 1.0 );
}

// Track purity and continuity histograms are populated, not left as zeros
TEST_F( evaluate_models_test, track_histograms_are_populated )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0 ), box( 1, 1, 1.0 ), box( 1, 2, 1.0 ) } );
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9 ), box( 1, 1, 0.9 ), box( 1, 2, 0.9 ) } );

  viame::model_evaluator evaluator;
  evaluator.evaluate( { computed }, { truth } );

  const auto plot_data = evaluator.generate_plot_data();

  auto total = []( const std::vector< int >& histogram )
  {
    int sum = 0;
    for( int count : histogram )
    {
      sum += count;
    }
    return sum;
  };

  // One computed track, perfectly pure and continuous, so it lands in the top
  // bin of both histograms
  EXPECT_EQ( 1, total( plot_data.track_purity_histogram ) );
  EXPECT_EQ( 1, total( plot_data.track_continuity_histogram ) );
  EXPECT_EQ( 1, plot_data.track_purity_histogram.back() );
  EXPECT_EQ( 1, plot_data.track_continuity_histogram.back() );
}

// =============================================================================
// Degenerate inputs
// =============================================================================

TEST_F( evaluate_models_test, empty_inputs_do_not_divide_by_zero )
{
  auto truth = write_csv( "truth.csv", {} );
  auto computed = write_csv( "computed.csv", {} );

  viame::model_evaluator evaluator;
  auto results = evaluator.evaluate( { computed }, { truth } );

  EXPECT_DOUBLE_EQ( 0.0, results.true_positives );
  EXPECT_DOUBLE_EQ( 0.0, results.precision );
  EXPECT_DOUBLE_EQ( 0.0, results.recall );
  EXPECT_TRUE( std::isfinite( results.average_precision ) );
  EXPECT_TRUE( std::isfinite( results.mcc ) );

  ASSERT_NO_THROW( evaluator.generate_plot_data() );
}

TEST_F( evaluate_models_test, detections_with_no_ground_truth_are_all_false_positives )
{
  auto truth = write_csv( "truth.csv", {} );
  auto computed = write_csv( "computed.csv", { box( 1, 0, 0.9 ), box( 2, 1, 0.8 ) } );

  auto results = evaluate( { computed }, { truth } );

  EXPECT_DOUBLE_EQ( 0.0, results.true_positives );
  EXPECT_DOUBLE_EQ( 2.0, results.false_positives );
  EXPECT_DOUBLE_EQ( 0.0, results.average_precision );
  EXPECT_TRUE( std::isfinite( results.mcc ) );
}

// =============================================================================
// MaxN count metrics
// =============================================================================

// A computed track counts on the frames between its states; groundtruth is
// counted only where it is annotated
TEST_F( evaluate_models_test, maxn_fills_track_gaps )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0 ), box( 1, 1, 1.0 ), box( 1, 2, 1.0 ), box( 1, 3, 1.0 ),
    box( 1, 4, 1.0 ), box( 2, 2, 1.0, "fish", 100 ) } );
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9 ), box( 1, 4, 0.9 ), box( 2, 2, 0.8, "fish", 100 ) } );

  auto filled = evaluate( { computed }, { truth } );

  EXPECT_DOUBLE_EQ( 2.0, filled.maxn_truth );
  EXPECT_DOUBLE_EQ( 2.0, filled.maxn_computed );
  EXPECT_DOUBLE_EQ( 0.0, filled.maxn_error );
  EXPECT_DOUBLE_EQ( 0.0, filled.maxn_all_error );
  EXPECT_DOUBLE_EQ( 0.0, filled.all_metrics.at( "maxn_error" ) );

  viame::evaluation_config config;
  config.maxn_fill_gaps = false;
  auto unfilled = evaluate( { computed }, { truth }, config );

  EXPECT_DOUBLE_EQ( 2.0, unfilled.maxn_truth );
  EXPECT_DOUBLE_EQ( 1.0, unfilled.maxn_computed );
  EXPECT_DOUBLE_EQ( 1.0, unfilled.maxn_error );
  EXPECT_DOUBLE_EQ( 1.0, unfilled.all_metrics.at( "maxn_error" ) );

  // A gap in a groundtruth track is not filled
  auto gappy_truth = write_csv( "gappy_truth.csv", {
    box( 1, 0, 1.0 ), box( 1, 4, 1.0 ), box( 2, 2, 1.0, "fish", 100 ) } );
  auto gappy = evaluate( { computed }, { gappy_truth } );

  EXPECT_DOUBLE_EQ( 1.0, gappy.maxn_truth );
  EXPECT_DOUBLE_EQ( 2.0, gappy.maxn_computed );
  EXPECT_DOUBLE_EQ( 1.0, gappy.maxn_error );
}

// A track carries one label, the class with the largest summed score, and is
// counted under it on every frame
TEST_F( evaluate_models_test, maxn_labels_tracks_by_weighted_vote )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0, "fish" ), box( 1, 1, 1.0, "fish" ), box( 1, 2, 1.0, "fish" ),
    box( 2, 0, 1.0, "crab", 100 ), box( 2, 1, 1.0, "crab", 100 ),
    box( 2, 2, 1.0, "crab", 100 ) } );

  // Track 1: fish 0.9 outweighs weed 0.3 + 0.3 despite fewer states.
  // Track 2: crab 0.4 + 0.4 outweighs fish 0.7.
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9, "fish" ), box( 1, 1, 0.3, "weed" ), box( 1, 2, 0.3, "weed" ),
    box( 2, 0, 0.4, "crab", 100 ), box( 2, 1, 0.7, "fish", 100 ),
    box( 2, 2, 0.4, "crab", 100 ) } );

  viame::evaluation_config config;
  config.compute_per_class_metrics = true;
  auto results = evaluate( { computed }, { truth }, config );

  EXPECT_DOUBLE_EQ( 2.0, results.maxn_truth );
  EXPECT_DOUBLE_EQ( 2.0, results.maxn_computed );
  EXPECT_DOUBLE_EQ( 0.0, results.maxn_error );
  EXPECT_DOUBLE_EQ( 0.0, results.maxn_missed );
  EXPECT_DOUBLE_EQ( 0.0, results.maxn_phantom );

  const auto& fish = results.per_class_metrics.at( "fish" );
  const auto& crab = results.per_class_metrics.at( "crab" );
  const auto& weed = results.per_class_metrics.at( "weed" );
  EXPECT_DOUBLE_EQ( 1.0, fish.at( "maxn_truth" ) );
  EXPECT_DOUBLE_EQ( 1.0, fish.at( "maxn_computed" ) );
  EXPECT_DOUBLE_EQ( 0.0, fish.at( "maxn_error" ) );
  EXPECT_DOUBLE_EQ( 1.0, crab.at( "maxn_computed" ) );
  EXPECT_DOUBLE_EQ( 0.0, weed.at( "maxn_truth" ) );
  EXPECT_DOUBLE_EQ( 0.0, weed.at( "maxn_computed" ) );
}

// MaxN is taken per sequence and summed: pooling these two sequences would
// hide both errors (five fish against five)
TEST_F( evaluate_models_test, maxn_is_per_sequence )
{
  auto truth_a = write_csv( "truth_a.csv", {
    box( 1, 0, 1.0 ), box( 2, 0, 1.0, "fish", 100 ) } );
  auto truth_b = write_csv( "truth_b.csv", {
    box( 1, 0, 1.0 ), box( 2, 0, 1.0, "fish", 100 ),
    box( 3, 0, 1.0, "fish", 200 ) } );
  auto computed_a = write_csv( "computed_a.csv", {
    box( 1, 0, 0.9 ), box( 2, 0, 0.9, "fish", 100 ),
    box( 3, 0, 0.9, "fish", 200 ) } );
  auto computed_b = write_csv( "computed_b.csv", {
    box( 1, 0, 0.9 ), box( 2, 0, 0.9, "fish", 100 ) } );

  viame::evaluation_config config;
  config.compute_per_class_metrics = true;
  auto results = evaluate( { computed_a, computed_b }, { truth_a, truth_b },
                           config );

  EXPECT_DOUBLE_EQ( 5.0, results.maxn_truth );
  EXPECT_DOUBLE_EQ( 5.0, results.maxn_computed );
  EXPECT_DOUBLE_EQ( 2.0, results.maxn_error );
  EXPECT_DOUBLE_EQ( 2.0, results.maxn_all_error );
  EXPECT_DOUBLE_EQ( 2.0, results.per_class_metrics.at( "fish" ).at( "maxn_error" ) );
  EXPECT_DOUBLE_EQ( 5.0, results.per_class_metrics.at( "fish" ).at( "maxn_truth" ) );
}

// A class present in only one of the two files is missed or phantom, and the
// class-agnostic error ignores the labels altogether
TEST_F( evaluate_models_test, maxn_missed_and_phantom_classes )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0, "fish" ), box( 2, 0, 1.0, "crab", 100 ),
    box( 3, 0, 1.0, "crab", 200 ) } );
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9, "fish" ), box( 2, 0, 0.9, "weed", 100 ),
    box( 3, 0, 0.9, "weed", 200 ), box( 4, 0, 0.9, "weed", 300 ) } );

  viame::evaluation_config config;
  config.compute_per_class_metrics = true;
  auto results = evaluate( { computed }, { truth }, config );

  EXPECT_DOUBLE_EQ( 3.0, results.maxn_truth );
  EXPECT_DOUBLE_EQ( 4.0, results.maxn_computed );
  EXPECT_DOUBLE_EQ( 5.0, results.maxn_error );
  EXPECT_DOUBLE_EQ( 1.0, results.maxn_missed );
  EXPECT_DOUBLE_EQ( 1.0, results.maxn_phantom );
  EXPECT_DOUBLE_EQ( 1.0, results.maxn_all_error );
  EXPECT_DOUBLE_EQ( 2.0, results.per_class_metrics.at( "crab" ).at( "maxn_error" ) );
  EXPECT_DOUBLE_EQ( 3.0, results.per_class_metrics.at( "weed" ).at( "maxn_error" ) );

  // Synonyms are applied before counting, so the renamed class lines up
  config.label_synonyms["weed"] = "crab";
  auto mapped = evaluate( { computed }, { truth }, config );

  EXPECT_DOUBLE_EQ( 1.0, mapped.maxn_error );
  EXPECT_DOUBLE_EQ( 0.0, mapped.maxn_missed );
  EXPECT_DOUBLE_EQ( 0.0, mapped.maxn_phantom );
}

// Classes outside the MaxN class lists are dropped from both sides
TEST_F( evaluate_models_test, maxn_class_lists )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0, "fish" ), box( 2, 0, 1.0, "crab", 100 ),
    box( 3, 0, 1.0, "unknown", 200 ) } );
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9, "fish" ), box( 2, 0, 0.9, "unknown", 100 ),
    box( 3, 0, 0.9, "unknown", 300 ) } );

  viame::evaluation_config config;
  auto everything = evaluate( { computed }, { truth }, config );
  EXPECT_DOUBLE_EQ( 3.0, everything.maxn_truth );
  EXPECT_DOUBLE_EQ( 3.0, everything.maxn_truth_pairs );
  EXPECT_DOUBLE_EQ( 2.0, everything.maxn_error );

  config.maxn_ignore_classes = { "unknown" };
  auto ignored = evaluate( { computed }, { truth }, config );
  EXPECT_DOUBLE_EQ( 2.0, ignored.maxn_truth );
  EXPECT_DOUBLE_EQ( 1.0, ignored.maxn_computed );
  EXPECT_DOUBLE_EQ( 2.0, ignored.maxn_truth_pairs );
  EXPECT_DOUBLE_EQ( 1.0, ignored.maxn_missed );
  EXPECT_DOUBLE_EQ( 0.0, ignored.maxn_phantom );
  // The fish is found and counted, the crab neither: half of each part
  EXPECT_NEAR( 0.5, ignored.maxn_weighted_error, 1e-9 );
  config.maxn_frame_weight = 1.0;
  EXPECT_NEAR( 0.5, evaluate( { computed }, { truth }, config ).maxn_weighted_error, 1e-9 );
  config.maxn_frame_weight = 2.0 / 3.0;

  config.maxn_classes = { "fish", "unknown" };
  auto listed = evaluate( { computed }, { truth }, config );
  EXPECT_DOUBLE_EQ( 1.0, listed.maxn_truth );
  EXPECT_DOUBLE_EQ( 1.0, listed.maxn_truth_pairs );
  EXPECT_DOUBLE_EQ( 0.0, listed.maxn_error );
  EXPECT_DOUBLE_EQ( 1.0, listed.maxn_frame_hits );
}

// A pair passes on the right count at the right time; the same count reached
// only away from the groundtruth peak does not
TEST_F( evaluate_models_test, maxn_pass_needs_count_near_truth_peak )
{
  auto truth = write_csv( "truth.csv", school( 3, 10, 12 ) );

  auto on_time = evaluate( { write_csv( "c0.csv", school( 3, 10, 12 ) ) },
                           { truth } );
  EXPECT_DOUBLE_EQ( 1.0, on_time.maxn_pairs );
  EXPECT_DOUBLE_EQ( 1.0, on_time.maxn_passed );
  EXPECT_DOUBLE_EQ( 1.0, on_time.maxn_pass_rate );
  EXPECT_DOUBLE_EQ( 0.0, on_time.maxn_rel_error );
  EXPECT_DOUBLE_EQ( 1.0, on_time.all_metrics.at( "maxn_pass_rate" ) );
  EXPECT_DOUBLE_EQ( 1.0, on_time.all_metrics.at( "maxn_pairs" ) );

  // Default margin is 1 s at the fallback 5 fps: frames 5 to 17
  auto near = evaluate( { write_csv( "c1.csv", school( 3, 17, 19 ) ) },
                        { truth } );
  EXPECT_DOUBLE_EQ( 0.0, near.maxn_error );
  EXPECT_DOUBLE_EQ( 1.0, near.maxn_passed );

  auto late = write_csv( "c2.csv", school( 3, 18, 20 ) );
  auto far = evaluate( { late }, { truth } );
  EXPECT_DOUBLE_EQ( 0.0, far.maxn_error );
  EXPECT_DOUBLE_EQ( 0.0, far.maxn_rel_error );
  EXPECT_DOUBLE_EQ( 1.0, far.maxn_pairs );
  EXPECT_DOUBLE_EQ( 0.0, far.maxn_passed );
  EXPECT_DOUBLE_EQ( 0.0, far.maxn_pass_rate );

  auto early = evaluate( { write_csv( "c3.csv", school( 3, 2, 4 ) ) },
                         { truth } );
  EXPECT_DOUBLE_EQ( 0.0, early.maxn_passed );

  viame::evaluation_config config;
  config.maxn_time_margin = 2.0;
  EXPECT_DOUBLE_EQ( 1.0, evaluate( { late }, { truth }, config ).maxn_passed );

  // The gap of a filled track counts toward the peak-time check
  auto gappy = school( 3, 0, 0 );
  for( const auto& r : school( 3, 20, 20 ) ) { gappy.push_back( r ); }
  auto filled = write_csv( "c4.csv", gappy );
  EXPECT_DOUBLE_EQ( 1.0, evaluate( { filled }, { truth } ).maxn_passed );

  config = viame::evaluation_config();
  config.maxn_fill_gaps = false;
  EXPECT_DOUBLE_EQ( 0.0, evaluate( { filled }, { truth }, config ).maxn_passed );

  // With a frame list the filled gap still counts on the surviving peak frame
  config = viame::evaluation_config();
  config.frame_whitelist = { "frame_0.png", "frame_10.png", "frame_20.png" };
  auto listed = evaluate( { filled }, { truth }, config );
  EXPECT_DOUBLE_EQ( 3.0, listed.maxn_truth );
  EXPECT_DOUBLE_EQ( 1.0, listed.maxn_passed );
}

// A much higher computed peak elsewhere fails although the count at the
// groundtruth peak is right, and its relative error is capped at 1
TEST_F( evaluate_models_test, maxn_pass_fails_on_higher_peak_elsewhere )
{
  auto truth = write_csv( "truth.csv", school( 3, 10, 12 ) );

  auto rows = school( 3, 10, 12 );
  for( const auto& r : school( 8, 30, 32, "fish", 100 ) ) { rows.push_back( r ); }
  auto results = evaluate( { write_csv( "computed.csv", rows ) }, { truth } );

  EXPECT_DOUBLE_EQ( 8.0, results.maxn_computed );
  EXPECT_DOUBLE_EQ( 5.0, results.maxn_error );
  EXPECT_DOUBLE_EQ( 1.0, results.maxn_rel_error );
  EXPECT_DOUBLE_EQ( 1.0, results.maxn_pairs );
  EXPECT_DOUBLE_EQ( 0.0, results.maxn_passed );
}

// The tolerance is floor( 0.2 * truth ): one either way at 5, exact at 4
TEST_F( evaluate_models_test, maxn_pass_tolerance_scales_with_truth )
{
  auto truth5 = write_csv( "truth5.csv", school( 5, 0, 2 ) );
  auto truth4 = write_csv( "truth4.csv", school( 4, 0, 2 ) );

  auto count = [&]( int n ) {
    return write_csv( "c" + std::to_string( n ) + ".csv", school( n, 0, 2 ) );
  };

  viame::evaluation_config config;
  config.compute_per_class_metrics = true;

  auto at5 = evaluate( { count( 4 ), count( 6 ), count( 3 ), count( 7 ) },
                       { truth5, truth5, truth5, truth5 }, config );
  EXPECT_DOUBLE_EQ( 4.0, at5.maxn_pairs );
  EXPECT_DOUBLE_EQ( 2.0, at5.maxn_passed );
  EXPECT_DOUBLE_EQ( 0.5, at5.maxn_pass_rate );
  EXPECT_NEAR( ( 0.2 + 0.2 + 0.4 + 0.4 ) / 4, at5.maxn_rel_error, 1e-12 );

  const auto& fish = at5.per_class_metrics.at( "fish" );
  EXPECT_DOUBLE_EQ( 4.0, fish.at( "maxn_pairs" ) );
  EXPECT_DOUBLE_EQ( 2.0, fish.at( "maxn_passed" ) );
  EXPECT_DOUBLE_EQ( 0.5, fish.at( "maxn_pass_rate" ) );
  EXPECT_NEAR( 0.3, fish.at( "maxn_rel_error" ), 1e-12 );

  auto at4 = evaluate( { count( 3 ), count( 5 ), count( 4 ) },
                       { truth4, truth4, truth4 }, config );
  EXPECT_DOUBLE_EQ( 3.0, at4.maxn_pairs );
  EXPECT_DOUBLE_EQ( 1.0, at4.maxn_passed );
  EXPECT_NEAR( ( 0.25 + 0.25 ) / 3, at4.maxn_rel_error, 1e-12 );

  // A wider tolerance lets the off-by-one through at 4 as well
  config.maxn_count_tolerance = 0.25;
  EXPECT_DOUBLE_EQ( 3.0, evaluate( { count( 3 ), count( 5 ), count( 4 ) },
    { truth4, truth4, truth4 }, config ).maxn_passed );
}

// Phantom and missed classes fail with a relative error of exactly 1, however
// large the phantom count, and the rates are per class
TEST_F( evaluate_models_test, maxn_pass_phantom_and_missed_fail )
{
  auto truth_rows = school( 2, 0, 2, "fish" );
  for( const auto& r : school( 2, 0, 2, "crab", 100 ) ) { truth_rows.push_back( r ); }
  auto computed_rows = school( 2, 0, 2, "fish" );
  for( const auto& r : school( 6, 0, 2, "weed", 200 ) ) { computed_rows.push_back( r ); }

  viame::evaluation_config config;
  config.compute_per_class_metrics = true;
  auto results = evaluate( { write_csv( "computed.csv", computed_rows ) },
                           { write_csv( "truth.csv", truth_rows ) }, config );

  EXPECT_DOUBLE_EQ( 3.0, results.maxn_pairs );
  EXPECT_DOUBLE_EQ( 1.0, results.maxn_passed );
  EXPECT_NEAR( 1.0 / 3, results.maxn_pass_rate, 1e-12 );
  EXPECT_NEAR( 2.0 / 3, results.maxn_rel_error, 1e-12 );

  const auto& fish = results.per_class_metrics.at( "fish" );
  const auto& crab = results.per_class_metrics.at( "crab" );
  const auto& weed = results.per_class_metrics.at( "weed" );
  EXPECT_DOUBLE_EQ( 1.0, fish.at( "maxn_pass_rate" ) );
  EXPECT_DOUBLE_EQ( 0.0, fish.at( "maxn_rel_error" ) );
  EXPECT_DOUBLE_EQ( 0.0, crab.at( "maxn_pass_rate" ) );
  EXPECT_DOUBLE_EQ( 1.0, crab.at( "maxn_rel_error" ) );
  EXPECT_DOUBLE_EQ( 1.0, weed.at( "maxn_pairs" ) );
  EXPECT_DOUBLE_EQ( 0.0, weed.at( "maxn_passed" ) );
  EXPECT_DOUBLE_EQ( 1.0, weed.at( "maxn_rel_error" ) );
}

// The margin is in seconds: the frame rate comes from the groundtruth file's
// metadata line, else the computed file's, else the config fallback
TEST_F( evaluate_models_test, maxn_pass_margin_uses_sequence_frame_rate )
{
  const auto truth_rows = school( 3, 10, 12 );
  const auto computed_rows = school( 3, 20, 22 );

  auto truth = write_csv( "truth.csv", truth_rows );
  auto computed = write_csv( "computed.csv", computed_rows );
  auto truth_10 = write_csv( "truth_10.csv", truth_rows, 10.0 );
  auto computed_10 = write_csv( "computed_10.csv", computed_rows, 10.0 );
  auto truth_2 = write_csv( "truth_2.csv", truth_rows, 2.0 );

  // 8 frames late: outside 1 s at 5 fps, inside it at 10 fps
  EXPECT_DOUBLE_EQ( 0.0, evaluate( { computed }, { truth } ).maxn_passed );
  EXPECT_DOUBLE_EQ( 1.0, evaluate( { computed }, { truth_10 } ).maxn_passed );
  EXPECT_DOUBLE_EQ( 1.0, evaluate( { computed_10 }, { truth } ).maxn_passed );
  EXPECT_DOUBLE_EQ( 0.0, evaluate( { computed_10 }, { truth_2 } ).maxn_passed );

  viame::evaluation_config config;
  config.maxn_frame_rate = 10.0;
  EXPECT_DOUBLE_EQ( 1.0, evaluate( { computed }, { truth }, config ).maxn_passed );
  EXPECT_DOUBLE_EQ( 0.0, evaluate( { computed }, { truth_2 }, config ).maxn_passed );

  // Each sequence keeps its own rate
  auto both = evaluate( { computed, computed }, { truth, truth_10 } );
  EXPECT_DOUBLE_EQ( 2.0, both.maxn_pairs );
  EXPECT_DOUBLE_EQ( 1.0, both.maxn_passed );
}

// The proposed frame (centre of the computed peak) hits when it is within the
// margin of a groundtruth peak frame, whatever the computed count
TEST_F( evaluate_models_test, maxn_frame_hit_needs_proposal_near_truth_peak )
{
  auto truth = write_csv( "truth.csv", school( 3, 10, 12 ) );

  // Proposed frame 16 is 4 frames (0.8 s at the fallback 5 fps) past the peak
  auto near = evaluate( { write_csv( "c0.csv", school( 3, 15, 17 ) ) },
                        { truth } );
  EXPECT_DOUBLE_EQ( 1.0, near.maxn_truth_pairs );
  EXPECT_DOUBLE_EQ( 1.0, near.maxn_frame_hits );
  EXPECT_DOUBLE_EQ( 1.0, near.maxn_frame_hit_rate );
  EXPECT_DOUBLE_EQ( 1.0, near.maxn_frame_recall );
  EXPECT_NEAR( 0.8, near.maxn_frame_distance, 1e-12 );
  EXPECT_DOUBLE_EQ( 1.0, near.maxn_all_frame_hit_rate );
  EXPECT_DOUBLE_EQ( 1.0, near.all_metrics.at( "maxn_frame_hit_rate" ) );
  EXPECT_DOUBLE_EQ( 1.0, near.all_metrics.at( "maxn_truth_pairs" ) );

  // Proposed frame 19 is 7 frames out, with no groundtruth in its window
  auto late = write_csv( "c1.csv", school( 3, 18, 20 ) );
  auto far = evaluate( { late }, { truth } );
  EXPECT_DOUBLE_EQ( 1.0, far.maxn_truth_pairs );
  EXPECT_DOUBLE_EQ( 0.0, far.maxn_frame_hits );
  EXPECT_DOUBLE_EQ( 0.0, far.maxn_frame_hit_rate );
  EXPECT_DOUBLE_EQ( 0.0, far.maxn_frame_recall );
  EXPECT_NEAR( 1.4, far.maxn_frame_distance, 1e-12 );
  EXPECT_DOUBLE_EQ( 0.0, far.maxn_all_frame_hit_rate );
  EXPECT_NEAR( 1.4, far.maxn_all_frame_distance, 1e-12 );

  viame::evaluation_config config;
  config.maxn_time_margin = 2.0;
  auto wide = evaluate( { late }, { truth }, config );
  EXPECT_DOUBLE_EQ( 1.0, wide.maxn_frame_hits );
  EXPECT_DOUBLE_EQ( 1.0, wide.maxn_frame_recall );

  // A wrong count in the right place still hits
  auto few = evaluate( { write_csv( "c2.csv", school( 1, 11, 11 ) ) },
                       { truth } );
  EXPECT_DOUBLE_EQ( 2.0, few.maxn_error );
  EXPECT_DOUBLE_EQ( 0.0, few.maxn_passed );
  EXPECT_DOUBLE_EQ( 1.0, few.maxn_frame_hits );
  EXPECT_DOUBLE_EQ( 0.0, few.maxn_frame_distance );

  // 9 frames late is outside 1 s at 5 fps and inside it at the file's 10 fps
  auto later = write_csv( "c3.csv", school( 3, 20, 22 ) );
  auto truth_10 = write_csv( "truth_10.csv", school( 3, 10, 12 ), 10.0 );
  auto slow = evaluate( { later }, { truth } );
  auto fast = evaluate( { later }, { truth_10 } );
  EXPECT_DOUBLE_EQ( 0.0, slow.maxn_frame_hits );
  EXPECT_NEAR( 1.8, slow.maxn_frame_distance, 1e-12 );
  EXPECT_DOUBLE_EQ( 1.0, fast.maxn_frame_hits );
  EXPECT_NEAR( 0.9, fast.maxn_frame_distance, 1e-12 );
}

// A long groundtruth plateau is hit anywhere along it; a computed tie proposes
// the centre of its longest run, the earliest when runs are equal
TEST_F( evaluate_models_test, maxn_frame_plateaus_and_ties )
{
  auto plateau = write_csv( "plateau.csv", school( 4, 0, 100 ) );
  for( int frame : { 0, 60, 100 } )
  {
    auto results = evaluate(
      { write_csv( "c.csv", school( 4, frame, frame ) ) }, { plateau } );
    EXPECT_DOUBLE_EQ( 1.0, results.maxn_frame_hits ) << frame;
    EXPECT_DOUBLE_EQ( 0.0, results.maxn_frame_distance ) << frame;
    EXPECT_DOUBLE_EQ( 1.0, results.maxn_frame_recall ) << frame;
  }

  // Runs of 3, 21 and 3 frames at a count of 2: the proposal is frame 30
  auto truth = write_csv( "truth.csv", school( 2, 30, 30 ) );
  auto rows = school( 2, 0, 2 );
  for( const auto& r : school( 2, 20, 40, "fish", 3 ) ) { rows.push_back( r ); }
  for( const auto& r : school( 2, 60, 62, "fish", 5 ) ) { rows.push_back( r ); }
  auto longest = evaluate( { write_csv( "c1.csv", rows ) }, { truth } );
  EXPECT_DOUBLE_EQ( 1.0, longest.maxn_frame_hits );
  EXPECT_DOUBLE_EQ( 0.0, longest.maxn_frame_distance );

  // Two runs of 3: the first wins, its centre frame 1 is 29 frames away
  rows = school( 2, 0, 2 );
  for( const auto& r : school( 2, 29, 31, "fish", 3 ) ) { rows.push_back( r ); }
  auto earliest = evaluate( { write_csv( "c2.csv", rows ) }, { truth } );
  EXPECT_DOUBLE_EQ( 0.0, earliest.maxn_frame_hits );
  EXPECT_NEAR( 5.8, earliest.maxn_frame_distance, 1e-12 );

  // An even run 10..13 centres on frame 11
  auto single = write_csv( "single.csv", school( 1, 0, 0 ) );
  auto even = evaluate( { write_csv( "c3.csv", school( 1, 10, 13 ) ) },
                        { single } );
  EXPECT_NEAR( 2.2, even.maxn_frame_distance, 1e-12 );

  // With a frame list a run is made of the listed frames: 0, 10 and 20
  auto gappy = school( 3, 0, 0 );
  for( const auto& r : school( 3, 20, 20 ) ) { gappy.push_back( r ); }
  viame::evaluation_config config;
  config.frame_whitelist = { "frame_0.png", "frame_10.png", "frame_20.png" };
  auto listed = evaluate( { write_csv( "c4.csv", gappy ) },
    { write_csv( "truth_10.csv", school( 3, 10, 12 ) ) }, config );
  EXPECT_DOUBLE_EQ( 1.0, listed.maxn_frame_hits );
  EXPECT_DOUBLE_EQ( 0.0, listed.maxn_frame_distance );
}

// Frame recall is the share of the true MaxN on screen near the proposal, and
// the distance to the true peak saturates at the cap
TEST_F( evaluate_models_test, maxn_frame_recall_and_distance_cap )
{
  // Three fish throughout and a fourth on frames 20..22 only
  auto rows = school( 3, 0, 30 );
  for( const auto& r : school( 1, 20, 22, "fish", 4 ) ) { rows.push_back( r ); }
  auto truth = write_csv( "truth.csv", rows );

  auto partial = evaluate( { write_csv( "c0.csv", school( 4, 5, 5 ) ) },
                           { truth } );
  EXPECT_DOUBLE_EQ( 0.0, partial.maxn_error );
  EXPECT_DOUBLE_EQ( 0.0, partial.maxn_frame_hits );
  EXPECT_DOUBLE_EQ( 0.75, partial.maxn_frame_recall );
  EXPECT_DOUBLE_EQ( 0.75, partial.maxn_all_frame_recall );
  EXPECT_NEAR( 3.0, partial.maxn_frame_distance, 1e-12 );

  // The window of frame 15 reaches the peak at frame 20
  auto edge = evaluate( { write_csv( "c1.csv", school( 4, 15, 15 ) ) },
                        { truth } );
  EXPECT_DOUBLE_EQ( 1.0, edge.maxn_frame_hits );
  EXPECT_DOUBLE_EQ( 1.0, edge.maxn_frame_recall );

  // 100 frames is 20 s: capped at the default 10 s, then at a configured 4 s
  auto single = write_csv( "single.csv", school( 1, 0, 0 ) );
  auto distant = write_csv( "c2.csv", school( 1, 100, 100 ) );
  EXPECT_DOUBLE_EQ( 10.0, evaluate( { distant }, { single } ).maxn_frame_distance );

  viame::evaluation_config config;
  config.maxn_distance_cap = 4.0;
  auto capped = evaluate( { distant }, { single }, config );
  EXPECT_DOUBLE_EQ( 4.0, capped.maxn_frame_distance );
  EXPECT_DOUBLE_EQ( 4.0, capped.maxn_all_frame_distance );
  EXPECT_DOUBLE_EQ( 0.0, capped.maxn_frame_recall );
}

// A class with nothing computed is a miss with no recall at the distance cap;
// phantom classes are not truth pairs
TEST_F( evaluate_models_test, maxn_frame_missing_class_and_wrong_labels )
{
  auto rows = school( 3, 10, 12 );
  for( const auto& r : school( 2, 10, 12, "crab", 4 ) ) { rows.push_back( r ); }
  auto truth = write_csv( "truth.csv", rows );

  auto computed_rows = school( 3, 10, 12 );
  for( const auto& r : school( 1, 50, 50, "weed", 9 ) )
  {
    computed_rows.push_back( r );
  }

  viame::evaluation_config config;
  config.compute_per_class_metrics = true;
  auto results = evaluate( { write_csv( "c0.csv", computed_rows ) },
                           { truth }, config );

  EXPECT_DOUBLE_EQ( 2.0, results.maxn_truth_pairs );
  EXPECT_DOUBLE_EQ( 1.0, results.maxn_frame_hits );
  EXPECT_DOUBLE_EQ( 0.5, results.maxn_frame_hit_rate );
  EXPECT_DOUBLE_EQ( 0.5, results.maxn_frame_recall );
  EXPECT_DOUBLE_EQ( 5.0, results.maxn_frame_distance );
  EXPECT_DOUBLE_EQ( 1.0, results.maxn_phantom );

  const auto& fish = results.per_class_metrics.at( "fish" );
  const auto& crab = results.per_class_metrics.at( "crab" );
  const auto& weed = results.per_class_metrics.at( "weed" );
  EXPECT_DOUBLE_EQ( 1.0, fish.at( "maxn_truth_pairs" ) );
  EXPECT_DOUBLE_EQ( 1.0, fish.at( "maxn_frame_hits" ) );
  EXPECT_DOUBLE_EQ( 1.0, fish.at( "maxn_frame_hit_rate" ) );
  EXPECT_DOUBLE_EQ( 1.0, fish.at( "maxn_frame_recall" ) );
  EXPECT_DOUBLE_EQ( 0.0, fish.at( "maxn_frame_distance" ) );
  EXPECT_DOUBLE_EQ( 1.0, crab.at( "maxn_truth_pairs" ) );
  EXPECT_DOUBLE_EQ( 0.0, crab.at( "maxn_frame_hits" ) );
  EXPECT_DOUBLE_EQ( 0.0, crab.at( "maxn_frame_hit_rate" ) );
  EXPECT_DOUBLE_EQ( 0.0, crab.at( "maxn_frame_recall" ) );
  EXPECT_DOUBLE_EQ( 10.0, crab.at( "maxn_frame_distance" ) );
  EXPECT_DOUBLE_EQ( 0.0, weed.at( "maxn_truth_pairs" ) );
  EXPECT_DOUBLE_EQ( 0.0, weed.at( "maxn_frame_hit_rate" ) );

  // Right place under the wrong label: every class misses, all-class hits
  auto single = write_csv( "single.csv", school( 3, 10, 12 ) );
  auto mislabelled = evaluate(
    { write_csv( "c1.csv", school( 3, 10, 12, "crab" ) ) }, { single } );
  EXPECT_DOUBLE_EQ( 1.0, mislabelled.maxn_truth_pairs );
  EXPECT_DOUBLE_EQ( 0.0, mislabelled.maxn_frame_hit_rate );
  EXPECT_DOUBLE_EQ( 0.0, mislabelled.maxn_frame_recall );
  EXPECT_DOUBLE_EQ( 10.0, mislabelled.maxn_frame_distance );
  EXPECT_DOUBLE_EQ( 1.0, mislabelled.maxn_all_frame_hit_rate );
  EXPECT_DOUBLE_EQ( 1.0, mislabelled.maxn_all_frame_recall );
  EXPECT_DOUBLE_EQ( 0.0, mislabelled.maxn_all_frame_distance );
  EXPECT_DOUBLE_EQ( 1.0, mislabelled.all_metrics.at( "maxn_all_frame_hit_rate" ) );
}

// States under the confidence threshold are gone before tracks are counted,
// and nothing is reported when tracking metrics are off
TEST_F( evaluate_models_test, maxn_honours_threshold_and_tracking_switch )
{
  auto truth = write_csv( "truth.csv", {
    box( 1, 0, 1.0 ), box( 2, 0, 1.0, "fish", 100 ) } );
  auto computed = write_csv( "computed.csv", {
    box( 1, 0, 0.9 ), box( 2, 0, 0.2, "fish", 100 ) } );

  viame::evaluation_config config;
  config.confidence_threshold = 0.5;
  config.compute_per_class_metrics = true;
  auto thresholded = evaluate( { computed }, { truth }, config );

  EXPECT_DOUBLE_EQ( 2.0, thresholded.maxn_truth );
  EXPECT_DOUBLE_EQ( 1.0, thresholded.maxn_computed );
  EXPECT_DOUBLE_EQ( 1.0, thresholded.maxn_error );

  config.compute_tracking_metrics = false;
  auto untracked = evaluate( { computed }, { truth }, config );

  EXPECT_DOUBLE_EQ( 0.0, untracked.maxn_truth );
  EXPECT_DOUBLE_EQ( 0.0, untracked.maxn_error );
  EXPECT_EQ( 0u, untracked.per_class_metrics.at( "fish" ).count( "maxn_error" ) );
}
