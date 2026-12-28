/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/// \file
/// \brief Command-line tool for scoring detection/tracking results using evaluate_models

#include "score.h"

#include <viame/evaluation/evaluate_models.h>
#include <viame/utilities/python_script_applet.h>

// Upstream's `<vital/types/category_hierarchy.h>`, under the prefix P5-T05
// moved those headers to.
#include <viame/core_types/category_hierarchy.h>

#include <viame/algorithm_framework/util/file_system.h>

#include <viame/algorithm_framework/plugin/plugin_manager.h>
#include <viame/algorithm_framework/logger/logger.h>

#include <vector>
#include <string>
#include <map>
#include <set>
#include <fstream>
#include <limits>
#include <memory>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <cmath>

// =============================================================================
// Global variables and parameter class
// =============================================================================

class score_params
{
public:
  // General options
  bool opt_help = false;
  bool opt_verbose = false;

  // Input options
  std::string opt_computed;       // Computed detection/track files or folder
  std::string opt_truth;          // Ground truth files or folder
  std::string opt_input_ext;      // File extension filter

  // Scoring options
  double opt_iou_threshold = 0.5;
  double opt_confidence_threshold = 0.0;
  bool opt_per_class = false;
  bool opt_compute_tracking = true;

  // Output options
  std::string opt_output_metrics;    // Output metrics to JSON file
  std::string opt_output_summary;    // Output summary to text file
  std::string opt_output_plots;      // Output plot data to directory
  std::string opt_output_pr_csv;     // Output PR curve to CSV
  std::string opt_output_conf_csv;   // Output confusion matrix to CSV
  bool opt_json_curves = false;      // Inline curve points in the JSON
  std::string opt_labels;            // Class synonym file
  std::string opt_frame_list;        // Frame list to downselect scoring
  std::string opt_default_label;     // Label for detections carrying none
  bool opt_aux_confidence = false;   // Score on column 7 not the class score
  bool opt_top_class = false;        // Only each detection's best class
  bool opt_sweep = false;            // Sweep confidence thresholds
  int opt_sweep_interval = 100;      // Number of thresholds in the sweep
  std::string opt_filter_estimator = "min";  // DIVE filter estimate method
  std::string opt_output_sweep;      // Directory for sweep artifacts
  bool opt_track_detections = false; // Prefer *_tracks.csv over *_detections.csv
  std::string opt_input_format = "viame_csv";  // Reader for non-CSV inputs
  std::string opt_output_roc_csv;    // Output ROC curve to CSV
  std::string opt_output_matches;    // Per-object tp/fp/fn assignments as JSON
  std::string opt_match_mode = "box";  // Geometry used for matching
  double opt_keypoint_threshold = 0.1; // PCK tolerance, fraction of GT length
  bool opt_maxn_fill_gaps = true;      // Count tracks across their gaps
  double opt_maxn_tolerance = 0.2;     // MaxN pass tolerance, fraction of GT
  double opt_maxn_time_margin = 1.0;   // Seconds around a GT peak
  double opt_maxn_frame_rate = 5.0;    // Used when a CSV carries no fps
  double opt_maxn_distance_cap = 10.0; // Seconds, caps the frame distance
  double opt_maxn_frame_weight = 2.0 / 3.0; // Frame share of weighted error
  std::string opt_maxn_classes;        // Comma list, MaxN for these alone
  std::string opt_maxn_ignore_classes; // Comma list left out of MaxN
  bool opt_print_summary = true;

  score_params() = default;
  virtual ~score_params() = default;
};

static viame::logger_handle_t g_logger;

// =============================================================================
// Helper functions
// =============================================================================

std::string escape_json( const std::string& input )
{
  std::string output;
  output.reserve( input.size() + 10 );

  for( char c : input )
  {
    switch( c )
    {
      case '"':  output += "\\\""; break;
      case '\\': output += "\\\\"; break;
      case '\n': output += "\\n"; break;
      case '\r': output += "\\r"; break;
      case '\t': output += "\\t"; break;
      default:   output += c; break;
    }
  }
  return output;
}

std::vector< std::string >
collect_files( const std::string& path, const std::string& ext )
{
  std::vector< std::string > files;

  if( viame::file_is_directory( path ) )
  {
    if( viame::file_is_directory( path ) )
    {
      for( auto const& filename : viame::directory_entries( path ) )
      {
        if( filename == "." || filename == ".." )
        {
          continue;
        }

        std::string file_ext = viame::filename_last_extension( filename );
        if( ext.empty() || file_ext == ext )
        {
          files.push_back( path + "/" + filename );
        }
      }
    }
    std::sort( files.begin(), files.end() );
  }
  else if( viame::file_exists( path ) )
  {
    files.push_back( path );
  }

  return files;
}

std::vector< std::pair< std::string, std::string > >
pair_files( const std::vector< std::string >& computed,
            const std::vector< std::string >& truth )
{
  std::vector< std::pair< std::string, std::string > > pairs;

  // Build map of truth files by base name
  std::map< std::string, std::string > truth_map;
  for( const auto& t : truth )
  {
    std::string base = viame::filename_without_last_extension( t );
    truth_map[ base ] = t;
  }

  // Match computed files to truth files
  std::set< std::string > paired_truth;

  for( const auto& c : computed )
  {
    std::string base = viame::filename_without_last_extension( c );

    auto it = truth_map.find( base );
    if( it != truth_map.end() )
    {
      pairs.push_back( { c, it->second } );
      paired_truth.insert( it->second );
    }
    else
    {
      LOG_WARN( g_logger, "No matching ground truth for: " << c );
    }
  }

  // Ground truth with no computed counterpart is excluded from scoring
  // entirely, which removes its objects from the false negative count and so
  // makes recall look better than it is. Say so rather than dropping silently.
  for( const auto& t : truth )
  {
    if( !paired_truth.count( t ) )
    {
      LOG_WARN( g_logger, "No computed results for ground truth: " << t
                << " (its annotations are excluded from all metrics)" );
    }
  }

  return pairs;
}

void print_summary( const viame::evaluation_results& results )
{
  std::cout << "\n";
  std::cout << "===============================================================================\n";
  std::cout << "                           EVALUATION SUMMARY\n";
  std::cout << "===============================================================================\n\n";

  std::cout << "--- Dataset Statistics ---\n";
  std::cout << "  Total frames:           " << static_cast< int >( results.total_frames ) << "\n";
  std::cout << "  Ground truth objects:   " << static_cast< int >( results.total_gt_objects ) << "\n";
  std::cout << "  Computed detections:    " << static_cast< int >( results.total_computed ) << "\n";
  std::cout << "  Ground truth tracks:    " << static_cast< int >( results.total_gt_tracks ) << "\n";
  std::cout << "  Computed tracks:        " << static_cast< int >( results.total_computed_tracks ) << "\n";
  std::cout << "\n";

  std::cout << "--- Detection Metrics ---\n";
  std::cout << std::fixed << std::setprecision( 4 );
  std::cout << "  True Positives:         " << static_cast< int >( results.true_positives ) << "\n";
  std::cout << "  False Positives:        " << static_cast< int >( results.false_positives ) << "\n";
  std::cout << "  False Negatives:        " << static_cast< int >( results.false_negatives ) << "\n";
  std::cout << "  Precision:              " << results.precision << "\n";
  std::cout << "  Recall:                 " << results.recall << "\n";
  std::cout << "  F1 Score:               " << results.f1_score << "\n";
  std::cout << "  MCC:                    " << results.mcc << "\n";
  std::cout << "  Average Precision:      " << results.average_precision << "\n";
  std::cout << "  AP@any:                 " << results.ap_any << "\n";
  std::cout << "  AP@50:                  " << results.ap50 << "\n";
  std::cout << "  AP@75:                  " << results.ap75 << "\n";
  std::cout << "  AP@50:95:               " << results.ap50_95 << "\n";
  std::cout << "\n";

  std::cout << "--- Localization Quality ---\n";
  std::cout << "  Mean IoU:               " << results.mean_iou << "\n";
  std::cout << "  Median IoU:             " << results.median_iou << "\n";
  std::cout << "  Mean Center Distance:   " << results.mean_center_distance << " px\n";
  std::cout << "  Mean Size Error:        " << results.mean_size_error << "\n";
  std::cout << "\n";

  if( results.total_gt_tracks > 0 || results.total_computed_tracks > 0 )
  {
    std::cout << "--- MOT Tracking Metrics ---\n";
    std::cout << "  MOTA:                   " << results.mota << "\n";
    std::cout << "  MOTP:                   " << results.motp << "\n";
    std::cout << "  IDF1:                   " << results.idf1 << "\n";
    std::cout << "  ID Precision:           " << results.idp << "\n";
    std::cout << "  ID Recall:              " << results.idr << "\n";
    std::cout << "  ID Switches:            " << static_cast< int >( results.id_switches ) << "\n";
    std::cout << "  Fragmentations:         " << static_cast< int >( results.fragmentations ) << "\n";
    std::cout << "  Mostly Tracked:         " << static_cast< int >( results.mostly_tracked )
              << " (" << results.mt_ratio * 100 << "%)\n";
    std::cout << "  Partially Tracked:      " << static_cast< int >( results.partially_tracked )
              << " (" << results.pt_ratio * 100 << "%)\n";
    std::cout << "  Mostly Lost:            " << static_cast< int >( results.mostly_lost )
              << " (" << results.ml_ratio * 100 << "%)\n";
    std::cout << "  False Alarms/Frame:     " << results.faf << "\n";
    std::cout << "\n";

    std::cout << "--- HOTA Metrics ---\n";
    std::cout << "  HOTA:                   " << results.hota << "\n";
    std::cout << "  DetA:                   " << results.deta << "\n";
    std::cout << "  AssA:                   " << results.assa << "\n";
    std::cout << "  LocA:                   " << results.loca << "\n";
    std::cout << "\n";

    std::cout << "--- KWANT-style Metrics ---\n";
    std::cout << "  Track Continuity:       " << results.avg_track_continuity << "\n";
    std::cout << "  Track Purity:           " << results.avg_track_purity << "\n";
    std::cout << "  Target Continuity:      " << results.avg_target_continuity << "\n";
    std::cout << "  Target Purity:          " << results.avg_target_purity << "\n";
    std::cout << "  Track Pd:               " << results.track_pd << "\n";
    std::cout << "  Track FA:               " << results.track_fa << "\n";
    std::cout << "\n";

    std::cout << "--- Track Quality ---\n";
    std::cout << "  Avg Track Length:       " << results.avg_track_length << " frames\n";
    std::cout << "  Avg GT Track Length:    " << results.avg_gt_track_length << " frames\n";
    std::cout << "  Track Completeness:     " << results.track_completeness << "\n";
    std::cout << "  Avg Gap Length:         " << results.avg_gap_length << " frames\n";
    std::cout << "\n";

    std::cout << "--- MaxN ---\n";
    std::cout << "  MaxN Error:             " << static_cast< int >( results.maxn_error ) << "\n";
    std::cout << "  MaxN Truth:             " << static_cast< int >( results.maxn_truth ) << "\n";
    std::cout << "  MaxN Computed:          " << static_cast< int >( results.maxn_computed ) << "\n";
    std::cout << "  Missed Classes:         " << static_cast< int >( results.maxn_missed ) << "\n";
    std::cout << "  Phantom Classes:        " << static_cast< int >( results.maxn_phantom ) << "\n";
    std::cout << "  MaxN Error (all):       " << static_cast< int >( results.maxn_all_error ) << "\n";
    std::cout << "  MaxN Rel Error:         " << results.maxn_rel_error << "\n";
    std::cout << "  MaxN Weighted Error:    " << results.maxn_weighted_error << "\n";
    {
      std::ostringstream rate;
      rate << std::fixed << std::setprecision( 1 ) << 100.0 * results.maxn_pass_rate;
      std::cout << "  MaxN Pass Rate:         "
                << static_cast< int >( results.maxn_passed ) << "/"
                << static_cast< int >( results.maxn_pairs )
                << " (" << rate.str() << "%)\n";
    }
    {
      // Whether the frame of the computed peak is the right one to review
      auto percent = []( double value )
      {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision( 1 ) << 100.0 * value << "%";
        return oss.str();
      };
      std::cout << "  MaxN frame:\n";
      std::cout << "    Hit Rate:             "
                << static_cast< int >( results.maxn_frame_hits ) << "/"
                << static_cast< int >( results.maxn_truth_pairs )
                << " (" << percent( results.maxn_frame_hit_rate ) << ")\n";
      std::cout << "    Recall:               " << results.maxn_frame_recall << "\n";
      std::cout << "    Mean Distance:        " << results.maxn_frame_distance << " s\n";
      std::cout << "    Hit Rate (all):       " << percent( results.maxn_all_frame_hit_rate ) << "\n";
      std::cout << "    Recall (all):         " << results.maxn_all_frame_recall << "\n";
      std::cout << "    Mean Distance (all):  " << results.maxn_all_frame_distance << " s\n";
    }
    std::cout << "\n";
  }

  if( results.polygon_pairs > 0 )
  {
    std::cout << "--- Segmentation ---\n";
    std::cout << "  Polygon Pairs:          " << static_cast< int >( results.polygon_pairs ) << "\n";
    std::cout << "  Mean Polygon IoU:       " << results.mean_polygon_iou << "\n";
    std::cout << "  Median Polygon IoU:     " << results.median_polygon_iou << "\n";
    std::cout << "\n";
  }

  if( results.keypoint_pairs > 0 || results.length_pairs > 0 )
  {
    std::cout << "--- Keypoints and Lengths ---\n";
    if( results.keypoint_pairs > 0 )
    {
      std::cout << "  Keypoint Pairs:         " << static_cast< int >( results.keypoint_pairs ) << "\n";
      std::cout << "  Head Mean Error:        " << results.head_mean_error << " px\n";
      std::cout << "  Tail Mean Error:        " << results.tail_mean_error << " px\n";
      std::cout << "  Head PCK:               " << results.head_pck << "\n";
      std::cout << "  Tail PCK:               " << results.tail_pck << "\n";
      std::cout << "  Keypoint PCK:           " << results.keypoint_pck << "\n";
    }
    if( results.length_pairs > 0 )
    {
      std::cout << "  Length Pairs:           " << static_cast< int >( results.length_pairs ) << "\n";
      std::cout << "  Length MAE:             " << results.length_mae << "\n";
      std::cout << "  Length MAPE:            " << results.length_mape << "\n";
      std::cout << "  Length RMSE:            " << results.length_rmse << "\n";
      std::cout << "  Length Bias:            " << results.length_bias << "\n";
    }
    std::cout << "\n";
  }

  std::cout << "--- Classification ---\n";
  std::cout << "  Classification Acc:     " << results.classification_accuracy << "\n";
  std::cout << "  Mean AP (per-class):    " << results.mean_ap << "\n";
  std::cout << "\n";

  std::cout << "===============================================================================\n\n";
}

void print_per_class_metrics( const viame::evaluation_results& results )
{
  if( results.per_class_metrics.empty() )
  {
    return;
  }

  std::cout << "--- Per-Class Metrics ---\n\n";

  // Header
  std::cout << std::left << std::setw( 25 ) << "Class"
            << std::right << std::setw( 10 ) << "TP"
            << std::setw( 10 ) << "FP"
            << std::setw( 10 ) << "FN"
            << std::setw( 12 ) << "Precision"
            << std::setw( 12 ) << "Recall"
            << std::setw( 12 ) << "F1"
            << std::setw( 12 ) << "AP@any"
            << std::setw( 12 ) << "AP50"
            << std::setw( 12 ) << "AP75"
            << std::setw( 12 ) << "AP[.5:.95]"
            << std::setw( 10 ) << "MaxN GT"
            << std::setw( 10 ) << "MaxN"
            << std::setw( 10 ) << "MaxN Err"
            << std::setw( 10 ) << "MaxN Rel"
            << std::setw( 12 ) << "MaxN Pass"
            << std::setw( 12 ) << "Frame Hits"
            << std::setw( 12 ) << "Frame Hit"
            << std::setw( 12 ) << "Frame Rec"
            << std::setw( 12 ) << "Frame Dist"
            << "\n";
  std::cout << std::string( 239, '-' ) << "\n";

  for( const auto& kv : results.per_class_metrics )
  {
    const auto& class_name = kv.first;
    const auto& metrics = kv.second;

    auto get_metric = [&]( const std::string& name ) -> double
    {
      auto it = metrics.find( name );
      return ( it != metrics.end() ) ? it->second : 0.0;
    };

    // Print a metric the evaluator did not produce as "n/a": defaulting it to
    // zero would be indistinguishable from a genuine score of zero
    auto format_metric = [&]( const std::string& name ) -> std::string
    {
      auto it = metrics.find( name );
      if( it == metrics.end() )
      {
        return "n/a";
      }

      std::ostringstream oss;
      oss << std::fixed << std::setprecision( 4 ) << it->second;
      return oss.str();
    };

    // MaxN counts are whole numbers, absent when tracking metrics are off
    auto format_count = [&]( const std::string& name ) -> std::string
    {
      auto it = metrics.find( name );
      return ( it == metrics.end() )
        ? "n/a" : std::to_string( static_cast< int >( it->second ) );
    };

    std::cout << std::left << std::setw( 25 ) << class_name
              << std::right << std::setw( 10 ) << static_cast< int >( get_metric( "true_positives" ) )
              << std::setw( 10 ) << static_cast< int >( get_metric( "false_positives" ) )
              << std::setw( 10 ) << static_cast< int >( get_metric( "false_negatives" ) )
              << std::setw( 12 ) << format_metric( "precision" )
              << std::setw( 12 ) << format_metric( "recall" )
              << std::setw( 12 ) << format_metric( "f1_score" )
              << std::setw( 12 ) << format_metric( "ap_any" )
              << std::setw( 12 ) << format_metric( "ap50" )
              << std::setw( 12 ) << format_metric( "ap75" )
              << std::setw( 12 ) << format_metric( "ap50_95" )
              << std::setw( 10 ) << format_count( "maxn_truth" )
              << std::setw( 10 ) << format_count( "maxn_computed" )
              << std::setw( 10 ) << format_count( "maxn_error" )
              << std::setw( 10 ) << format_metric( "maxn_rel_error" )
              << std::setw( 12 ) << format_metric( "maxn_pass_rate" )
              << std::setw( 12 ) << ( metrics.count( "maxn_truth_pairs" )
                   ? format_count( "maxn_frame_hits" ) + "/" +
                     format_count( "maxn_truth_pairs" ) : "n/a" )
              << std::setw( 12 ) << format_metric( "maxn_frame_hit_rate" )
              << std::setw( 12 ) << format_metric( "maxn_frame_recall" )
              << std::setw( 12 ) << format_metric( "maxn_frame_distance" )
              << "\n";
  }
  std::cout << "\n";
}

// The confusion matrix is O(classes^2) and always small, so it goes into the
// metrics JSON unconditionally. The curves are one point per detection with no
// downsampling -- a large run produces millions -- so they are opt-in behind
// --json-curves rather than silently turning a metrics file into a huge one.
// Synonym file: "canonical: alias1, alias2" per line, blanks and # ignored.
// Aliases map onto the canonical name; the canonical name maps to itself so a
// file may list it explicitly without surprise.
bool load_label_synonyms( const std::string& path,
                          std::map< std::string, std::string >& out )
{
  std::ifstream in( path );
  if( !in.is_open() )
  {
    LOG_ERROR( g_logger, "Could not open labels file: " << path );
    return false;
  }

  // Retain scoring's legacy "canonical: alias, alias" TXT syntax.
  // All standard label files use the shared training label reader.
  std::string extension = viame::filename_last_extension( path );
  std::transform( extension.begin(), extension.end(), extension.begin(),
    []( unsigned char c ) { return std::tolower( c ); } );
  bool legacy = false;
  std::string probe;
  if( extension != ".csv" && extension != ".json" )
  {
    while( std::getline( in, probe ) )
    {
      char quote = 0;
      for( size_t i = 0; i < probe.size(); ++i )
      {
        const char c = probe[i];
        if( quote )
        {
          if( c == '\\' && i + 1 < probe.size() ) { ++i; }
          else if( c == quote ) { quote = 0; }
        }
        else if( ( c == '"' || c == '\'' ) &&
                 ( i == 0 || std::isspace( static_cast< unsigned char >( probe[i - 1] ) ) ||
                   probe[i - 1] == '=' ) ) { quote = c; }
        else if( c == '#' ) { break; }
        else if( c == ':' && probe.compare( i, 8, ":parent=" ) != 0 )
        {
          legacy = true;
          break;
        }
      }
      if( legacy ) { break; }
    }
    in.clear();
    in.seekg( 0 );
  }
  if( !legacy )
  {
    try
    {
      const viame::category_hierarchy labels( path );
      for( const auto& name : labels.all_class_names() )
      {
        out[name] = name;
        for( const auto& synonym : labels.get_class_synonyms( name ) )
        {
          out[synonym] = name;
        }
      }
      LOG_INFO( g_logger, "Loaded " << out.size() << " label mappings from " << path );
      return true;
    }
    catch( const std::exception& e )
    {
      LOG_ERROR( g_logger, "Could not read labels file " << path << ": " << e.what() );
      return false;
    }
  }

  auto trim = []( std::string v ) -> std::string
  {
    const size_t b = v.find_first_not_of( " \t\r\n" );
    const size_t e = v.find_last_not_of( " \t\r\n" );
    return ( b == std::string::npos ) ? std::string() : v.substr( b, e - b + 1 );
  };

  std::string line;
  while( std::getline( in, line ) )
  {
    line = trim( line );
    if( line.empty() || line[0] == '#' )
    {
      continue;
    }

    const size_t colon = line.find( ':' );
    const std::string canonical =
      trim( colon == std::string::npos ? line : line.substr( 0, colon ) );
    if( canonical.empty() )
    {
      continue;
    }
    out[canonical] = canonical;

    if( colon == std::string::npos )
    {
      continue;
    }

    std::stringstream aliases( line.substr( colon + 1 ) );
    std::string alias;
    while( std::getline( aliases, alias, ',' ) )
    {
      alias = trim( alias );
      if( !alias.empty() )
      {
        out[alias] = canonical;
      }
    }
  }

  LOG_INFO( g_logger, "Loaded " << out.size() << " label mappings from " << path );
  return true;
}

bool load_frame_list( const std::string& path, std::set< std::string >& out )
{
  std::ifstream in( path );
  if( !in.is_open() )
  {
    LOG_ERROR( g_logger, "Could not open frame list: " << path );
    return false;
  }

  std::string line;
  while( std::getline( in, line ) )
  {
    const size_t b = line.find_first_not_of( " \t\r\n" );
    const size_t e = line.find_last_not_of( " \t\r\n" );
    if( b == std::string::npos )
    {
      continue;
    }
    line = line.substr( b, e - b + 1 );
    if( !line.empty() && line[0] != '#' )
    {
      out.insert( line );
    }
  }

  LOG_INFO( g_logger, "Scoring restricted to " << out.size()
            << " frames from " << path );
  return true;
}

// A VIAME output folder commonly holds both <seq>_detections.csv and
// <seq>_tracks.csv for the same sequence. Scoring both would double count, so
// one form is chosen per sequence: detections by default, tracks when asked.
std::vector< std::string >
select_track_or_detection_files( const std::vector< std::string >& files,
                                 bool prefer_tracks )
{
  auto stem_of = []( const std::string& path ) -> std::string
  {
    std::string base =
      viame::filename_without_last_extension( path );
    for( const char* suffix : { "_detections", "_tracks" } )
    {
      const size_t n = std::string( suffix ).size();
      if( base.size() > n && base.compare( base.size() - n, n, suffix ) == 0 )
      {
        return base.substr( 0, base.size() - n );
      }
    }
    return base;
  };

  auto is_tracks = []( const std::string& path ) -> bool
  {
    const std::string base =
      viame::filename_without_last_extension( path );
    return base.size() > 7 &&
           base.compare( base.size() - 7, 7, "_tracks" ) == 0;
  };

  std::map< std::string, std::string > chosen;
  std::vector< std::string > passthrough;

  for( const auto& f : files )
  {
    const std::string base =
      viame::filename_without_last_extension( f );
    const bool tracks = is_tracks( f );
    const bool dets = base.size() > 11 &&
                      base.compare( base.size() - 11, 11, "_detections" ) == 0;

    if( !tracks && !dets )
    {
      passthrough.push_back( f );
      continue;
    }

    const std::string stem = stem_of( f );
    auto it = chosen.find( stem );
    if( it == chosen.end() )
    {
      chosen[stem] = f;
    }
    else if( tracks == prefer_tracks )
    {
      it->second = f;  // the preferred form wins the slot
    }
  }

  std::vector< std::string > out = passthrough;
  for( const auto& kv : chosen )
  {
    out.push_back( kv.second );
  }
  std::sort( out.begin(), out.end() );
  return out;
}

// Per class, the threshold maximising IDF1 and the one maximising MOTA.
// Ordered [idf1, idf1_thresh, mota, mota_thresh] to match the columns the DIVE
// side has always consumed.
struct sweep_result
{
  double idf1 = -1.0;
  double idf1_thresh = 0.0;
  double mota = -std::numeric_limits< double >::max();
  double mota_thresh = 0.0;
};

// The metrics recorded at every swept threshold, so a consumer can plot the
// whole curve and pick its own operating point rather than only the two
// maxima above.
const std::vector< std::string > SWEEP_METRICS = {
  "precision", "recall", "f1_score", "true_positives", "false_positives",
  "false_negatives", "mota", "motp", "idf1", "hota", "deta", "assa",
  "id_switches", "fragmentations", "mostly_tracked", "mostly_lost",
};

struct sweep_curve
{
  std::vector< double > thresholds;
  std::map< std::string, std::vector< double > > metrics;
  sweep_result best;
};

using sweep_curves = std::map< std::string, sweep_curve >;

bool write_sweep_curve_csv( const std::string& filepath,
                            const sweep_curves& curves )
{
  std::ofstream out( filepath );
  if( !out.is_open() )
  {
    LOG_ERROR( g_logger, "Could not open sweep curve output: " << filepath );
    return false;
  }

  out << std::fixed << std::setprecision( 6 );
  out << "# class,threshold";
  for( const auto& name : SWEEP_METRICS )
  {
    out << "," << name;
  }
  out << "\n";

  for( const auto& kv : curves )
  {
    const auto& curve = kv.second;
    for( size_t i = 0; i < curve.thresholds.size(); ++i )
    {
      out << kv.first << "," << curve.thresholds[i];
      for( const auto& name : SWEEP_METRICS )
      {
        auto it = curve.metrics.find( name );
        out << "," << ( it != curve.metrics.end() && i < it->second.size()
                        ? it->second[i] : 0.0 );
      }
      out << "\n";
    }
  }

  LOG_INFO( g_logger, "Sweep curves written to: " << filepath );
  return true;
}

// Turn swept thresholds into the per-class confidence filter DIVE applies.
// "min" is deliberately the conservative choice: it keeps whichever of the two
// operating points admits more detections, so the filter never hides anything
// either metric wanted.
bool write_dive_filter( const std::string& filepath,
                        const std::map< std::string, sweep_result >& scores,
                        const std::string& method )
{
  std::map< std::string, double > filters;

  for( const auto& kv : scores )
  {
    const auto& v = kv.second;
    double value = 0.0;

    if( method == "min" )
    {
      value = std::min( v.idf1_thresh, v.mota_thresh );
    }
    else if( method == "avg" || method == "avg_minus_1p" )
    {
      const double adj = ( method == "avg_minus_1p" ) ? -0.01 : 0.0;
      value = std::max( 0.5 * ( v.idf1_thresh + v.mota_thresh ) + adj, 0.0 );
    }
    else if( method == "idf1" )
    {
      value = v.idf1_thresh;
    }
    else if( method == "mota" )
    {
      value = v.mota_thresh;
    }
    else
    {
      LOG_ERROR( g_logger, "Unknown filter estimator: " << method );
      return false;
    }

    filters[kv.first] = value;
  }

  // DIVE falls back to "default" for any class the file does not name, so
  // supply the least aggressive per-class filter rather than leaving unlisted
  // classes unfiltered.
  if( !filters.count( "default" ) && !filters.empty() )
  {
    double min_filter = std::numeric_limits< double >::max();
    for( const auto& kv : filters )
    {
      min_filter = std::min( min_filter, kv.second );
    }
    if( min_filter > 0.0 )
    {
      filters["default"] = min_filter;
    }
  }

  std::ofstream out( filepath );
  if( !out.is_open() )
  {
    LOG_ERROR( g_logger, "Could not open filter file: " << filepath );
    return false;
  }

  out << std::fixed << std::setprecision( 6 );
  out << "{\n    \"confidenceFilters\": {\n";
  bool first = true;
  for( const auto& kv : filters )
  {
    if( !first ) out << ",\n";
    out << "        \"" << escape_json( kv.first ) << "\": " << kv.second;
    first = false;
  }
  out << "\n    }\n}\n";
  out.close();

  LOG_INFO( g_logger, "DIVE confidence filter written to: " << filepath );
  return true;
}

// A non-finite value would be streamed as a bare nan or inf token, which is
// not valid JSON; emit null instead
std::string json_value( double value )
{
  if( !std::isfinite( value ) )
  {
    return "null";
  }

  std::ostringstream oss;
  oss << std::fixed << std::setprecision( 6 ) << value;
  return oss.str();
}

// Compact tabular form: one frame-name row per (sequence, frame) and one
// array per object, so a run with many detections stays readable by DIVE
// without repeating the image name on every line.
bool write_matches_json( const std::vector< viame::match_record >& matches,
                         const std::string& filepath )
{
  std::ofstream out( filepath );
  if( !out.is_open() )
  {
    LOG_ERROR( g_logger, "Could not open matches file: " << filepath );
    return false;
  }

  std::map< std::pair< int, int >, std::string > frame_names;
  for( const auto& m : matches )
  {
    frame_names.emplace( std::make_pair( m.sequence, m.frame_id ), m.frame_name );
  }

  out << "{\n";
  out << "  \"columns\": [\"sequence\", \"frame\", \"status\", \"computed_id\", "
      << "\"gt_id\", \"iou\", \"confidence\", \"computed_class\", \"gt_class\"],\n";

  out << "  \"frame_names\": [";
  bool first = true;
  for( const auto& kv : frame_names )
  {
    out << ( first ? "\n    [" : ",\n    [" ) << kv.first.first << ", "
        << kv.first.second << ", \"" << escape_json( kv.second ) << "\"]";
    first = false;
  }
  out << "\n  ],\n";

  out << "  \"rows\": [";
  first = true;
  for( const auto& m : matches )
  {
    out << ( first ? "\n    [" : ",\n    [" )
        << m.sequence << ", " << m.frame_id << ", \"" << m.status << "\", "
        << m.computed_id << ", " << m.gt_id << ", "
        << json_value( m.iou ) << ", " << json_value( m.confidence ) << ", \""
        << escape_json( m.computed_class ) << "\", \""
        << escape_json( m.gt_class ) << "\"]";
    first = false;
  }
  out << "\n  ]\n}\n";
  out.close();

  LOG_INFO( g_logger, "Match assignments written to: " << filepath );
  return true;
}

bool write_metrics_json( const viame::evaluation_results& results,
                         const std::string& filepath,
                         const score_params& params,
                         const viame::evaluation_plot_data* plot_data = nullptr,
                         bool include_curves = false,
                         const sweep_curves* sweep = nullptr )
{
  std::ofstream out( filepath );
  if( !out.is_open() )
  {
    LOG_ERROR( g_logger, "Could not open output file: " << filepath );
    return false;
  }

  out << std::fixed << std::setprecision( 6 );
  out << "{\n";

  bool first = true;
  for( const auto& kv : results.all_metrics )
  {
    if( !first ) out << ",\n";
    out << "  \"" << escape_json( kv.first ) << "\": " << json_value( kv.second );
    first = false;
  }

  // The settings that shaped the numbers travel with them, so a stored result
  // can be labelled without the command line that produced it
  out << ",\n  \"config\": {"
      << "\"iou_threshold\": " << json_value( params.opt_iou_threshold )
      << ", \"confidence_threshold\": " << json_value( params.opt_confidence_threshold )
      << ", \"match_mode\": \"" << escape_json( params.opt_match_mode ) << "\""
      << ", \"keypoint_threshold\": " << json_value( params.opt_keypoint_threshold )
      << ", \"maxn_fill_gaps\": " << ( params.opt_maxn_fill_gaps ? "true" : "false" )
      << ", \"maxn_count_tolerance\": " << json_value( params.opt_maxn_tolerance )
      << ", \"maxn_time_margin\": " << json_value( params.opt_maxn_time_margin )
      << ", \"maxn_frame_rate\": " << json_value( params.opt_maxn_frame_rate )
      << ", \"maxn_distance_cap\": " << json_value( params.opt_maxn_distance_cap )
      << ", \"maxn_frame_weight\": " << json_value( params.opt_maxn_frame_weight )
      << ", \"maxn_classes\": \"" << params.opt_maxn_classes << "\""
      << ", \"maxn_ignore_classes\": \"" << params.opt_maxn_ignore_classes << "\""
      << ", \"per_class\": " << ( params.opt_per_class ? "true" : "false" )
      << ", \"tracking\": " << ( params.opt_compute_tracking ? "true" : "false" )
      << ", \"top_class\": " << ( params.opt_top_class ? "true" : "false" )
      << ", \"aux_confidence\": " << ( params.opt_aux_confidence ? "true" : "false" )
      << "}";

  if( sweep && !sweep->empty() )
  {
    out << ",\n  \"sweep\": {\n";
    out << "    \"interval\": " << params.opt_sweep_interval << ",\n";
    out << "    \"curves\": {";
    bool first_curve = true;
    for( const auto& kv : *sweep )
    {
      const auto& curve = kv.second;
      out << ( first_curve ? "\n" : ",\n" );
      out << "      \"" << escape_json( kv.first ) << "\": {\n";
      out << "        \"best\": {\"idf1\": " << json_value( curve.best.idf1 )
          << ", \"idf1_thresh\": " << json_value( curve.best.idf1_thresh )
          << ", \"mota\": " << json_value( curve.best.mota )
          << ", \"mota_thresh\": " << json_value( curve.best.mota_thresh ) << "},\n";

      auto write_array = [&]( const std::string& name,
                              const std::vector< double >& values )
      {
        out << "        \"" << escape_json( name ) << "\": [";
        for( size_t i = 0; i < values.size(); ++i )
        {
          if( i ) out << ", ";
          out << json_value( values[i] );
        }
        out << "]";
      };

      write_array( "thresholds", curve.thresholds );
      for( const auto& metric : curve.metrics )
      {
        out << ",\n";
        write_array( metric.first, metric.second );
      }
      out << "\n      }";
      first_curve = false;
    }
    out << "\n    }\n  }";
  }

  // Add per-class metrics if present
  if( !results.per_class_metrics.empty() )
  {
    out << ",\n  \"per_class\": {\n";

    bool first_class = true;
    for( const auto& class_kv : results.per_class_metrics )
    {
      if( !first_class ) out << ",\n";
      out << "    \"" << escape_json( class_kv.first ) << "\": {";

      bool first_metric = true;
      for( const auto& metric_kv : class_kv.second )
      {
        if( !first_metric ) out << ", ";
        out << "\"" << escape_json( metric_kv.first ) << "\": "
            << json_value( metric_kv.second );
        first_metric = false;
      }

      out << "}";
      first_class = false;
    }

    out << "\n  }";
  }

  if( plot_data )
  {
    const auto& cm = plot_data->confusion_matrix;

    if( !cm.class_names.empty() )
    {
      out << ",\n  \"confusion_matrix\": {\n";
      out << "    \"class_names\": [";
      for( size_t i = 0; i < cm.class_names.size(); ++i )
      {
        if( i ) out << ", ";
        out << "\"" << escape_json( cm.class_names[i] ) << "\"";
      }
      out << "],\n";

      out << "    \"matrix\": [";
      for( size_t r = 0; r < cm.matrix.size(); ++r )
      {
        if( r ) out << ", ";
        out << "[";
        for( size_t c = 0; c < cm.matrix[r].size(); ++c )
        {
          if( c ) out << ", ";
          out << cm.matrix[r][c];
        }
        out << "]";
      }
      out << "],\n";

      out << "    \"normalized_matrix\": [";
      for( size_t r = 0; r < cm.normalized_matrix.size(); ++r )
      {
        if( r ) out << ", ";
        out << "[";
        for( size_t c = 0; c < cm.normalized_matrix[r].size(); ++c )
        {
          if( c ) out << ", ";
          out << json_value( cm.normalized_matrix[r][c] );
        }
        out << "]";
      }
      out << "],\n";

      out << "    \"per_class_accuracy\": {";
      bool first_acc = true;
      for( const auto& kv : cm.per_class_accuracy )
      {
        if( !first_acc ) out << ", ";
        out << "\"" << escape_json( kv.first ) << "\": " << json_value( kv.second );
        first_acc = false;
      }
      out << "}\n  }";
    }

    if( include_curves )
    {
      auto write_pr = [&]( const viame::pr_curve_data& pr, const char* indent )
      {
        out << "{\n";
        out << indent << "  \"average_precision\": "
            << json_value( pr.average_precision ) << ",\n";
        out << indent << "  \"max_f1\": " << json_value( pr.max_f1 ) << ",\n";
        out << indent << "  \"best_threshold\": "
            << json_value( pr.best_threshold ) << ",\n";
        out << indent << "  \"points\": [\n";
        for( size_t i = 0; i < pr.points.size(); ++i )
        {
          const auto& pt = pr.points[i];
          out << indent << "    {\"recall\": " << json_value( pt.recall )
              << ", \"precision\": " << json_value( pt.precision )
              << ", \"confidence\": " << json_value( pt.confidence )
              << ", \"f1\": " << json_value( pt.f1 )
              << ", \"tp\": " << pt.tp
              << ", \"fp\": " << pt.fp
              << ", \"fn\": " << pt.fn << "}";
          if( i + 1 < pr.points.size() ) out << ",";
          out << "\n";
        }
        out << indent << "  ]\n" << indent << "}";
      };

      out << ",\n  \"pr_curve\": ";
      write_pr( plot_data->overall_pr_curve, "  " );

      out << ",\n  \"roc_curve\": {\n";
      out << "    \"mean_pd\": "
          << json_value( plot_data->overall_roc_curve.mean_pd ) << ",\n";
      out << "    \"max_false_alarms_per_frame\": "
          << json_value( plot_data->overall_roc_curve.max_false_alarms_per_frame )
          << ",\n";
      out << "    \"points\": [\n";
      for( size_t i = 0; i < plot_data->overall_roc_curve.points.size(); ++i )
      {
        const auto& pt = plot_data->overall_roc_curve.points[i];
        out << "      {\"false_alarms_per_frame\": "
            << json_value( pt.false_alarms_per_frame )
            << ", \"true_positive_rate\": "
            << json_value( pt.true_positive_rate )
            << ", \"confidence\": " << json_value( pt.confidence ) << "}";
        if( i + 1 < plot_data->overall_roc_curve.points.size() ) out << ",";
        out << "\n";
      }
      out << "    ]\n  }";

      if( !plot_data->per_class_pr_curves.empty() )
      {
        out << ",\n  \"per_class_pr_curves\": {\n";
        bool first_curve = true;
        for( const auto& kv : plot_data->per_class_pr_curves )
        {
          if( !first_curve ) out << ",\n";
          out << "    \"" << escape_json( kv.first ) << "\": ";
          write_pr( kv.second, "    " );
          first_curve = false;
        }
        out << "\n  }";
      }
    }
  }

  out << "\n}\n";
  out.close();

  LOG_INFO( g_logger, "Metrics written to: " << filepath );
  return true;
}

bool write_summary_text( const viame::evaluation_results& results,
                         const std::string& filepath )
{
  std::ofstream out( filepath );
  if( !out.is_open() )
  {
    LOG_ERROR( g_logger, "Could not open output file: " << filepath );
    return false;
  }

  // Redirect stdout to the file temporarily
  std::streambuf* old_buf = std::cout.rdbuf( out.rdbuf() );
  print_summary( results );
  if( !results.per_class_metrics.empty() )
  {
    print_per_class_metrics( results );
  }
  std::cout.rdbuf( old_buf );

  out.close();

  LOG_INFO( g_logger, "Summary written to: " << filepath );
  return true;
}

// =============================================================================
// Main entry point
// =============================================================================

namespace viame {
namespace tools {

// =============================================================================
void
score_applet
::add_command_options()
{
  m_cmd_options->add_options()
    ( "h,help", "Display usage information",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "v,verbose", "Enable verbose output",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "c,computed", "Input computed detection/track file or folder, "
      "also the first positional argument",
      ::cxxopts::value< std::string >()->default_value( "" ), "path" )
    ( "t,truth", "Input ground truth file or folder, "
      "also the second positional argument",
      ::cxxopts::value< std::string >()->default_value( "" ), "path" )
    ( "input-ext", "File extension filter for folder inputs (default: .csv)",
      ::cxxopts::value< std::string >()->default_value( "" ), "ext" )
    ( "iou-threshold", "IoU threshold for matching",
      ::cxxopts::value< double >()->default_value( "0.5" ), "value" )
    ( "iou", "IoU threshold for matching",
      ::cxxopts::value< double >()->default_value( "0.5" ), "value" )
    ( "confidence-threshold", "Minimum confidence threshold",
      ::cxxopts::value< double >()->default_value( "0.0" ), "value" )
    ( "conf", "Minimum confidence threshold",
      ::cxxopts::value< double >()->default_value( "0.0" ), "value" )
    ( "per-class", "Compute per-class metrics",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "no-tracking", "Disable tracking metrics computation",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "o,output-metrics", "Output all metrics to JSON file",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "output-summary", "Output summary to text file",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "output-plots", "Output plot data (PR, ROC, confusion) to directory",
      ::cxxopts::value< std::string >()->default_value( "" ), "dir" )
    ( "output-pr-csv", "Output precision-recall curve to CSV",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "output-conf-csv", "Output confusion matrix to CSV",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "output-roc-csv", "Output ROC curve to CSV",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "input-format", "Input file format: viame_csv (default) or any kwiver "
      "reader such as coco, cvat, dive, habcam, yolo",
      ::cxxopts::value< std::string >()->default_value( "viame_csv" ), "name" )
    ( "track-detections", "In a VIAME folder holding both *_detections.csv "
      "and *_tracks.csv, score the detections stored in the track files "
      "instead of the detection files",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "sweep-thresholds", "Score at a range of confidence thresholds and "
      "report, per class, the threshold maximising IDF1 and the one "
      "maximising MOTA",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "sweep-interval", "Number of thresholds in the sweep (default: 100, "
      "i.e. 0.00 to 0.99)",
      ::cxxopts::value< int >()->default_value( "100" ), "count" )
    ( "filter-estimator", "How to turn the swept thresholds into a DIVE "
      "confidence filter: none, min, avg, avg_minus_1p, idf1, mota",
      ::cxxopts::value< std::string >()->default_value( "min" ), "name" )
    ( "output-sweep", "Directory for sweep output: class_metrics.csv and, "
      "unless the estimator is none, dive.config.json",
      ::cxxopts::value< std::string >()->default_value( "" ), "dir" )
    ( "labels", "Class synonym file mapping alternate names onto canonical "
      "ones, so a model and its groundtruth may use different vocabularies. "
      "Accepts training labels in TXT, CSV, or JSON, or legacy TXT "
      "'canonical: alias1, alias2'",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "list", "Text file of frame identifiers, one per line. Only these "
      "frames are scored, on both sides",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "defaultlabel", "Class name to report for detections that carry none",
      ::cxxopts::value< std::string >()->default_value( "" ), "name" )
    ( "aux-confidence", "Rank and threshold on the detection confidence "
      "column rather than the per-class score",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "top-class", "In per-class scoring consider only each detection's "
      "highest scoring class, instead of every class it names",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "json-curves", "Include full PR and ROC curve points in the metrics "
      "JSON. Off by default: curves carry one point per detection, so a "
      "large run inlines millions",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "match-mode", "Geometry used to match computed objects to groundtruth: "
      "box, or polygon to overlap (poly) outlines where both sides carry one",
      ::cxxopts::value< std::string >()->default_value( "box" ), "name" )
    ( "keypoint-threshold", "A head or tail keypoint counts as correct within "
      "this fraction of the groundtruth length (head-to-tail distance, else "
      "the length column, else the box diagonal)",
      ::cxxopts::value< double >()->default_value( "0.1" ), "value" )
    ( "maxn-no-fill-gaps", "Count a computed track for MaxN only on the "
      "frames where it has a state, not across the gaps between them",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "maxn-tolerance", "A (sequence, class) MaxN passes when the computed "
      "count is within floor(this fraction x groundtruth MaxN) of it, both "
      "overall and near a groundtruth peak frame",
      ::cxxopts::value< double >()->default_value( "0.2" ), "value" )
    ( "maxn-time-margin", "Seconds either side of a groundtruth peak frame "
      "within which the computed count must reach the MaxN tolerance",
      ::cxxopts::value< double >()->default_value( "1.0" ), "seconds" )
    ( "maxn-frame-rate", "Frame rate for --maxn-time-margin when a sequence's "
      "CSVs carry no 'fps:' metadata line",
      ::cxxopts::value< double >()->default_value( "5.0" ), "fps" )
    ( "maxn-distance-cap", "Seconds at which the MaxN frame distance "
      "saturates, also charged when a class has no proposed frame",
      ::cxxopts::value< double >()->default_value( "10.0" ), "seconds" )
    ( "maxn-frame-weight", "Share of the MaxN weighted error given to a "
      "proposed frame outside the margin; the rest is the capped count error",
      ::cxxopts::value< double >()->default_value( "0.6667" ), "fraction" )
    ( "maxn-classes", "Comma-separated classes to count MaxN for, by default "
      "every class",
      ::cxxopts::value< std::string >()->default_value( "" ), "names" )
    ( "maxn-ignore-classes", "Comma-separated classes left out of MaxN on "
      "both sides, such as an unknown label",
      ::cxxopts::value< std::string >()->default_value( "" ), "names" )
    ( "output-matches", "Write every object's tp/fp/fn assignment at the "
      "configured threshold to a JSON file, keyed by input ids and frames",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "no-print", "Suppress printing summary to stdout",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ;

  m_cmd_options->positional_help( "[computed] [truth]" );
  m_cmd_options->parse_positional( { "computed", "truth" } );
}

// =============================================================================
int
score_applet
::run()
{
  g_logger = viame::get_logger( "viame.tools.score" );

  auto& cmd_args = command_args();

  if( cmd_args[ "help" ].as< bool >() )
  {
    std::cout << "Usage: viame score [computed] [truth] [options]\n\n"
              << "Score detection and tracking results using the evaluate_models library.\n"
              << "Computes comprehensive metrics including precision, recall, F1, AP,\n"
              << "MOT metrics (MOTA, MOTP, IDF1), HOTA, and KWANT-style metrics.\n"
              << m_cmd_options->help()
              << "\nExamples:\n"
              << "  viame score detections.csv groundtruth.csv\n"
              << "  viame score results/ truth/ --iou 0.5 --per-class\n"
              << "  viame score -c det.csv -t gt.csv -o metrics.json --output-plots plots/\n"
              << "  viame score -c det.csv -t gt.csv --output-pr-csv pr_curve.csv\n"
              << std::endl;
    return EXIT_SUCCESS;
  }

  score_params params;

  params.opt_verbose = cmd_args[ "verbose" ].as< bool >();
  params.opt_computed = cmd_args[ "computed" ].as< std::string >();
  params.opt_truth = cmd_args[ "truth" ].as< std::string >();
  params.opt_input_ext = cmd_args[ "input-ext" ].as< std::string >();

  // --iou and --iou-threshold are aliases, as are --conf and
  // --confidence-threshold; take whichever was actually given
  params.opt_iou_threshold = cmd_args.count( "iou" )
    ? cmd_args[ "iou" ].as< double >()
    : cmd_args[ "iou-threshold" ].as< double >();
  params.opt_confidence_threshold = cmd_args.count( "conf" )
    ? cmd_args[ "conf" ].as< double >()
    : cmd_args[ "confidence-threshold" ].as< double >();

  params.opt_per_class = cmd_args[ "per-class" ].as< bool >();
  params.opt_compute_tracking = !cmd_args[ "no-tracking" ].as< bool >();
  params.opt_output_metrics = cmd_args[ "output-metrics" ].as< std::string >();
  params.opt_output_summary = cmd_args[ "output-summary" ].as< std::string >();
  params.opt_output_plots = cmd_args[ "output-plots" ].as< std::string >();
  params.opt_output_pr_csv = cmd_args[ "output-pr-csv" ].as< std::string >();
  params.opt_output_conf_csv = cmd_args[ "output-conf-csv" ].as< std::string >();
  params.opt_output_roc_csv = cmd_args[ "output-roc-csv" ].as< std::string >();
  params.opt_input_format = cmd_args[ "input-format" ].as< std::string >();
  params.opt_track_detections = cmd_args[ "track-detections" ].as< bool >();
  params.opt_sweep = cmd_args[ "sweep-thresholds" ].as< bool >();
  params.opt_sweep_interval = cmd_args[ "sweep-interval" ].as< int >();
  params.opt_filter_estimator = cmd_args[ "filter-estimator" ].as< std::string >();
  params.opt_output_sweep = cmd_args[ "output-sweep" ].as< std::string >();
  params.opt_labels = cmd_args[ "labels" ].as< std::string >();
  params.opt_frame_list = cmd_args[ "list" ].as< std::string >();
  params.opt_default_label = cmd_args[ "defaultlabel" ].as< std::string >();
  params.opt_aux_confidence = cmd_args[ "aux-confidence" ].as< bool >();
  params.opt_top_class = cmd_args[ "top-class" ].as< bool >();
  params.opt_json_curves = cmd_args[ "json-curves" ].as< bool >();
  params.opt_match_mode = cmd_args[ "match-mode" ].as< std::string >();
  params.opt_keypoint_threshold = cmd_args[ "keypoint-threshold" ].as< double >();
  params.opt_maxn_fill_gaps = !cmd_args[ "maxn-no-fill-gaps" ].as< bool >();
  params.opt_maxn_tolerance = cmd_args[ "maxn-tolerance" ].as< double >();
  params.opt_maxn_time_margin = cmd_args[ "maxn-time-margin" ].as< double >();
  params.opt_maxn_frame_rate = cmd_args[ "maxn-frame-rate" ].as< double >();
  params.opt_maxn_distance_cap = cmd_args[ "maxn-distance-cap" ].as< double >();
  params.opt_maxn_frame_weight = cmd_args[ "maxn-frame-weight" ].as< double >();
  params.opt_maxn_classes = cmd_args[ "maxn-classes" ].as< std::string >();
  params.opt_maxn_ignore_classes =
    cmd_args[ "maxn-ignore-classes" ].as< std::string >();
  params.opt_output_matches = cmd_args[ "output-matches" ].as< std::string >();
  params.opt_print_summary = !cmd_args[ "no-print" ].as< bool >();

  if( params.opt_match_mode != "box" && params.opt_match_mode != "polygon" )
  {
    LOG_ERROR( g_logger, "--match-mode must be box or polygon, not "
               << params.opt_match_mode );
    return EXIT_FAILURE;
  }

  // Validate inputs
  if( params.opt_computed.empty() )
  {
    LOG_ERROR( g_logger, "No computed file/folder specified: give it first, or with -c." );
    return EXIT_FAILURE;
  }

  if( params.opt_truth.empty() )
  {
    LOG_ERROR( g_logger, "No ground truth file/folder specified: give it second, or with -t." );
    return EXIT_FAILURE;
  }

  if( !viame::file_exists( params.opt_computed ) )
  {
    LOG_ERROR( g_logger, "Computed path does not exist: " << params.opt_computed );
    return EXIT_FAILURE;
  }

  if( !viame::file_exists( params.opt_truth ) )
  {
    LOG_ERROR( g_logger, "Ground truth path does not exist: " << params.opt_truth );
    return EXIT_FAILURE;
  }

  // Set default extension
  if( params.opt_input_ext.empty() )
  {
    params.opt_input_ext = ".csv";
  }
  else if( params.opt_input_ext[0] != '.' )
  {
    params.opt_input_ext = "." + params.opt_input_ext;
  }

  // Load plugins (needed for CSV readers)
  viame::plugin_manager::instance().load_all_plugins();

  // Collect input files
  auto computed_files = select_track_or_detection_files(
    collect_files( params.opt_computed, params.opt_input_ext ),
    params.opt_track_detections );
  auto truth_files = collect_files( params.opt_truth, params.opt_input_ext );

  if( computed_files.empty() )
  {
    LOG_ERROR( g_logger, "No computed files found in: " << params.opt_computed );
    return EXIT_FAILURE;
  }

  if( truth_files.empty() )
  {
    LOG_ERROR( g_logger, "No ground truth files found in: " << params.opt_truth );
    return EXIT_FAILURE;
  }

  // Pair files by basename if directories were provided
  std::vector< std::string > final_computed;
  std::vector< std::string > final_truth;

  if( computed_files.size() == 1 && truth_files.size() == 1 )
  {
    // Single file mode
    final_computed = computed_files;
    final_truth = truth_files;
  }
  else
  {
    // Directory mode - pair by basename
    auto pairs = pair_files( computed_files, truth_files );

    if( pairs.empty() )
    {
      LOG_ERROR( g_logger, "No matching file pairs found between computed and truth directories" );
      return EXIT_FAILURE;
    }

    for( const auto& p : pairs )
    {
      final_computed.push_back( p.first );
      final_truth.push_back( p.second );
    }
  }

  LOG_INFO( g_logger, "Evaluating " << final_computed.size() << " file pair(s)..." );

  if( params.opt_verbose )
  {
    for( size_t i = 0; i < final_computed.size(); ++i )
    {
      LOG_INFO( g_logger, "  " << final_computed[i] << " <-> " << final_truth[i] );
    }
  }

  // Configure evaluation
  viame::evaluation_config config;
  config.iou_threshold = params.opt_iou_threshold;
  config.confidence_threshold = params.opt_confidence_threshold;
  config.compute_tracking_metrics = params.opt_compute_tracking;
  config.compute_per_class_metrics = params.opt_per_class;
  config.use_aux_confidence = params.opt_aux_confidence;
  config.top_class_only = params.opt_top_class;
  config.default_label = params.opt_default_label;
  config.input_format = params.opt_input_format;
  config.match_mode = params.opt_match_mode;
  config.keypoint_threshold = params.opt_keypoint_threshold;
  config.maxn_fill_gaps = params.opt_maxn_fill_gaps;
  config.maxn_count_tolerance = params.opt_maxn_tolerance;
  config.maxn_time_margin = params.opt_maxn_time_margin;
  config.maxn_frame_rate = params.opt_maxn_frame_rate;
  config.maxn_distance_cap = params.opt_maxn_distance_cap;
  config.maxn_frame_weight = params.opt_maxn_frame_weight;

  if( !params.opt_labels.empty() &&
      !load_label_synonyms( params.opt_labels, config.label_synonyms ) )
  {
    return EXIT_FAILURE;
  }

  // Class lists are given by any synonym and held by canonical name
  auto class_set = [&]( const std::string& list )
  {
    std::set< std::string > names;
    std::stringstream stream( list );
    std::string name;
    while( std::getline( stream, name, ',' ) )
    {
      name.erase( 0, name.find_first_not_of( " \t" ) );
      name.erase( name.find_last_not_of( " \t" ) + 1 );
      auto synonym = config.label_synonyms.find( name );
      if( !name.empty() )
      {
        names.insert( synonym == config.label_synonyms.end()
                      ? name : synonym->second );
      }
    }
    return names;
  };
  config.maxn_classes = class_set( params.opt_maxn_classes );
  config.maxn_ignore_classes = class_set( params.opt_maxn_ignore_classes );

  if( !params.opt_frame_list.empty() &&
      !load_frame_list( params.opt_frame_list, config.frame_whitelist ) )
  {
    return EXIT_FAILURE;
  }

  // Create evaluator and run evaluation
  viame::model_evaluator evaluator;
  evaluator.set_config( config );

  viame::evaluation_results results;
  try
  {
    results = evaluator.evaluate( final_computed, final_truth );
  }
  catch( const std::exception& e )
  {
    LOG_ERROR( g_logger, "Evaluation failed: " << e.what() );
    return EXIT_FAILURE;
  }

  // Print summary to stdout
  if( params.opt_print_summary )
  {
    print_summary( results );
    if( params.opt_per_class )
    {
      print_per_class_metrics( results );
    }
  }

  // Write outputs
  bool success = true;

  sweep_curves swept;

  // Threshold sweep. evaluate() has already loaded the inputs, so each step
  // re-filters that copy rather than re-parsing; cost is thresholds x classes
  // evaluations, which --sweep-interval controls.
  if( params.opt_sweep )
  {
    if( params.opt_sweep_interval < 1 )
    {
      LOG_ERROR( g_logger, "--sweep-interval must be at least 1" );
      return EXIT_FAILURE;
    }

    std::set< std::string > sweep_classes;
    for( const auto& kv : results.per_class_metrics )
    {
      sweep_classes.insert( kv.first );
    }
    if( sweep_classes.empty() )
    {
      // Without --per-class there is nothing to break down, so sweep the
      // aggregate and report it under a single name.
      sweep_classes.insert( std::string() );
    }

    std::map< std::string, sweep_result > sweep_scores;

    // With per-class on, the classes drive the filter file but the aggregate
    // curve is still the one most people plot, so it is swept too and kept
    // out of sweep_scores where it would change the written filter.
    std::vector< std::pair< std::string, std::string > > sweep_jobs;
    for( const auto& class_name : sweep_classes )
    {
      sweep_jobs.emplace_back( class_name,
                               class_name.empty() ? "default" : class_name );
    }
    if( !sweep_classes.count( std::string() ) )
    {
      sweep_jobs.emplace_back( std::string(), "overall" );
    }

    LOG_INFO( g_logger, "Sweeping " << params.opt_sweep_interval
              << " thresholds over " << sweep_jobs.size() << " curve(s)..." );

    for( const auto& job : sweep_jobs )
    {
      const std::string& class_name = job.first;
      sweep_curve curve;
      sweep_result best;

      for( int i = 0; i < params.opt_sweep_interval; ++i )
      {
        const double thresh =
          static_cast< double >( i ) / params.opt_sweep_interval;

        const auto r = evaluator.evaluate_loaded( thresh, class_name );

        if( r.idf1 > best.idf1 )
        {
          best.idf1 = r.idf1;
          best.idf1_thresh = thresh;
        }
        if( r.mota > best.mota )
        {
          best.mota = r.mota;
          best.mota_thresh = thresh;
        }

        curve.thresholds.push_back( thresh );
        for( const auto& name : SWEEP_METRICS )
        {
          auto it = r.all_metrics.find( name );
          curve.metrics[name].push_back(
            it != r.all_metrics.end() ? it->second : 0.0 );
        }
      }

      curve.best = best;
      swept[job.second] = curve;
      if( job.second != "overall" )
      {
        sweep_scores[job.second] = best;
      }
    }

    // The sweep leaves the evaluator holding its final step; put the
    // configured operating point back so the plots, confusion matrix and
    // match export below describe the headline numbers, not threshold 0.99
    evaluator.evaluate_loaded( params.opt_confidence_threshold );

    const std::string sweep_dir = params.opt_output_sweep.empty()
      ? std::string( "." ) : params.opt_output_sweep;

    if( !params.opt_output_sweep.empty() &&
        !viame::file_is_directory( sweep_dir ) &&
        !viame::make_directory( sweep_dir ) )
    {
      LOG_ERROR( g_logger, "Could not create sweep output directory: " << sweep_dir );
      return EXIT_FAILURE;
    }

    const std::string csv_path = sweep_dir + "/class_metrics.csv";
    std::ofstream csv( csv_path );
    if( csv.is_open() )
    {
      csv << std::fixed << std::setprecision( 6 );
      csv << "# class,idf1,idf1_thresh,mota,mota_thresh\n";
      for( const auto& kv : sweep_scores )
      {
        csv << kv.first << "," << kv.second.idf1 << "," << kv.second.idf1_thresh
            << "," << kv.second.mota << "," << kv.second.mota_thresh << "\n";
      }
      csv.close();
      LOG_INFO( g_logger, "Sweep metrics written to: " << csv_path );
    }
    else
    {
      LOG_ERROR( g_logger, "Could not open sweep output: " << csv_path );
      success = false;
    }

    success = write_sweep_curve_csv( sweep_dir + "/sweep_curves.csv", swept )
              && success;

    std::cout << "\n--- Threshold Sweep ---\n";
    std::cout << std::fixed << std::setprecision( 4 );
    for( const auto& kv : sweep_scores )
    {
      std::cout << "  " << kv.first
                << ": IDF1 " << kv.second.idf1
                << " @ " << kv.second.idf1_thresh
                << ",  MOTA " << kv.second.mota
                << " @ " << kv.second.mota_thresh << "\n";
    }
    std::cout << "\n";

    if( params.opt_filter_estimator != "none" )
    {
      success = write_dive_filter( sweep_dir + "/dive.config.json",
                                   sweep_scores,
                                   params.opt_filter_estimator ) && success;
    }
  }

  // The metrics JSON carries the confusion matrix, and optionally the curves,
  // so it needs the same pass the plot exports use. Generated once up front and
  // shared, rather than evaluated twice.
  bool need_plots = !params.opt_output_plots.empty() ||
                    !params.opt_output_pr_csv.empty() ||
                    !params.opt_output_conf_csv.empty() ||
                    !params.opt_output_roc_csv.empty() ||
                    !params.opt_output_metrics.empty();

  std::unique_ptr< viame::evaluation_plot_data > plot_data_ptr;

  if( need_plots )
  {
    try
    {
      LOG_INFO( g_logger, "Generating plot data..." );
      plot_data_ptr.reset(
        new viame::evaluation_plot_data( evaluator.generate_plot_data() ) );
    }
    catch( const std::exception& e )
    {
      LOG_ERROR( g_logger, "Failed to generate plot data: " << e.what() );
    }
  }

  if( !params.opt_output_metrics.empty() )
  {
    success = write_metrics_json( results, params.opt_output_metrics, params,
                                  plot_data_ptr.get(),
                                  params.opt_json_curves,
                                  swept.empty() ? nullptr : &swept ) && success;
  }

  if( !params.opt_output_matches.empty() )
  {
    success = write_matches_json( evaluator.get_matches(),
                                  params.opt_output_matches ) && success;
  }

  if( !params.opt_output_summary.empty() )
  {
    success = write_summary_text( results, params.opt_output_summary ) && success;
  }

  if( plot_data_ptr )
  {
    try
    {
      const auto& plot_data = *plot_data_ptr;

      // Export full plot data to directory
      if( !params.opt_output_plots.empty() )
      {
        // Create output directory if needed
        if( !viame::file_is_directory( params.opt_output_plots ) &&
            !viame::make_directory( params.opt_output_plots ) )
        {
          LOG_ERROR( g_logger, "Could not create plot output directory: "
                     << params.opt_output_plots );
          return EXIT_FAILURE;
        }

        // Export CSV data files
        if( viame::model_evaluator::export_plot_data( plot_data, params.opt_output_plots ) )
        {
          LOG_INFO( g_logger, "Plot CSV data written to: " << params.opt_output_plots );
        }
        else
        {
          LOG_ERROR( g_logger, "Failed to export plot CSV data" );
          success = false;
        }

        // The pictures are matplotlib's, drawn by `viame plot` from the
        // files just written. Going through the directory rather than the
        // in-memory data means the plots a user regenerates by hand are the
        // same plots, from the same numbers, as the ones scoring produced.
        const std::string plot_script = viame::find_tool_script( "plot.py" );

        if( plot_script.empty() )
        {
          LOG_INFO( g_logger, "Plot images need an installed VIAME tree; "
            "wrote the plot data only. Render them later with: "
            "viame plot eval -i " << params.opt_output_plots );
        }
        else
        {
          LOG_INFO( g_logger, "Rendering plot images..." );

          const int status = viame::run_tool_script( plot_script,
            { "eval", "-i", params.opt_output_plots,
                      "-o", params.opt_output_plots } );

          if( status == 0 )
          {
            LOG_INFO( g_logger, "Plot images rendered to: "
                      << params.opt_output_plots );
          }
          else
          {
            // matplotlib absent is the usual reason, and it is not a
            // scoring failure: the numbers are already on disk
            LOG_WARN( g_logger, "Plot images could not be rendered; the plot "
              "data was written. Install matplotlib and run: viame plot eval "
              "-i " << params.opt_output_plots );
          }
        }
      }

      // Export individual plots
      if( !params.opt_output_pr_csv.empty() )
      {
        if( viame::model_evaluator::export_pr_curve_csv(
              plot_data.overall_pr_curve, params.opt_output_pr_csv ) )
        {
          LOG_INFO( g_logger, "PR curve written to: " << params.opt_output_pr_csv );
        }
        else
        {
          LOG_ERROR( g_logger, "Failed to export PR curve" );
          success = false;
        }
      }

      if( !params.opt_output_conf_csv.empty() )
      {
        if( viame::model_evaluator::export_confusion_matrix_csv(
              plot_data.confusion_matrix, params.opt_output_conf_csv ) )
        {
          LOG_INFO( g_logger, "Confusion matrix written to: " << params.opt_output_conf_csv );
        }
        else
        {
          LOG_ERROR( g_logger, "Failed to export confusion matrix" );
          success = false;
        }
      }

      if( !params.opt_output_roc_csv.empty() )
      {
        // Same schema as roc_curve_overall.csv in the plot directory
        std::ofstream out( params.opt_output_roc_csv );
        if( out.is_open() )
        {
          out << "confidence,false_alarms_per_frame,true_positive_rate\n";
          out << std::fixed << std::setprecision( 6 );

          for( const auto& pt : plot_data.overall_roc_curve.points )
          {
            // The leading anchor point sits above every detection's confidence
            if( std::isfinite( pt.confidence ) )
            {
              out << pt.confidence;
            }
            else
            {
              out << "inf";
            }

            out << "," << pt.false_alarms_per_frame
                << "," << pt.true_positive_rate << "\n";
          }

          out.close();
          LOG_INFO( g_logger, "ROC curve written to: " << params.opt_output_roc_csv );
        }
        else
        {
          LOG_ERROR( g_logger, "Failed to open ROC output file" );
          success = false;
        }
      }
    }
    catch( const std::exception& e )
    {
      LOG_ERROR( g_logger, "Plot generation failed: " << e.what() );
      return EXIT_FAILURE;
    }
  }

  return success ? EXIT_SUCCESS : EXIT_FAILURE;
}

} // namespace tools
} // namespace viame
