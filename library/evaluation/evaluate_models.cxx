/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#include "evaluate_models.h"
#include <viame/file_io/read_detected_object_set_viame_csv.h>
#include <viame/utilities/utilities_file.h>

#include <viame/algorithm_framework/logger/logger.h>
#include <viame/algorithm_framework/algo/algorithm.txx>
#include <viame/algorithm_framework/algo/detected_object_set_input.h>
#include <viame/algorithm_framework/config/config_block.h>

#include <filesystem>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <cstdint>

namespace viame {

namespace kv = viame;

// =============================================================================
// Helper structures for internal processing

/// Represents a single detection or ground truth annotation
struct detection
{
  int id = -1;                    // Detection/annotation ID
  int track_id = -1;              // Track ID (-1 if not a track)
  int frame_id = -1;              // Frame number
  std::string frame_name;         // Image/video identifier
  double x1 = 0, y1 = 0;          // Top-left corner
  double x2 = 0, y2 = 0;          // Bottom-right corner
  double confidence = 1.0;        // Confidence used for scoring
  double aux_confidence = 1.0;    // Column 7, the detection/objectness score
  std::string class_name;         // Primary (highest scoring) class label
  double class_confidence = 1.0;  // Confidence for primary class

  // Every (class, score) pair the row carried. Per-class scoring consults all
  // of them unless top_class_only is set, so a detection hedging across two
  // classes is offered to both rather than silently only to its best.
  std::vector< std::pair< std::string, double > > class_scores;

  int sequence_id = 0;            // Which file pair this object came from
  int orig_frame_id = -1;         // Frame number before remapping
  int all_index = -1;             // Position in the unfiltered load

  std::vector< std::pair< double, double > > polygon;  // (poly) outline
  bool has_head = false;
  bool has_tail = false;
  double head_x = 0, head_y = 0;
  double tail_x = 0, tail_y = 0;
  double length = -1.0;           // Column 8, negative when absent

  bool has_polygon() const { return polygon.size() >= 3; }

  double keypoint_length() const
  {
    if( !has_head || !has_tail )
    {
      return -1.0;
    }
    const double dx = head_x - tail_x;
    const double dy = head_y - tail_y;
    return std::sqrt( dx * dx + dy * dy );
  }

  /// The length column when present, otherwise the head-to-tail distance
  double measured_length() const
  {
    return ( length > 0.0 ) ? length : keypoint_length();
  }

  /// Score this detection carries for a given class, or -1 if it names none.
  double score_for_class( const std::string& name, bool top_only ) const
  {
    if( top_only )
    {
      return ( class_name == name ) ? class_confidence : -1.0;
    }
    for( const auto& cs : class_scores )
    {
      if( cs.first == name )
      {
        return cs.second;
      }
    }
    return ( class_name == name ) ? class_confidence : -1.0;
  }

  double width() const { return x2 - x1; }
  double height() const { return y2 - y1; }
  double area() const { return width() * height(); }
  double cx() const { return ( x1 + x2 ) / 2.0; }
  double cy() const { return ( y1 + y2 ) / 2.0; }
};

/// Match between a computed detection and ground truth
struct detection_match
{
  int computed_idx = -1;
  int gt_idx = -1;
  double iou = 0.0;
};

/// Per-frame matching results
struct frame_matches
{
  std::vector< detection_match > matches;
  std::vector< int > false_positives;   // Indices into computed
  std::vector< int > false_negatives;   // Indices into ground truth
};

/// Track association for ID metrics
struct track_association
{
  int gt_track_id = -1;
  int computed_track_id = -1;
  int num_matches = 0;
};

// =============================================================================
// Polygon overlap
//
// Polygons are compared by rasterising both onto a shared grid and counting
// cells, the same way mask IoU is computed. This handles concave and
// self-intersecting outlines that exact polygon clipping does not, at a
// resolution fine enough that the IoU error is well below the thresholds
// anyone matches at.

namespace {

using polygon_t = std::vector< std::pair< double, double > >;

const int POLYGON_RASTER_SIZE = 256;

void
rasterize_polygon( const polygon_t& poly, double min_x, double min_y,
                   double scale, int width, int height,
                   std::vector< uint8_t >& out )
{
  out.assign( static_cast< size_t >( width ) * height, 0 );

  const size_t n = poly.size();
  std::vector< double > crossings;

  for( int r = 0; r < height; ++r )
  {
    const double y = min_y + ( r + 0.5 ) / scale;
    crossings.clear();

    for( size_t i = 0, j = n - 1; i < n; j = i++ )
    {
      const double y0 = poly[j].second;
      const double y1 = poly[i].second;
      if( ( y0 <= y ) != ( y1 <= y ) )
      {
        const double t = ( y - y0 ) / ( y1 - y0 );
        crossings.push_back( poly[j].first + t * ( poly[i].first - poly[j].first ) );
      }
    }

    std::sort( crossings.begin(), crossings.end() );

    for( size_t k = 0; k + 1 < crossings.size(); k += 2 )
    {
      const int c0 = std::max( 0,
        static_cast< int >( std::ceil( ( crossings[k] - min_x ) * scale - 0.5 ) ) );
      const int c1 = std::min( width - 1,
        static_cast< int >( std::floor( ( crossings[k + 1] - min_x ) * scale - 0.5 ) ) );
      for( int c = c0; c <= c1; ++c )
      {
        out[ static_cast< size_t >( r ) * width + c ] = 1;
      }
    }
  }
}

double
polygon_iou( const polygon_t& a, const polygon_t& b )
{
  if( a.size() < 3 || b.size() < 3 )
  {
    return 0.0;
  }

  double min_x = std::numeric_limits< double >::max();
  double min_y = std::numeric_limits< double >::max();
  double max_x = std::numeric_limits< double >::lowest();
  double max_y = std::numeric_limits< double >::lowest();

  for( const auto* poly : { &a, &b } )
  {
    for( const auto& pt : *poly )
    {
      min_x = std::min( min_x, pt.first );
      max_x = std::max( max_x, pt.first );
      min_y = std::min( min_y, pt.second );
      max_y = std::max( max_y, pt.second );
    }
  }

  const double w = max_x - min_x;
  const double h = max_y - min_y;
  if( !( w > 0.0 ) || !( h > 0.0 ) )
  {
    return 0.0;
  }

  const double scale = POLYGON_RASTER_SIZE / std::max( w, h );
  const int width = std::max( 1, static_cast< int >( std::ceil( w * scale ) ) );
  const int height = std::max( 1, static_cast< int >( std::ceil( h * scale ) ) );

  std::vector< uint8_t > ra, rb;
  rasterize_polygon( a, min_x, min_y, scale, width, height, ra );
  rasterize_polygon( b, min_x, min_y, scale, width, height, rb );

  size_t inter = 0;
  size_t uni = 0;
  for( size_t i = 0; i < ra.size(); ++i )
  {
    inter += ( ra[i] & rb[i] );
    uni += ( ra[i] | rb[i] );
  }

  return uni ? static_cast< double >( inter ) / uni : 0.0;
}

inline uint64_t
pair_key( int computed_all_index, int gt_all_index )
{
  return ( static_cast< uint64_t >( static_cast< uint32_t >( computed_all_index ) ) << 32 )
       | static_cast< uint32_t >( gt_all_index );
}

} // namespace

// =============================================================================
// Private implementation class

class model_evaluator::priv
{
public:
  priv()
    : m_logger( kv::get_logger( "viame.core.evaluate_models" ) )
  {}

  // Configuration
  evaluation_config m_config;

  // Logger
  kv::logger_handle_t m_logger;

  // Loaded data
  std::vector< detection > m_computed;
  std::vector< detection > m_groundtruth;

  // -------------------------------------------------------------------------
  // Cached data for performance optimization

  /// Frame indices for computed detections: frame_id -> [indices into m_computed]
  std::map< int, std::vector< size_t > > m_computed_by_frame;

  /// Frame indices for ground truth: frame_id -> [indices into m_groundtruth]
  std::map< int, std::vector< size_t > > m_gt_by_frame;

  /// Sorted list of all frame IDs
  std::vector< int > m_frame_list;

  /// Per-frame IoU matrices: frame_id -> [computed_idx][gt_idx] -> IoU
  std::map< int, std::vector< std::vector< double > > > m_iou_matrices;

  /// Per-frame matching results
  std::map< int, frame_matches > m_frame_matches;

  /// Track length caches
  std::map< int, int > m_gt_track_lengths;
  std::map< int, int > m_comp_track_lengths;

  /// Unique track IDs
  std::set< int > m_gt_track_ids;
  std::set< int > m_comp_track_ids;

  // -------------------------------------------------------------------------
  // File parsing

  /// Parse a VIAME CSV. Ground truth is never confidence filtered; the
  /// configured confidence threshold only applies to computed detections.
  ///
  /// Frame and track IDs are remapped into a global namespace so that IDs from
  /// different sequences never collide (see remap_frame_id / remap_track_id).
  /// Map a class name through the configured synonyms, or return it unchanged.
  std::string canonical_label( const std::string& name ) const
  {
    auto it = m_config.label_synonyms.find( name );
    return ( it != m_config.label_synonyms.end() ) ? it->second : name;
  }

  /// Unfiltered copies kept by evaluate() so a sweep can re-filter cheaply
  std::vector< detection > m_computed_all;
  std::vector< detection > m_groundtruth_all;

  /// Read a non-CSV format through the matching kwiver reader plugin.
  bool parse_via_kwiver( const std::string& filepath,
                         std::vector< detection >& detections,
                         bool is_ground_truth,
                         int sequence_id );

  bool parse_viame_csv( const std::string& filepath,
                        std::vector< detection >& detections,
                        bool is_ground_truth,
                        int sequence_id );

  /// Map a per-sequence frame ID onto a globally unique frame key
  int remap_frame_id( int sequence_id, int frame_id );

  /// Map a per-sequence track ID onto a globally unique track key
  int remap_track_id( int sequence_id, int track_id, bool is_ground_truth );

  // -------------------------------------------------------------------------
  // Matching and caching

  /// Polygon IoU for every same-frame pair whose boxes overlap and which carry
  /// a polygon on both sides, keyed by the pair's unfiltered indices. Filled
  /// once per load so that a sweep, which rebuilds the box caches at every
  /// threshold, never rasterises the same pair twice.
  std::unordered_map< uint64_t, double > m_polygon_iou;

  void precompute_polygon_ious();

  /// Cached polygon IoU of a matched pair, or -1 when either side has none
  double polygon_iou_for( const detection& comp, const detection& gt ) const
  {
    if( !comp.has_polygon() || !gt.has_polygon() )
    {
      return -1.0;
    }
    auto it = m_polygon_iou.find( pair_key( comp.all_index, gt.all_index ) );
    return ( it != m_polygon_iou.end() ) ? it->second : 0.0;
  }

  double compute_box_iou( const detection& a, const detection& b ) const;
  double compute_iou( const detection& a, const detection& b ) const;

  void match_frame_with_matrix(
    const std::vector< std::vector< double > >& iou_matrix,
    size_t num_computed, size_t num_gt,
    double iou_threshold,
    frame_matches& matches );

  void match_frame(
    const std::vector< detection >& computed,
    const std::vector< detection >& groundtruth,
    frame_matches& matches );

  void build_caches();
  void perform_matching();
  void clear_caches();

  // -------------------------------------------------------------------------
  // Metric computation

  void compute_detection_metrics( evaluation_results& results );
  void compute_localization_metrics( evaluation_results& results );
  void compute_mot_metrics( evaluation_results& results );
  void compute_hota_metrics( evaluation_results& results );
  void compute_kwant_metrics( evaluation_results& results );
  void compute_track_quality_metrics( evaluation_results& results );
  void compute_average_precision( evaluation_results& results );
  void compute_multi_threshold_ap( evaluation_results& results );
  void compute_classification_metrics( evaluation_results& results );
  void compute_per_class_metrics( evaluation_results& results );
  void compute_maxn_metrics( evaluation_results& results );

  // -------------------------------------------------------------------------
  // Average precision helpers
  //
  // All AP values use confidence-ordered matching (a higher confidence
  // detection always gets first claim on a ground truth box) followed by
  // all-point interpolation of the PR curve. This is the COCO convention.

  /// Compute AP from a list of (confidence, is_true_positive) pairs
  static double ap_from_scored( std::vector< std::pair< double, bool > >& dets,
                                double total_gt );

  /// Compute AP over all loaded data at the given IoU threshold, reusing the
  /// cached per-frame IoU matrices
  double compute_ap_cached( double iou_thresh ) const;

  /// Compute AP over an arbitrary subset (used for per-class AP), computing
  /// IoU on the fly
  double compute_ap_subset( const std::vector< detection >& computed,
                            const std::vector< detection >& groundtruth,
                            double iou_thresh ) const;

  // -------------------------------------------------------------------------
  // Per-track KWANT statistics, retained for histogram generation

  std::vector< double > m_comp_track_purities;
  std::vector< double > m_comp_track_continuities;

  // Frame/track ID remapping tables, keyed by (sequence_id, original id)
  std::map< std::pair< int, int >, int > m_frame_id_map;
  std::map< std::pair< int, int >, int > m_gt_track_id_map;
  std::map< std::pair< int, int >, int > m_comp_track_id_map;
  int m_next_frame_key = 0;
  int m_next_track_key = 0;

  /// Frame rate read from each sequence's CSV metadata line, when it has one
  std::map< int, double > m_sequence_fps;
};

// =============================================================================
// CSV parsing

int
model_evaluator::priv::remap_frame_id( int sequence_id, int frame_id )
{
  auto key = std::make_pair( sequence_id, frame_id );
  auto it = m_frame_id_map.find( key );
  if( it != m_frame_id_map.end() )
  {
    return it->second;
  }
  int mapped = m_next_frame_key++;
  m_frame_id_map[key] = mapped;
  return mapped;
}

int
model_evaluator::priv::remap_track_id( int sequence_id, int track_id,
                                       bool is_ground_truth )
{
  if( track_id < 0 )
  {
    return -1;
  }

  auto& table = is_ground_truth ? m_gt_track_id_map : m_comp_track_id_map;
  auto key = std::make_pair( sequence_id, track_id );
  auto it = table.find( key );
  if( it != table.end() )
  {
    return it->second;
  }
  int mapped = m_next_track_key++;
  table[key] = mapped;
  return mapped;
}


bool
model_evaluator::priv::parse_via_kwiver( const std::string& filepath,
                                         std::vector< detection >& detections,
                                         bool is_ground_truth,
                                         int sequence_id )
{
  namespace kv = viame;

  kv::algo::detected_object_set_input_sptr reader;

  try
  {
    auto config = kv::config_block::empty_config();
    config->set_value( "reader:type", m_config.input_format );
    kv::set_nested_algo_configuration< kv::algo::detected_object_set_input >(
      "reader", config, reader );
  }
  catch( const std::exception& e )
  {
    LOG_ERROR( m_logger, "Could not create reader for format '"
               << m_config.input_format << "': " << e.what() );
    return false;
  }

  if( !reader )
  {
    LOG_ERROR( m_logger, "No reader registered for input format: "
               << m_config.input_format );
    return false;
  }

  const size_t initial_count = detections.size();

  try
  {
    reader->open( filepath );
  }
  catch( const std::exception& e )
  {
    LOG_ERROR( m_logger, "Failed to open " << filepath << ": " << e.what() );
    return false;
  }

  kv::detected_object_set_sptr set;
  std::string image_name;
  int frame_counter = 0;

  // These formats carry no frame index, only an ordered stream of image names,
  // so frames are numbered by arrival. Both sides are read the same way, which
  // keeps computed and groundtruth aligned as long as they list the same
  // images in the same order.
  while( reader->read_set( set, image_name ) )
  {
    const int frame_id = remap_frame_id( sequence_id, frame_counter++ );

    if( !set )
    {
      continue;
    }

    int local_id = 0;
    for( const auto det_sptr : *set )
    {
      if( !det_sptr )
      {
        continue;
      }

      detection det;
      const auto bbox = det_sptr->bounding_box();
      det.x1 = bbox.min_x();
      det.y1 = bbox.min_y();
      det.x2 = bbox.max_x();
      det.y2 = bbox.max_y();
      det.frame_id = frame_id;
      det.orig_frame_id = frame_counter - 1;
      det.sequence_id = sequence_id;
      det.frame_name = image_name;
      det.id = local_id;
      det.track_id = remap_track_id( sequence_id, local_id, is_ground_truth );
      local_id++;

      det.confidence = det_sptr->confidence();
      det.aux_confidence = det.confidence;
      det.class_name = m_config.default_label.empty() ? "unknown"
                                                      : m_config.default_label;
      det.class_confidence = det.confidence;

      if( auto type = det_sptr->type() )
      {
        double best = -std::numeric_limits< double >::max();
        for( const auto& name : type->class_names() )
        {
          const double score = type->score( name );
          const std::string mapped = canonical_label( name );
          det.class_scores.emplace_back( mapped, score );
          if( score > best )
          {
            best = score;
            det.class_name = mapped;
            det.class_confidence = score;
          }
        }
      }

      if( !m_config.use_aux_confidence )
      {
        det.confidence = det.class_confidence;
      }

      for( const auto& kp : det_sptr->keypoints() )
      {
        if( kp.first == "head" )
        {
          det.has_head = true;
          det.head_x = kp.second.value()[0];
          det.head_y = kp.second.value()[1];
        }
        else if( kp.first == "tail" )
        {
          det.has_tail = true;
          det.tail_x = kp.second.value()[0];
          det.tail_y = kp.second.value()[1];
        }
      }

      if( !std::isfinite( det.x1 ) || !std::isfinite( det.y1 ) ||
          !std::isfinite( det.x2 ) || !std::isfinite( det.y2 ) ||
          !std::isfinite( det.confidence ) )
      {
        continue;
      }

      if( !m_config.frame_whitelist.empty() &&
          !m_config.frame_whitelist.count( det.frame_name ) )
      {
        continue;
      }

      if( is_ground_truth || det.confidence >= m_config.confidence_threshold )
      {
        detections.push_back( det );
      }
    }
  }

  reader->close();

  LOG_INFO( m_logger, "Loaded " << ( detections.size() - initial_count )
            << " detections from " << filepath << " as "
            << m_config.input_format );
  return true;
}

bool
model_evaluator::priv::parse_viame_csv( const std::string& filepath,
                                        std::vector< detection >& detections,
                                        bool is_ground_truth,
                                        int sequence_id )
{
  std::ifstream file( filepath );
  if( !file.is_open() )
  {
    LOG_ERROR( m_logger, "Failed to open file: " << filepath );
    return false;
  }

  std::string line;
  int line_num = 0;
  size_t initial_count = detections.size();

  while( std::getline( file, line ) )
  {
    line_num++;

    // Skip empty lines and comments
    if( line.empty() || line[0] == '#' )
    {
      continue;
    }

    // Parse CSV line, honoring quoted fields, then unpack any exporter that
    // quoted the whole species/confidence run into one column
    std::vector< std::string > tokens;
    tokenize_viame_csv_line( line, tokens );
    expand_packed_viame_csv_pairs( tokens );

    for( auto& tok : tokens )
    {
      size_t start = tok.find_first_not_of( " \t" );
      size_t end = tok.find_last_not_of( " \t" );
      if( start != std::string::npos )
      {
        tok = tok.substr( start, end - start + 1 );
      }
    }

    // Minimum 9 columns required for VIAME CSV
    if( tokens.size() < 9 )
    {
      LOG_WARN( m_logger, "Skipping malformed line " << line_num
                << " in " << filepath << " (only " << tokens.size() << " columns)" );
      continue;
    }

    try
    {
      detection det;

      // Column 0: Detection or Track ID
      det.id = std::stoi( tokens[0] );

      // In VIAME CSV, the ID column is the track ID. Remap it so that IDs
      // reused across sequences do not collide.
      det.track_id = remap_track_id( sequence_id, det.id, is_ground_truth );

      // Column 1: Video or Image Identifier
      det.frame_name = tokens[1];

      // Column 2: Frame number, remapped into the global frame namespace so
      // frame 0 of one sequence is never matched against frame 0 of another
      det.orig_frame_id = std::stoi( tokens[2] );
      det.frame_id = remap_frame_id( sequence_id, det.orig_frame_id );
      det.sequence_id = sequence_id;

      // Columns 3-6: Bounding box (x1, y1, x2, y2)
      det.x1 = std::stod( tokens[3] );
      det.y1 = std::stod( tokens[4] );
      det.x2 = std::stod( tokens[5] );
      det.y2 = std::stod( tokens[6] );

      // Column 7: Detection confidence
      det.confidence = std::stod( tokens[7] );
      det.aux_confidence = det.confidence;

      if( !std::isfinite( det.x1 ) || !std::isfinite( det.y1 ) ||
          !std::isfinite( det.x2 ) || !std::isfinite( det.y2 ) ||
          !std::isfinite( det.confidence ) )
      {
        LOG_WARN( m_logger, "Skipping line " << line_num << " in " << filepath
                  << ": non-finite box or confidence value" );
        continue;
      }

      // Column 8: Target length, negative or empty when not measured
      if( !tokens[8].empty() )
      {
        try
        {
          const double len = std::stod( tokens[8] );
          if( std::isfinite( len ) && len > 0.0 )
          {
            det.length = len;
          }
        }
        catch( const std::exception& )
        {
        }
      }

      // Columns 9+: (class, score) pairs. Take the highest scoring pair as the
      // primary class rather than assuming the first pair is the best.
      det.class_name = "unknown";
      det.class_confidence = det.confidence;

      if( tokens.size() >= 10 && !tokens[9].empty() )
      {
        det.class_name = canonical_label( tokens[9] );
        double best_score = -std::numeric_limits< double >::max();
        bool have_score = false;

        for( size_t t = 9; t + 1 < tokens.size(); t += 2 )
        {
          if( tokens[t].empty() )
          {
            break;
          }

          double score = 0.0;
          try
          {
            score = std::stod( tokens[t + 1] );
          }
          catch( const std::exception& )
          {
            break;  // Not a (class, score) pair, stop scanning
          }

          if( !std::isfinite( score ) )
          {
            continue;
          }

          const std::string mapped = canonical_label( tokens[t] );
          det.class_scores.emplace_back( mapped, score );

          if( score > best_score )
          {
            best_score = score;
            det.class_name = mapped;
            have_score = true;
          }
        }

        if( have_score )
        {
          det.class_confidence = best_score;
        }
      }

      // Geometry annotations follow the class pairs: "(poly) x y x y ...",
      // "(kp) head x y" and "(kp) tail x y". Holes and attributes are ignored.
      for( size_t t = 9; t < tokens.size(); ++t )
      {
        const std::string& tok = tokens[t];
        if( tok.compare( 0, 6, "(poly)" ) == 0 )
        {
          std::istringstream coords( tok.substr( 6 ) );
          double x, y;
          std::vector< std::pair< double, double > > poly;
          while( coords >> x >> y )
          {
            if( std::isfinite( x ) && std::isfinite( y ) )
            {
              poly.emplace_back( x, y );
            }
          }
          // The first outline wins; a second (poly) on the same row is a
          // disjoint part which the box already spans.
          if( poly.size() >= 3 && det.polygon.empty() )
          {
            det.polygon = std::move( poly );
          }
        }
        else if( tok.compare( 0, 4, "(kp)" ) == 0 )
        {
          std::istringstream kp( tok.substr( 4 ) );
          std::string name;
          double x, y;
          if( kp >> name >> x >> y && std::isfinite( x ) && std::isfinite( y ) )
          {
            if( name == "head" )
            {
              det.has_head = true;
              det.head_x = x;
              det.head_y = y;
            }
            else if( name == "tail" )
            {
              det.has_tail = true;
              det.tail_x = x;
              det.tail_y = y;
            }
          }
        }
      }

      if( det.class_name == "unknown" && !m_config.default_label.empty() )
      {
        det.class_name = m_config.default_label;
      }

      // Which confidence drives ranking and thresholding. The per-class score
      // is the default, matching how these files are normally interpreted;
      // --aux-confidence selects the column 7 objectness instead.
      if( !m_config.use_aux_confidence )
      {
        det.confidence = det.class_confidence;
      }

      // A frame list restricts scoring to named frames. Applied to both sides
      // so an excluded frame contributes neither detections nor missed
      // groundtruth, rather than counting as pure false negatives.
      if( !m_config.frame_whitelist.empty() &&
          !m_config.frame_whitelist.count( det.frame_name ) )
      {
        continue;
      }

      // Ground truth is never confidence filtered: GT rows routinely carry a
      // confidence of 0, -1, or a placeholder, and dropping them would delete
      // false negatives and inflate recall.
      if( is_ground_truth || det.confidence >= m_config.confidence_threshold )
      {
        detections.push_back( det );
      }
    }
    catch( const std::exception& e )
    {
      LOG_WARN( m_logger, "Failed to parse line " << line_num
                << " in " << filepath << ": " << e.what() );
    }
  }

  LOG_INFO( m_logger, "Loaded " << ( detections.size() - initial_count )
            << " detections from " << filepath );

  return true;
}

// =============================================================================
// IoU computation

double
model_evaluator::priv::compute_iou( const detection& a, const detection& b ) const
{
  if( m_config.match_mode == "polygon" )
  {
    const double poly = polygon_iou_for( a, b );
    if( poly >= 0.0 )
    {
      return poly;
    }
  }
  return compute_box_iou( a, b );
}

double
model_evaluator::priv::compute_box_iou( const detection& a, const detection& b ) const
{
  // Compute intersection
  double ix1 = std::max( a.x1, b.x1 );
  double iy1 = std::max( a.y1, b.y1 );
  double ix2 = std::min( a.x2, b.x2 );
  double iy2 = std::min( a.y2, b.y2 );

  double iw = std::max( 0.0, ix2 - ix1 );
  double ih = std::max( 0.0, iy2 - iy1 );
  double intersection = iw * ih;

  // Compute union
  double area_a = a.area();
  double area_b = b.area();
  double union_area = area_a + area_b - intersection;

  if( union_area <= 0.0 )
  {
    return 0.0;
  }

  return intersection / union_area;
}

// =============================================================================
// Polygon IoU cache

void
model_evaluator::priv::precompute_polygon_ious()
{
  m_polygon_iou.clear();

  std::map< int, std::vector< size_t > > comp_by_frame;
  std::map< int, std::vector< size_t > > gt_by_frame;
  bool any_polygons = false;

  for( size_t i = 0; i < m_computed.size(); ++i )
  {
    if( m_computed[i].has_polygon() )
    {
      comp_by_frame[m_computed[i].frame_id].push_back( i );
      any_polygons = true;
    }
  }
  for( size_t i = 0; i < m_groundtruth.size(); ++i )
  {
    if( m_groundtruth[i].has_polygon() )
    {
      gt_by_frame[m_groundtruth[i].frame_id].push_back( i );
    }
  }

  if( !any_polygons || gt_by_frame.empty() )
  {
    return;
  }

  // Resolve both index lists up front. Looking them up inside the parallel
  // loop meant calling std::map::operator[] -- a mutating member -- on two
  // shared maps from every thread at once, which is a data race even though
  // every key is already present.
  std::vector< std::pair< const std::vector< size_t >*,
                          const std::vector< size_t >* > > frames;
  for( const auto& p : comp_by_frame )
  {
    auto gt_it = gt_by_frame.find( p.first );
    if( gt_it != gt_by_frame.end() )
    {
      frames.emplace_back( &p.second, &gt_it->second );
    }
  }

  #ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic)
  #endif
  for( int fi = 0; fi < static_cast< int >( frames.size() ); ++fi )
  {
    std::vector< std::pair< uint64_t, double > > local;
    const auto& comp_indices = *frames[fi].first;
    const auto& gt_indices = *frames[fi].second;

    for( size_t ci : comp_indices )
    {
      for( size_t gi : gt_indices )
      {
        const auto& c = m_computed[ci];
        const auto& g = m_groundtruth[gi];
        // Outlines live inside their boxes, so disjoint boxes mean disjoint
        // polygons and the pair can be left out of the cache as a zero
        if( compute_box_iou( c, g ) <= 0.0 )
        {
          continue;
        }
        local.emplace_back( pair_key( c.all_index, g.all_index ),
                            polygon_iou( c.polygon, g.polygon ) );
      }
    }

    #ifdef _OPENMP
    #pragma omp critical
    #endif
    {
      for( const auto& kv : local )
      {
        m_polygon_iou[kv.first] = kv.second;
      }
    }
  }

  LOG_INFO( m_logger, "Cached polygon overlaps for " << m_polygon_iou.size()
            << " candidate pairs" );
}

// =============================================================================
// Frame-level matching using pre-computed IoU matrix

void
model_evaluator::priv::match_frame_with_matrix(
  const std::vector< std::vector< double > >& iou_matrix,
  size_t num_computed, size_t num_gt,
  double iou_threshold,
  frame_matches& matches )
{
  matches.matches.clear();
  matches.false_positives.clear();
  matches.false_negatives.clear();

  if( num_computed == 0 && num_gt == 0 )
  {
    return;
  }

  if( num_computed == 0 )
  {
    matches.false_negatives.reserve( num_gt );
    for( size_t i = 0; i < num_gt; i++ )
    {
      matches.false_negatives.push_back( static_cast< int >( i ) );
    }
    return;
  }

  if( num_gt == 0 )
  {
    matches.false_positives.reserve( num_computed );
    for( size_t i = 0; i < num_computed; i++ )
    {
      matches.false_positives.push_back( static_cast< int >( i ) );
    }
    return;
  }

  // Greedy matching using pre-computed IoU matrix
  std::vector< bool > computed_matched( num_computed, false );
  std::vector< bool > gt_matched( num_gt, false );

  // Create sorted list of all potential matches
  std::vector< std::tuple< double, int, int > > potential_matches;
  potential_matches.reserve( num_computed * num_gt / 4 );  // Estimate

  for( size_t i = 0; i < num_computed; i++ )
  {
    for( size_t j = 0; j < num_gt; j++ )
    {
      if( iou_matrix[i][j] >= iou_threshold )
      {
        potential_matches.emplace_back( iou_matrix[i][j], i, j );
      }
    }
  }

  // Sort by IoU descending
  std::sort( potential_matches.begin(), potential_matches.end(),
    []( const auto& a, const auto& b ) { return std::get<0>( a ) > std::get<0>( b ); } );

  // Greedily assign matches
  matches.matches.reserve( std::min( num_computed, num_gt ) );

  for( const auto& pm : potential_matches )
  {
    int ci = std::get<1>( pm );
    int gi = std::get<2>( pm );

    if( !computed_matched[ci] && !gt_matched[gi] )
    {
      detection_match dm;
      dm.computed_idx = ci;
      dm.gt_idx = gi;
      dm.iou = std::get<0>( pm );
      matches.matches.push_back( dm );

      computed_matched[ci] = true;
      gt_matched[gi] = true;
    }
  }

  // Collect false positives (unmatched computed)
  for( size_t i = 0; i < num_computed; i++ )
  {
    if( !computed_matched[i] )
    {
      matches.false_positives.push_back( static_cast< int >( i ) );
    }
  }

  // Collect false negatives (unmatched ground truth)
  for( size_t j = 0; j < num_gt; j++ )
  {
    if( !gt_matched[j] )
    {
      matches.false_negatives.push_back( static_cast< int >( j ) );
    }
  }
}

// =============================================================================
// Match detections for a single frame (computes IoU on the fly)
// Used for per-class metrics where we don't have pre-computed IoU matrices

void
model_evaluator::priv::match_frame(
  const std::vector< detection >& computed,
  const std::vector< detection >& groundtruth,
  frame_matches& matches )
{
  size_t num_comp = computed.size();
  size_t num_gt = groundtruth.size();

  // Compute IoU matrix for this frame
  std::vector< std::vector< double > > iou_matrix;
  if( num_comp > 0 && num_gt > 0 )
  {
    iou_matrix.resize( num_comp, std::vector< double >( num_gt, 0.0 ) );
    for( size_t ci = 0; ci < num_comp; ci++ )
    {
      for( size_t gi = 0; gi < num_gt; gi++ )
      {
        iou_matrix[ci][gi] = compute_iou( computed[ci], groundtruth[gi] );
      }
    }
  }

  // Delegate to matrix-based matching
  match_frame_with_matrix( iou_matrix, num_comp, num_gt,
                           m_config.iou_threshold, matches );
}

// =============================================================================
// Build cached data structures for efficient processing

void
model_evaluator::priv::build_caches()
{
  // Clear existing caches
  clear_caches();

  // Build frame groupings
  for( size_t i = 0; i < m_computed.size(); i++ )
  {
    int frame_id = m_computed[i].frame_id;
    m_computed_by_frame[frame_id].push_back( i );

    // Cache track info
    int track_id = m_computed[i].track_id;
    if( track_id >= 0 )
    {
      m_comp_track_lengths[track_id]++;
      m_comp_track_ids.insert( track_id );
    }
  }

  for( size_t i = 0; i < m_groundtruth.size(); i++ )
  {
    int frame_id = m_groundtruth[i].frame_id;
    m_gt_by_frame[frame_id].push_back( i );

    // Cache track info
    int track_id = m_groundtruth[i].track_id;
    if( track_id >= 0 )
    {
      m_gt_track_lengths[track_id]++;
      m_gt_track_ids.insert( track_id );
    }
  }

  // Build sorted frame list
  std::set< int > all_frames;
  for( const auto& p : m_computed_by_frame )
  {
    all_frames.insert( p.first );
  }
  for( const auto& p : m_gt_by_frame )
  {
    all_frames.insert( p.first );
  }
  m_frame_list.assign( all_frames.begin(), all_frames.end() );

  // Pre-compute IoU matrices for all frames
  m_iou_matrices.clear();

  #ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic)
  #endif
  for( int fi = 0; fi < static_cast<int>( m_frame_list.size() ); fi++ )
  {
    int frame_id = m_frame_list[fi];

    auto comp_it = m_computed_by_frame.find( frame_id );
    auto gt_it = m_gt_by_frame.find( frame_id );

    size_t num_comp = ( comp_it != m_computed_by_frame.end() ) ?
                      comp_it->second.size() : 0;
    size_t num_gt = ( gt_it != m_gt_by_frame.end() ) ?
                    gt_it->second.size() : 0;

    std::vector< std::vector< double > > iou_matrix(
      num_comp, std::vector< double >( num_gt, 0.0 ) );

    if( num_comp > 0 && num_gt > 0 )
    {
      const auto& comp_indices = comp_it->second;
      const auto& gt_indices = gt_it->second;

      for( size_t i = 0; i < num_comp; i++ )
      {
        for( size_t j = 0; j < num_gt; j++ )
        {
          iou_matrix[i][j] = compute_iou(
            m_computed[comp_indices[i]],
            m_groundtruth[gt_indices[j]] );
        }
      }
    }

    #ifdef _OPENMP
    #pragma omp critical
    #endif
    {
      m_iou_matrices[frame_id] = std::move( iou_matrix );
    }
  }

  LOG_INFO( m_logger, "Built caches: " << m_frame_list.size() << " frames, "
            << m_comp_track_ids.size() << " computed tracks, "
            << m_gt_track_ids.size() << " GT tracks" );
}

void
model_evaluator::priv::clear_caches()
{
  m_computed_by_frame.clear();
  m_gt_by_frame.clear();
  m_frame_list.clear();
  m_iou_matrices.clear();
  m_frame_matches.clear();
  m_gt_track_lengths.clear();
  m_comp_track_lengths.clear();
  m_gt_track_ids.clear();
  m_comp_track_ids.clear();
}

// =============================================================================
// Perform matching using cached IoU matrices

void
model_evaluator::priv::perform_matching()
{
  m_frame_matches.clear();

  #ifdef _OPENMP
  std::vector< std::pair< int, frame_matches > > results( m_frame_list.size() );

  #pragma omp parallel for schedule(dynamic)
  for( int fi = 0; fi < static_cast<int>( m_frame_list.size() ); fi++ )
  {
    int frame_id = m_frame_list[fi];

    auto comp_it = m_computed_by_frame.find( frame_id );
    auto gt_it = m_gt_by_frame.find( frame_id );

    size_t num_comp = ( comp_it != m_computed_by_frame.end() ) ?
                      comp_it->second.size() : 0;
    size_t num_gt = ( gt_it != m_gt_by_frame.end() ) ?
                    gt_it->second.size() : 0;

    frame_matches fm;
    auto iou_it = m_iou_matrices.find( frame_id );
    if( iou_it != m_iou_matrices.end() )
    {
      match_frame_with_matrix( iou_it->second, num_comp, num_gt,
                               m_config.iou_threshold, fm );
    }
    else
    {
      match_frame_with_matrix( {}, num_comp, num_gt,
                               m_config.iou_threshold, fm );
    }

    results[fi] = { frame_id, std::move( fm ) };
  }

  // Collect results
  for( auto& r : results )
  {
    m_frame_matches[r.first] = std::move( r.second );
  }

  #else
  // Non-OpenMP version
  for( int frame_id : m_frame_list )
  {
    auto comp_it = m_computed_by_frame.find( frame_id );
    auto gt_it = m_gt_by_frame.find( frame_id );

    size_t num_comp = ( comp_it != m_computed_by_frame.end() ) ?
                      comp_it->second.size() : 0;
    size_t num_gt = ( gt_it != m_gt_by_frame.end() ) ?
                    gt_it->second.size() : 0;

    frame_matches fm;
    auto iou_it = m_iou_matrices.find( frame_id );
    if( iou_it != m_iou_matrices.end() )
    {
      match_frame_with_matrix( iou_it->second, num_comp, num_gt,
                               m_config.iou_threshold, fm );
    }

    m_frame_matches[frame_id] = std::move( fm );
  }
  #endif
}

// =============================================================================
// Detection metrics computation

void
model_evaluator::priv::compute_detection_metrics( evaluation_results& results )
{
  double tp = 0, fp = 0, fn = 0;
  double total_iou = 0;

  for( const auto& fm_pair : m_frame_matches )
  {
    const auto& fm = fm_pair.second;
    tp += fm.matches.size();
    fp += fm.false_positives.size();
    fn += fm.false_negatives.size();

    for( const auto& m : fm.matches )
    {
      total_iou += m.iou;
    }
  }

  results.true_positives = tp;
  results.false_positives = fp;
  results.false_negatives = fn;

  // Precision
  if( tp + fp > 0 )
  {
    results.precision = tp / ( tp + fp );
  }

  // Recall
  if( tp + fn > 0 )
  {
    results.recall = tp / ( tp + fn );
  }

  // F1 Score
  if( results.precision + results.recall > 0 )
  {
    results.f1_score = 2.0 * results.precision * results.recall /
                       ( results.precision + results.recall );
  }

  // False Discovery Rate = FP / (FP + TP)
  if( fp + tp > 0 )
  {
    results.false_discovery_rate = fp / ( fp + tp );
  }

  // Miss Rate = FN / (FN + TP)
  if( fn + tp > 0 )
  {
    results.miss_rate = fn / ( fn + tp );
  }

  // Matthews Correlation Coefficient.
  //
  // The textbook form needs true negatives, which are undefined for object
  // detection (there is no enumerable set of negative boxes). Substituting
  // TN = 0 into it yields -sqrt(FP*FN / ((TP+FP)(TP+FN))), which is negative
  // for any detector with both a false positive and a miss, so instead use the
  // standard TN-free approximation expressed in precision and recall.
  if( tp + fp > 0 && tp + fn > 0 )
  {
    const double ppv = results.precision;
    const double tpr = results.recall;

    results.mcc = std::sqrt( ppv * tpr ) -
                  std::sqrt( ( 1.0 - ppv ) * ( 1.0 - tpr ) );
  }

  // MOTP (average IoU on matches)
  if( tp > 0 )
  {
    results.motp = total_iou / tp;
  }

  // Statistics (use cached data)
  results.total_gt_objects = m_groundtruth.size();
  results.total_computed = m_computed.size();
  results.total_frames = m_frame_list.size();
  results.total_gt_tracks = m_gt_track_ids.size();
  results.total_computed_tracks = m_comp_track_ids.size();
}

// =============================================================================
// Localization quality metrics

void
model_evaluator::priv::compute_localization_metrics( evaluation_results& results )
{
  std::vector< double > ious;
  std::vector< double > center_distances;
  std::vector< double > size_errors;
  std::vector< double > polygon_ious;
  std::vector< double > head_errors;
  std::vector< double > tail_errors;
  std::vector< double > length_errors;
  double head_hits = 0.0;
  double tail_hits = 0.0;
  double length_ape_sum = 0.0;
  size_t length_ape_count = 0;
  size_t keypoint_pairs = 0;

  // Reserve space based on expected number of matches
  size_t expected_matches = std::min( m_computed.size(), m_groundtruth.size() );
  ious.reserve( expected_matches );
  center_distances.reserve( expected_matches );
  size_errors.reserve( expected_matches );

  for( const auto& fm_pair : m_frame_matches )
  {
    int frame_id = fm_pair.first;
    const auto& fm = fm_pair.second;

    auto comp_it = m_computed_by_frame.find( frame_id );
    auto gt_it = m_gt_by_frame.find( frame_id );

    if( comp_it == m_computed_by_frame.end() || gt_it == m_gt_by_frame.end() )
    {
      continue;
    }

    const auto& comp_indices = comp_it->second;
    const auto& gt_indices = gt_it->second;

    for( const auto& m : fm.matches )
    {
      if( m.computed_idx < 0 || m.gt_idx < 0 )
      {
        continue;
      }
      if( static_cast< size_t >( m.computed_idx ) >= comp_indices.size() ||
          static_cast< size_t >( m.gt_idx ) >= gt_indices.size() )
      {
        continue;
      }

      // Direct access to original data using cached indices
      const auto& comp = m_computed[comp_indices[m.computed_idx]];
      const auto& gt = m_groundtruth[gt_indices[m.gt_idx]];

      // IoU
      ious.push_back( m.iou );

      // Center distance
      double dx = comp.cx() - gt.cx();
      double dy = comp.cy() - gt.cy();
      center_distances.push_back( std::sqrt( dx * dx + dy * dy ) );

      // Relative size error: |area_comp - area_gt| / area_gt
      double gt_area = gt.area();
      if( gt_area > 0 )
      {
        double size_err = std::abs( comp.area() - gt_area ) / gt_area;
        size_errors.push_back( size_err );
      }

      const double poly_iou = polygon_iou_for( comp, gt );
      if( poly_iou >= 0.0 )
      {
        polygon_ious.push_back( poly_iou );
      }

      // Keypoints are judged against the groundtruth's own scale so a miss
      // on a large animal and a small one weigh the same: the head-to-tail
      // distance when annotated, else the recorded length, else the box
      double reference = gt.keypoint_length();
      if( reference <= 0.0 )
      {
        reference = ( gt.length > 0.0 )
          ? gt.length
          : std::sqrt( gt.width() * gt.width() + gt.height() * gt.height() );
      }
      const double tolerance = m_config.keypoint_threshold * reference;

      bool any_keypoint = false;
      if( comp.has_head && gt.has_head )
      {
        const double dx = comp.head_x - gt.head_x;
        const double dy = comp.head_y - gt.head_y;
        const double err = std::sqrt( dx * dx + dy * dy );
        head_errors.push_back( err );
        head_hits += ( err <= tolerance ) ? 1.0 : 0.0;
        any_keypoint = true;
      }
      if( comp.has_tail && gt.has_tail )
      {
        const double dx = comp.tail_x - gt.tail_x;
        const double dy = comp.tail_y - gt.tail_y;
        const double err = std::sqrt( dx * dx + dy * dy );
        tail_errors.push_back( err );
        tail_hits += ( err <= tolerance ) ? 1.0 : 0.0;
        any_keypoint = true;
      }
      if( any_keypoint )
      {
        keypoint_pairs++;
      }

      const double comp_len = comp.measured_length();
      const double gt_len = gt.measured_length();
      if( comp_len > 0.0 && gt_len > 0.0 )
      {
        length_errors.push_back( comp_len - gt_len );
        length_ape_sum += std::abs( comp_len - gt_len ) / gt_len;
        length_ape_count++;
      }
    }
  }

  auto mean_of = []( const std::vector< double >& v ) -> double
  {
    return v.empty() ? 0.0
      : std::accumulate( v.begin(), v.end(), 0.0 ) / v.size();
  };

  auto median_of = []( std::vector< double > v ) -> double
  {
    if( v.empty() )
    {
      return 0.0;
    }
    std::sort( v.begin(), v.end() );
    const size_t n = v.size();
    return ( n % 2 == 0 ) ? ( v[n / 2 - 1] + v[n / 2] ) / 2.0 : v[n / 2];
  };

  results.polygon_pairs = static_cast< double >( polygon_ious.size() );
  results.mean_polygon_iou = mean_of( polygon_ious );
  results.median_polygon_iou = median_of( polygon_ious );

  results.keypoint_pairs = static_cast< double >( keypoint_pairs );
  results.head_mean_error = mean_of( head_errors );
  results.tail_mean_error = mean_of( tail_errors );
  results.head_pck = head_errors.empty() ? 0.0 : head_hits / head_errors.size();
  results.tail_pck = tail_errors.empty() ? 0.0 : tail_hits / tail_errors.size();
  {
    const size_t total = head_errors.size() + tail_errors.size();
    if( total > 0 )
    {
      results.keypoint_mean_error =
        ( std::accumulate( head_errors.begin(), head_errors.end(), 0.0 ) +
          std::accumulate( tail_errors.begin(), tail_errors.end(), 0.0 ) ) / total;
      results.keypoint_pck = ( head_hits + tail_hits ) / total;
    }
  }

  results.length_pairs = static_cast< double >( length_errors.size() );
  if( !length_errors.empty() )
  {
    double abs_sum = 0.0;
    double sq_sum = 0.0;
    for( double e : length_errors )
    {
      abs_sum += std::abs( e );
      sq_sum += e * e;
    }
    results.length_mae = abs_sum / length_errors.size();
    results.length_rmse = std::sqrt( sq_sum / length_errors.size() );
    results.length_bias = mean_of( length_errors );
    results.length_mape =
      length_ape_count ? length_ape_sum / length_ape_count : 0.0;
  }

  // Mean IoU
  if( !ious.empty() )
  {
    double sum = std::accumulate( ious.begin(), ious.end(), 0.0 );
    results.mean_iou = sum / ious.size();

    // Median IoU
    std::vector< double > sorted_ious = ious;
    std::sort( sorted_ious.begin(), sorted_ious.end() );
    size_t n = sorted_ious.size();
    if( n % 2 == 0 )
    {
      results.median_iou = ( sorted_ious[n / 2 - 1] + sorted_ious[n / 2] ) / 2.0;
    }
    else
    {
      results.median_iou = sorted_ious[n / 2];
    }
  }

  // Mean center distance
  if( !center_distances.empty() )
  {
    double sum = std::accumulate( center_distances.begin(), center_distances.end(), 0.0 );
    results.mean_center_distance = sum / center_distances.size();
  }

  // Mean size error
  if( !size_errors.empty() )
  {
    double sum = std::accumulate( size_errors.begin(), size_errors.end(), 0.0 );
    results.mean_size_error = sum / size_errors.size();
  }
}

// =============================================================================
// MOT metrics computation

void
model_evaluator::priv::compute_mot_metrics( evaluation_results& results )
{
  if( !m_config.compute_tracking_metrics )
  {
    return;
  }

  double tp = results.true_positives;
  double fp = results.false_positives;
  double fn = results.false_negatives;

  // Get sorted frame list
  std::vector< int > frame_list;
  for( const auto& fm_pair : m_frame_matches )
  {
    frame_list.push_back( fm_pair.first );
  }
  std::sort( frame_list.begin(), frame_list.end() );

  // Track assignment history: gt_track_id -> last computed_track_id
  std::map< int, int > gt_to_computed_assignment;
  // Reverse mapping: computed_track_id -> last gt_track_id
  std::map< int, int > computed_to_gt_assignment;

  // ID switches and fragmentations
  double id_switches = 0;
  double fragmentations = 0;

  // pymotmetrics extended ID switch decomposition
  double num_transfer = 0;  // Computed track transfers to different GT
  double num_ascend = 0;    // Computed track ascends to take over tracking of a GT
  double num_migrate = 0;   // GT migrates to a different computed track

  // Build frame-indexed lookup for original detections
  // Use cached frame groupings
  const auto& computed_by_frame = m_computed_by_frame;
  const auto& gt_by_frame = m_gt_by_frame;

  // Process frames in order
  std::map< int, bool > gt_track_was_matched;  // For fragmentation detection

  for( int frame_id : frame_list )
  {
    const auto& fm = m_frame_matches[frame_id];

    auto comp_it = computed_by_frame.find( frame_id );
    auto gt_it = gt_by_frame.find( frame_id );

    std::vector< detection > frame_computed;
    std::vector< detection > frame_gt;

    if( comp_it != computed_by_frame.end() )
    {
      for( size_t idx : comp_it->second )
      {
        frame_computed.push_back( m_computed[idx] );
      }
    }
    if( gt_it != gt_by_frame.end() )
    {
      for( size_t idx : gt_it->second )
      {
        frame_gt.push_back( m_groundtruth[idx] );
      }
    }

    for( const auto& m : fm.matches )
    {
      if( m.computed_idx < 0 || m.gt_idx < 0 )
      {
        continue;
      }
      if( static_cast< size_t >( m.computed_idx ) >= frame_computed.size() ||
          static_cast< size_t >( m.gt_idx ) >= frame_gt.size() )
      {
        continue;
      }

      int gt_track = frame_gt[m.gt_idx].track_id;
      int comp_track = frame_computed[m.computed_idx].track_id;

      if( gt_track < 0 || comp_track < 0 )
      {
        continue;
      }

      // Get previous assignments if they exist
      auto prev_comp_it = gt_to_computed_assignment.find( gt_track );
      auto prev_gt_it = computed_to_gt_assignment.find( comp_track );

      int prev_comp = ( prev_comp_it != gt_to_computed_assignment.end() ) ?
                      prev_comp_it->second : -1;
      int prev_gt = ( prev_gt_it != computed_to_gt_assignment.end() ) ?
                    prev_gt_it->second : -1;

      // Check for ID switch (from GT perspective - migrate)
      if( prev_comp >= 0 && prev_comp != comp_track )
      {
        id_switches++;
        num_migrate++;  // GT migrated to a different computed track

        // Ascend: computed track takes over from another on the same GT
        // This happens when the computed track already existed (was tracking something else)
        if( prev_gt >= 0 )
        {
          num_ascend++;
        }
      }

      // Transfer: computed track switches from one GT to another
      if( prev_gt >= 0 && prev_gt != gt_track )
      {
        num_transfer++;
      }

      // Check for fragmentation (was matched, then not matched, now matched again)
      auto was_matched_it = gt_track_was_matched.find( gt_track );
      if( was_matched_it != gt_track_was_matched.end() && !was_matched_it->second )
      {
        fragmentations++;
      }

      // Update both assignment maps
      gt_to_computed_assignment[gt_track] = comp_track;
      computed_to_gt_assignment[comp_track] = gt_track;
      gt_track_was_matched[gt_track] = true;
    }

    // Mark unmatched GT tracks as not matched this frame
    for( int fn_idx : fm.false_negatives )
    {
      if( static_cast< size_t >( fn_idx ) < frame_gt.size() )
      {
        int gt_track = frame_gt[fn_idx].track_id;
        if( gt_track >= 0 && gt_track_was_matched.count( gt_track ) )
        {
          gt_track_was_matched[gt_track] = false;
        }
      }
    }
  }

  results.id_switches = id_switches;
  results.fragmentations = fragmentations;
  results.num_transfer = num_transfer;
  results.num_ascend = num_ascend;
  results.num_migrate = num_migrate;

  // MOTA = 1 - (FN + FP + ID_switches) / total_gt_objects
  double total_gt = tp + fn;  // Total ground truth detections
  if( total_gt > 0 )
  {
    results.mota = 1.0 - ( fn + fp + id_switches ) / total_gt;
  }

  // -------------------------------------------------------------------------
  // ID metrics (IDF1, IDP, IDR) - Global ID assignment

  // Build global association: count matches per (gt_track, computed_track) pair
  std::map< std::pair< int, int >, int > track_pair_counts;
  std::map< int, int > gt_track_total;
  std::map< int, int > comp_track_total;

  for( int frame_id : frame_list )
  {
    const auto& fm = m_frame_matches[frame_id];

    auto comp_it = computed_by_frame.find( frame_id );
    auto gt_it = gt_by_frame.find( frame_id );

    std::vector< detection > frame_computed;
    std::vector< detection > frame_gt;

    if( comp_it != computed_by_frame.end() )
    {
      for( size_t idx : comp_it->second )
      {
        frame_computed.push_back( m_computed[idx] );
      }
    }
    if( gt_it != gt_by_frame.end() )
    {
      for( size_t idx : gt_it->second )
      {
        frame_gt.push_back( m_groundtruth[idx] );
      }
    }

    // Count GT track occurrences
    for( const auto& d : frame_gt )
    {
      if( d.track_id >= 0 )
      {
        gt_track_total[d.track_id]++;
      }
    }

    // Count computed track occurrences
    for( const auto& d : frame_computed )
    {
      if( d.track_id >= 0 )
      {
        comp_track_total[d.track_id]++;
      }
    }

    // Count matches per track pair
    for( const auto& m : fm.matches )
    {
      if( m.computed_idx < 0 || m.gt_idx < 0 )
      {
        continue;
      }
      if( static_cast< size_t >( m.computed_idx ) >= frame_computed.size() ||
          static_cast< size_t >( m.gt_idx ) >= frame_gt.size() )
      {
        continue;
      }

      int gt_track = frame_gt[m.gt_idx].track_id;
      int comp_track = frame_computed[m.computed_idx].track_id;

      if( gt_track >= 0 && comp_track >= 0 )
      {
        track_pair_counts[{ gt_track, comp_track }]++;
      }
    }
  }

  // Find optimal global assignment (greedy approximation)
  std::vector< std::tuple< int, int, int > > sorted_pairs;
  for( const auto& p : track_pair_counts )
  {
    sorted_pairs.emplace_back( p.second, p.first.first, p.first.second );
  }
  std::sort( sorted_pairs.begin(), sorted_pairs.end(),
    []( const auto& a, const auto& b ) { return std::get<0>( a ) > std::get<0>( b ); } );

  std::set< int > assigned_gt, assigned_comp;
  double idtp = 0;

  for( const auto& sp : sorted_pairs )
  {
    int count = std::get<0>( sp );
    int gt_id = std::get<1>( sp );
    int comp_id = std::get<2>( sp );

    if( assigned_gt.count( gt_id ) == 0 && assigned_comp.count( comp_id ) == 0 )
    {
      idtp += count;
      assigned_gt.insert( gt_id );
      assigned_comp.insert( comp_id );
    }
  }

  double total_gt_detections = 0;
  for( const auto& p : gt_track_total )
  {
    total_gt_detections += p.second;
  }

  double total_comp_detections = 0;
  for( const auto& p : comp_track_total )
  {
    total_comp_detections += p.second;
  }

  double idfn = total_gt_detections - idtp;
  double idfp = total_comp_detections - idtp;

  // IDP = IDTP / (IDTP + IDFP)
  if( idtp + idfp > 0 )
  {
    results.idp = idtp / ( idtp + idfp );
  }

  // IDR = IDTP / (IDTP + IDFN)
  if( idtp + idfn > 0 )
  {
    results.idr = idtp / ( idtp + idfn );
  }

  // IDF1 = 2 * IDP * IDR / (IDP + IDR)
  if( results.idp + results.idr > 0 )
  {
    results.idf1 = 2.0 * results.idp * results.idr / ( results.idp + results.idr );
  }

  // -------------------------------------------------------------------------
  // Track quality metrics (mostly tracked/partially tracked/mostly lost)

  std::map< int, int > gt_track_matched_frames;
  std::map< int, int > gt_track_total_frames;

  for( int frame_id : frame_list )
  {
    auto gt_it = gt_by_frame.find( frame_id );
    if( gt_it == gt_by_frame.end() )
    {
      continue;
    }

    std::vector< detection > frame_gt;
    for( size_t idx : gt_it->second )
    {
      frame_gt.push_back( m_groundtruth[idx] );
    }

    // Count total frames for each GT track
    for( const auto& d : frame_gt )
    {
      if( d.track_id >= 0 )
      {
        gt_track_total_frames[d.track_id]++;
      }
    }

    // Count matched frames for each GT track
    const auto& fm = m_frame_matches[frame_id];
    for( const auto& m : fm.matches )
    {
      if( m.gt_idx >= 0 && static_cast< size_t >( m.gt_idx ) < frame_gt.size() )
      {
        int gt_track = frame_gt[m.gt_idx].track_id;
        if( gt_track >= 0 )
        {
          gt_track_matched_frames[gt_track]++;
        }
      }
    }
  }

  double mostly_tracked = 0, partially_tracked = 0, mostly_lost = 0;

  for( const auto& p : gt_track_total_frames )
  {
    int gt_track = p.first;
    int total = p.second;
    int matched = gt_track_matched_frames[gt_track];

    double ratio = static_cast< double >( matched ) / total;

    if( ratio >= 0.8 )
    {
      mostly_tracked++;
    }
    else if( ratio >= 0.2 )
    {
      partially_tracked++;
    }
    else
    {
      mostly_lost++;
    }
  }

  results.mostly_tracked = mostly_tracked;
  results.partially_tracked = partially_tracked;
  results.mostly_lost = mostly_lost;

  // Normalized rates (as fractions)
  double total_tracks = mostly_tracked + partially_tracked + mostly_lost;
  if( total_tracks > 0 )
  {
    results.mt_ratio = mostly_tracked / total_tracks;
    results.pt_ratio = partially_tracked / total_tracks;
    results.ml_ratio = mostly_lost / total_tracks;
  }

  // False Alarms per Frame
  if( results.total_frames > 0 )
  {
    results.faf = results.false_positives / results.total_frames;
  }
}

// =============================================================================
// HOTA metrics computation (Higher Order Tracking Accuracy)

void
model_evaluator::priv::compute_hota_metrics( evaluation_results& results )
{
  if( !m_config.compute_tracking_metrics )
  {
    return;
  }

  // HOTA is computed over multiple IoU thresholds (0.05 to 0.95, step 0.05)
  // For each threshold:
  //   DetA = |TP| / (|TP| + |FN| + |FP|)
  //   AssA = (1/|TP|) * sum over TPs of |TPA| / (|TPA| + |FNA| + |FPA|)
  //   HOTA = sqrt(DetA * AssA)
  // Final HOTA = average over all thresholds
  //
  // NOTE: per-frame matching below is greedy by IoU rather than an optimal
  // (Hungarian) assignment maximizing the association score, so these values
  // are a close approximation of, and not bit-identical to, TrackEval's HOTA.

  // Index by integer step: a floating point loop condition (t <= 0.95) drops
  // the final threshold to accumulated rounding error.
  const int num_hota_thresholds = 19;
  std::vector< double > iou_thresholds;
  iou_thresholds.reserve( num_hota_thresholds );
  for( int i = 0; i < num_hota_thresholds; i++ )
  {
    iou_thresholds.push_back( 0.05 + 0.05 * i );
  }

  // Use cached track appearances (already computed in build_caches)
  const auto& gt_track_appearances = m_gt_track_lengths;
  const auto& comp_track_appearances = m_comp_track_lengths;

  double sum_hota = 0.0;
  double sum_deta = 0.0;
  double sum_assa = 0.0;
  double sum_loca = 0.0;
  int num_thresholds = 0;

  // Process each threshold (can be parallelized)
  #ifdef _OPENMP
  #pragma omp parallel for reduction(+:sum_hota,sum_deta,sum_assa,sum_loca,num_thresholds)
  #endif
  for( int ti = 0; ti < static_cast<int>( iou_thresholds.size() ); ti++ )
  {
    double alpha = iou_thresholds[ti];

    // Re-match at this IoU threshold using cached IoU matrices
    double tp_alpha = 0, fp_alpha = 0, fn_alpha = 0;
    double total_iou_alpha = 0;

    // For AssA: track which GT and computed tracks are associated at each TP
    std::map< std::pair< int, int >, int > track_pair_tps;

    for( int frame_id : m_frame_list )
    {
      auto comp_it = m_computed_by_frame.find( frame_id );
      auto gt_it = m_gt_by_frame.find( frame_id );
      auto iou_it = m_iou_matrices.find( frame_id );

      size_t num_comp = ( comp_it != m_computed_by_frame.end() ) ?
                        comp_it->second.size() : 0;
      size_t num_gt = ( gt_it != m_gt_by_frame.end() ) ?
                      gt_it->second.size() : 0;

      if( num_comp == 0 && num_gt == 0 )
      {
        continue;
      }

      // Use cached IoU matrix
      const std::vector< std::vector< double > >* iou_matrix_ptr = nullptr;
      if( iou_it != m_iou_matrices.end() )
      {
        iou_matrix_ptr = &iou_it->second;
      }

      // Greedy matching at alpha threshold
      std::vector< bool > computed_matched( num_comp, false );
      std::vector< bool > gt_matched( num_gt, false );

      if( iou_matrix_ptr && num_comp > 0 && num_gt > 0 )
      {
        const auto& iou_matrix = *iou_matrix_ptr;

        std::vector< std::tuple< double, int, int > > potential_matches;
        potential_matches.reserve( num_comp );

        for( size_t i = 0; i < num_comp; i++ )
        {
          for( size_t j = 0; j < num_gt; j++ )
          {
            if( iou_matrix[i][j] >= alpha )
            {
              potential_matches.emplace_back( iou_matrix[i][j], i, j );
            }
          }
        }

        std::sort( potential_matches.begin(), potential_matches.end(),
          []( const auto& a, const auto& b ) { return std::get<0>( a ) > std::get<0>( b ); } );

        const auto& comp_indices = comp_it->second;
        const auto& gt_indices = gt_it->second;

        for( const auto& pm : potential_matches )
        {
          int ci = std::get<1>( pm );
          int gi = std::get<2>( pm );

          if( !computed_matched[ci] && !gt_matched[gi] )
          {
            tp_alpha++;
            total_iou_alpha += std::get<0>( pm );
            computed_matched[ci] = true;
            gt_matched[gi] = true;

            // Record track association using cached indices
            int gt_track = m_groundtruth[gt_indices[gi]].track_id;
            int comp_track = m_computed[comp_indices[ci]].track_id;
            if( gt_track >= 0 && comp_track >= 0 )
            {
              track_pair_tps[{ gt_track, comp_track }]++;
            }
          }
        }
      }

      // Count FPs and FNs
      for( size_t i = 0; i < num_comp; i++ )
      {
        if( !computed_matched[i] )
        {
          fp_alpha++;
        }
      }
      for( size_t j = 0; j < num_gt; j++ )
      {
        if( !gt_matched[j] )
        {
          fn_alpha++;
        }
      }
    }

    // Compute DetA
    double deta_alpha = 0.0;
    if( tp_alpha + fn_alpha + fp_alpha > 0 )
    {
      deta_alpha = tp_alpha / ( tp_alpha + fn_alpha + fp_alpha );
    }

    // Compute AssA
    //
    // AssA is the TP-weighted mean association score over EVERY true positive:
    //   A(c) = |TPA(c)| / (|TPA(c)| + |FNA(c)| + |FPA(c)|)
    // where, for the (gt, comp) pair a TP belongs to, TPA is the number of
    // frames the pair matched, FNA the GT frames that pair did not match, and
    // FPA the computed frames that pair did not match. Every (gt, comp) pair
    // that produced at least one TP contributes; restricting this to each
    // computed track's single dominant GT would discard the FNA/FPA mass of
    // the other associations and inflate AssA.
    double sum_assa_alpha = 0.0;
    int assa_count = 0;

    for( const auto& p : track_pair_tps )
    {
      int gt_track = p.first.first;
      int comp_track = p.first.second;
      int tpa = p.second;  // TPs where this pair matched

      // FNA = GT appearances - TPA (GT frames not matched by this comp track)
      int gt_total = gt_track_appearances.at(gt_track);
      int fna = gt_total - tpa;

      // FPA = Comp appearances - TPA (Comp frames not matched to this GT)
      int comp_total = comp_track_appearances.at(comp_track);
      int fpa = comp_total - tpa;

      double a_score = 0.0;
      if( tpa + fna + fpa > 0 )
      {
        a_score = static_cast< double >( tpa ) / ( tpa + fna + fpa );
      }

      // Weight by number of TPs in this association
      sum_assa_alpha += a_score * tpa;
      assa_count += tpa;
    }

    double assa_alpha = 0.0;
    if( assa_count > 0 )
    {
      assa_alpha = sum_assa_alpha / assa_count;
    }

    // Compute HOTA
    double hota_alpha = std::sqrt( deta_alpha * assa_alpha );

    // Compute LocA (average IoU of TPs)
    double loca_alpha = 0.0;
    if( tp_alpha > 0 )
    {
      loca_alpha = total_iou_alpha / tp_alpha;
    }

    sum_hota += hota_alpha;
    sum_deta += deta_alpha;
    sum_assa += assa_alpha;
    sum_loca += loca_alpha;
    num_thresholds++;
  }

  // Average over all thresholds
  if( num_thresholds > 0 )
  {
    results.hota = sum_hota / num_thresholds;
    results.deta = sum_deta / num_thresholds;
    results.assa = sum_assa / num_thresholds;
    results.loca = sum_loca / num_thresholds;
  }
}

// =============================================================================
// KWANT-style metrics computation

void
model_evaluator::priv::compute_kwant_metrics( evaluation_results& results )
{
  if( !m_config.compute_tracking_metrics )
  {
    return;
  }

  // Get sorted frame list
  std::vector< int > frame_list;
  for( const auto& fm_pair : m_frame_matches )
  {
    frame_list.push_back( fm_pair.first );
  }
  std::sort( frame_list.begin(), frame_list.end() );

  // Use cached frame groupings
  const auto& computed_by_frame = m_computed_by_frame;
  const auto& gt_by_frame = m_gt_by_frame;

  // -------------------------------------------------------------------------
  // Track continuity: 1 / number_of_segments
  // A segment break occurs when a track is not matched for one or more frames

  std::map< int, std::vector< bool > > gt_track_matched_per_frame;
  std::map< int, std::vector< bool > > comp_track_matched_per_frame;

  // Initialize with all frames
  std::set< int > all_gt_tracks, all_comp_tracks;
  for( const auto& d : m_groundtruth )
  {
    if( d.track_id >= 0 )
    {
      all_gt_tracks.insert( d.track_id );
    }
  }
  for( const auto& d : m_computed )
  {
    if( d.track_id >= 0 )
    {
      all_comp_tracks.insert( d.track_id );
    }
  }

  // Build per-frame match status for each track
  for( int frame_id : frame_list )
  {
    const auto& fm = m_frame_matches[frame_id];

    auto comp_it = computed_by_frame.find( frame_id );
    auto gt_it = gt_by_frame.find( frame_id );

    std::vector< detection > frame_computed;
    std::vector< detection > frame_gt;

    if( comp_it != computed_by_frame.end() )
    {
      for( size_t idx : comp_it->second )
      {
        frame_computed.push_back( m_computed[idx] );
      }
    }
    if( gt_it != gt_by_frame.end() )
    {
      for( size_t idx : gt_it->second )
      {
        frame_gt.push_back( m_groundtruth[idx] );
      }
    }

    // Track which tracks are matched this frame
    std::set< int > matched_gt_tracks, matched_comp_tracks;
    for( const auto& m : fm.matches )
    {
      if( m.gt_idx >= 0 && static_cast< size_t >( m.gt_idx ) < frame_gt.size() )
      {
        matched_gt_tracks.insert( frame_gt[m.gt_idx].track_id );
      }
      if( m.computed_idx >= 0 && static_cast< size_t >( m.computed_idx ) < frame_computed.size() )
      {
        matched_comp_tracks.insert( frame_computed[m.computed_idx].track_id );
      }
    }

    // Record match status for GT tracks present in this frame
    for( const auto& d : frame_gt )
    {
      if( d.track_id >= 0 )
      {
        gt_track_matched_per_frame[d.track_id].push_back(
          matched_gt_tracks.count( d.track_id ) > 0 );
      }
    }

    // Record match status for computed tracks present in this frame
    for( const auto& d : frame_computed )
    {
      if( d.track_id >= 0 )
      {
        comp_track_matched_per_frame[d.track_id].push_back(
          matched_comp_tracks.count( d.track_id ) > 0 );
      }
    }
  }

  // Compute continuity for each track
  auto count_segments = []( const std::vector< bool >& matched_status ) -> int
  {
    if( matched_status.empty() )
    {
      return 0;
    }
    int segments = 0;
    bool in_segment = false;
    for( bool matched : matched_status )
    {
      if( matched && !in_segment )
      {
        segments++;
        in_segment = true;
      }
      else if( !matched )
      {
        in_segment = false;
      }
    }
    return std::max( segments, 1 );
  };

  double total_target_continuity = 0;
  int num_gt_tracks = 0;
  for( const auto& p : gt_track_matched_per_frame )
  {
    int segments = count_segments( p.second );
    if( segments > 0 )
    {
      total_target_continuity += 1.0 / segments;
      num_gt_tracks++;
    }
  }

  double total_track_continuity = 0;
  int num_comp_tracks = 0;
  m_comp_track_continuities.clear();
  for( const auto& p : comp_track_matched_per_frame )
  {
    int segments = count_segments( p.second );
    if( segments > 0 )
    {
      double continuity = 1.0 / segments;
      total_track_continuity += continuity;
      m_comp_track_continuities.push_back( continuity );
      num_comp_tracks++;
    }
  }

  if( num_gt_tracks > 0 )
  {
    results.avg_target_continuity = total_target_continuity / num_gt_tracks;
  }
  if( num_comp_tracks > 0 )
  {
    results.avg_track_continuity = total_track_continuity / num_comp_tracks;
  }

  // -------------------------------------------------------------------------
  // Track purity: fraction of track dominated by a single GT/computed match

  // For each computed track, find the GT track it matches most often
  std::map< int, std::map< int, int > > comp_to_gt_matches;
  std::map< int, std::map< int, int > > gt_to_comp_matches;
  std::map< int, int > comp_track_total_matches;
  std::map< int, int > gt_track_total_matches;

  for( int frame_id : frame_list )
  {
    const auto& fm = m_frame_matches[frame_id];

    auto comp_it = computed_by_frame.find( frame_id );
    auto gt_it = gt_by_frame.find( frame_id );

    std::vector< detection > frame_computed;
    std::vector< detection > frame_gt;

    if( comp_it != computed_by_frame.end() )
    {
      for( size_t idx : comp_it->second )
      {
        frame_computed.push_back( m_computed[idx] );
      }
    }
    if( gt_it != gt_by_frame.end() )
    {
      for( size_t idx : gt_it->second )
      {
        frame_gt.push_back( m_groundtruth[idx] );
      }
    }

    for( const auto& m : fm.matches )
    {
      if( m.computed_idx < 0 || m.gt_idx < 0 )
      {
        continue;
      }
      if( static_cast< size_t >( m.computed_idx ) >= frame_computed.size() ||
          static_cast< size_t >( m.gt_idx ) >= frame_gt.size() )
      {
        continue;
      }

      int gt_track = frame_gt[m.gt_idx].track_id;
      int comp_track = frame_computed[m.computed_idx].track_id;

      if( gt_track >= 0 && comp_track >= 0 )
      {
        comp_to_gt_matches[comp_track][gt_track]++;
        gt_to_comp_matches[gt_track][comp_track]++;
        comp_track_total_matches[comp_track]++;
        gt_track_total_matches[gt_track]++;
      }
    }
  }

  // Compute track purity (computed tracks)
  double total_track_purity = 0;
  int purity_track_count = 0;
  m_comp_track_purities.clear();
  for( const auto& p : comp_to_gt_matches )
  {
    int total = comp_track_total_matches[p.first];
    if( total > 0 )
    {
      int max_matches = 0;
      for( const auto& gt_count : p.second )
      {
        max_matches = std::max( max_matches, gt_count.second );
      }
      double purity = static_cast< double >( max_matches ) / total;
      total_track_purity += purity;
      m_comp_track_purities.push_back( purity );
      purity_track_count++;
    }
  }

  if( purity_track_count > 0 )
  {
    results.avg_track_purity = total_track_purity / purity_track_count;
  }

  // Compute target purity (GT tracks)
  double total_target_purity = 0;
  int target_purity_count = 0;
  for( const auto& p : gt_to_comp_matches )
  {
    int total = gt_track_total_matches[p.first];
    if( total > 0 )
    {
      int max_matches = 0;
      for( const auto& comp_count : p.second )
      {
        max_matches = std::max( max_matches, comp_count.second );
      }
      total_target_purity += static_cast< double >( max_matches ) / total;
      target_purity_count++;
    }
  }

  if( target_purity_count > 0 )
  {
    results.avg_target_purity = total_target_purity / target_purity_count;
  }

  // -------------------------------------------------------------------------
  // Track Pd and FA

  // Pd = fraction of GT tracks that were matched at least once
  int matched_gt_tracks = 0;
  for( const auto& p : gt_track_matched_per_frame )
  {
    bool ever_matched = false;
    for( bool m : p.second )
    {
      if( m )
      {
        ever_matched = true;
        break;
      }
    }
    if( ever_matched )
    {
      matched_gt_tracks++;
    }
  }

  if( !all_gt_tracks.empty() )
  {
    results.track_pd = static_cast< double >( matched_gt_tracks ) / all_gt_tracks.size();
  }

  // FA = fraction of computed tracks that never matched any GT
  int unmatched_comp_tracks = 0;
  for( const auto& p : comp_track_matched_per_frame )
  {
    bool ever_matched = false;
    for( bool m : p.second )
    {
      if( m )
      {
        ever_matched = true;
        break;
      }
    }
    if( !ever_matched )
    {
      unmatched_comp_tracks++;
    }
  }

  if( !all_comp_tracks.empty() )
  {
    results.track_fa = static_cast< double >( unmatched_comp_tracks ) / all_comp_tracks.size();
  }
}

// =============================================================================
// Track quality metrics computation

void
model_evaluator::priv::compute_track_quality_metrics( evaluation_results& results )
{
  if( !m_config.compute_tracking_metrics )
  {
    return;
  }

  // Compute track lengths
  std::map< int, int > gt_track_lengths;
  std::map< int, int > comp_track_lengths;

  for( const auto& d : m_groundtruth )
  {
    if( d.track_id >= 0 )
    {
      gt_track_lengths[d.track_id]++;
    }
  }

  for( const auto& d : m_computed )
  {
    if( d.track_id >= 0 )
    {
      comp_track_lengths[d.track_id]++;
    }
  }

  // Average GT track length
  if( !gt_track_lengths.empty() )
  {
    double sum = 0;
    for( const auto& p : gt_track_lengths )
    {
      sum += p.second;
    }
    results.avg_gt_track_length = sum / gt_track_lengths.size();
  }

  // Average computed track length
  if( !comp_track_lengths.empty() )
  {
    double sum = 0;
    for( const auto& p : comp_track_lengths )
    {
      sum += p.second;
    }
    results.avg_track_length = sum / comp_track_lengths.size();
  }

  // Track completeness: for each GT track, what fraction is covered by
  // the best matching computed track
  // Use cached frame groupings
  const auto& computed_by_frame = m_computed_by_frame;
  const auto& gt_by_frame = m_gt_by_frame;

  std::vector< int > frame_list;
  for( const auto& fm_pair : m_frame_matches )
  {
    frame_list.push_back( fm_pair.first );
  }
  std::sort( frame_list.begin(), frame_list.end() );

  // Count matches per (gt_track, comp_track) pair
  std::map< int, std::map< int, int > > gt_to_comp_matches;

  for( int frame_id : frame_list )
  {
    const auto& fm = m_frame_matches.at( frame_id );

    auto comp_it = computed_by_frame.find( frame_id );
    auto gt_it = gt_by_frame.find( frame_id );

    std::vector< detection > frame_computed;
    std::vector< detection > frame_gt;

    if( comp_it != computed_by_frame.end() )
    {
      for( size_t idx : comp_it->second )
      {
        frame_computed.push_back( m_computed[idx] );
      }
    }
    if( gt_it != gt_by_frame.end() )
    {
      for( size_t idx : gt_it->second )
      {
        frame_gt.push_back( m_groundtruth[idx] );
      }
    }

    for( const auto& m : fm.matches )
    {
      if( m.computed_idx < 0 || m.gt_idx < 0 )
      {
        continue;
      }
      if( static_cast< size_t >( m.computed_idx ) >= frame_computed.size() ||
          static_cast< size_t >( m.gt_idx ) >= frame_gt.size() )
      {
        continue;
      }

      int gt_track = frame_gt[m.gt_idx].track_id;
      int comp_track = frame_computed[m.computed_idx].track_id;

      if( gt_track >= 0 && comp_track >= 0 )
      {
        gt_to_comp_matches[gt_track][comp_track]++;
      }
    }
  }

  // Compute completeness for each GT track
  double total_completeness = 0;
  int num_gt_tracks = 0;

  for( const auto& p : gt_track_lengths )
  {
    int gt_track = p.first;
    int gt_len = p.second;

    auto match_it = gt_to_comp_matches.find( gt_track );
    if( match_it != gt_to_comp_matches.end() )
    {
      // Find best matching computed track
      int best_matches = 0;
      for( const auto& comp_matches : match_it->second )
      {
        best_matches = std::max( best_matches, comp_matches.second );
      }
      total_completeness += static_cast< double >( best_matches ) / gt_len;
    }
    // Else: no matches, contributes 0 to completeness

    num_gt_tracks++;
  }

  if( num_gt_tracks > 0 )
  {
    results.track_completeness = total_completeness / num_gt_tracks;
  }

  // Average gap length: compute gaps in GT track coverage
  std::map< int, std::vector< bool > > gt_track_matched_per_frame;

  for( int frame_id : frame_list )
  {
    const auto& fm = m_frame_matches.at( frame_id );

    auto gt_it = gt_by_frame.find( frame_id );
    if( gt_it == gt_by_frame.end() )
    {
      continue;
    }

    std::vector< detection > frame_gt;
    for( size_t idx : gt_it->second )
    {
      frame_gt.push_back( m_groundtruth[idx] );
    }

    std::set< int > matched_gt_tracks;
    auto comp_it = computed_by_frame.find( frame_id );
    std::vector< detection > frame_computed;
    if( comp_it != computed_by_frame.end() )
    {
      for( size_t idx : comp_it->second )
      {
        frame_computed.push_back( m_computed[idx] );
      }
    }

    for( const auto& m : fm.matches )
    {
      if( m.gt_idx >= 0 && static_cast< size_t >( m.gt_idx ) < frame_gt.size() )
      {
        matched_gt_tracks.insert( frame_gt[m.gt_idx].track_id );
      }
    }

    for( const auto& d : frame_gt )
    {
      if( d.track_id >= 0 )
      {
        gt_track_matched_per_frame[d.track_id].push_back(
          matched_gt_tracks.count( d.track_id ) > 0 );
      }
    }
  }

  // Count gaps and their lengths
  double total_gap_length = 0;
  int num_gaps = 0;

  for( const auto& p : gt_track_matched_per_frame )
  {
    const auto& matched_status = p.second;
    int current_gap = 0;
    bool in_track = false;

    for( bool matched : matched_status )
    {
      if( matched )
      {
        if( in_track && current_gap > 0 )
        {
          // End of a gap
          total_gap_length += current_gap;
          num_gaps++;
        }
        current_gap = 0;
        in_track = true;
      }
      else if( in_track )
      {
        // We're in a gap
        current_gap++;
      }
    }
    // Don't count trailing gaps (track ended)
  }

  if( num_gaps > 0 )
  {
    results.avg_gap_length = total_gap_length / num_gaps;
  }
}

// =============================================================================
// Average Precision helpers
//
// Every AP in this file goes through these two routines, so AP, AP@50, AP@75,
// AP@[.5:.95], per-class AP and the plotted PR curves all share one
// convention: detections are matched in descending confidence order (highest
// confidence claims a ground truth box first), and the resulting PR curve is
// integrated with all-point interpolation.

double
model_evaluator::priv::ap_from_scored(
  std::vector< std::pair< double, bool > >& dets,
  double total_gt )
{
  if( total_gt <= 0 || dets.empty() )
  {
    return 0.0;
  }

  // Stable sort so that detections tied on confidence keep a deterministic
  // order; an unstable sort makes AP depend on input ordering when many
  // detections share a score.
  std::stable_sort( dets.begin(), dets.end(),
    []( const std::pair< double, bool >& a, const std::pair< double, bool >& b )
    {
      return a.first > b.first;
    } );

  std::vector< double > precisions, recalls;
  precisions.reserve( dets.size() );
  recalls.reserve( dets.size() );

  double tp = 0, fp = 0;
  for( const auto& sd : dets )
  {
    if( sd.second )
    {
      tp++;
    }
    else
    {
      fp++;
    }
    precisions.push_back( tp / ( tp + fp ) );
    recalls.push_back( tp / total_gt );
  }

  // Make precision monotonically decreasing (right to left)
  for( int i = static_cast< int >( precisions.size() ) - 2; i >= 0; i-- )
  {
    precisions[i] = std::max( precisions[i], precisions[i + 1] );
  }

  double ap = 0;
  double prev_recall = 0;
  for( size_t i = 0; i < recalls.size(); i++ )
  {
    ap += precisions[i] * ( recalls[i] - prev_recall );
    prev_recall = recalls[i];
  }

  return ap;
}

double
model_evaluator::priv::compute_ap_cached( double iou_thresh ) const
{
  std::vector< std::pair< double, bool > > all_dets;
  all_dets.reserve( m_computed.size() );

  const double total_gt = static_cast< double >( m_groundtruth.size() );

  for( int frame_id : m_frame_list )
  {
    auto comp_it = m_computed_by_frame.find( frame_id );
    if( comp_it == m_computed_by_frame.end() )
    {
      continue;
    }

    auto gt_it = m_gt_by_frame.find( frame_id );
    auto iou_it = m_iou_matrices.find( frame_id );

    const auto& comp_indices = comp_it->second;
    size_t num_gt = ( gt_it != m_gt_by_frame.end() ) ? gt_it->second.size() : 0;

    // Claim ground truth in descending confidence order within the frame
    std::vector< size_t > sorted_local( comp_indices.size() );
    std::iota( sorted_local.begin(), sorted_local.end(), 0 );
    std::stable_sort( sorted_local.begin(), sorted_local.end(),
      [this, &comp_indices]( size_t a, size_t b )
      {
        return m_computed[comp_indices[a]].confidence >
               m_computed[comp_indices[b]].confidence;
      } );

    std::vector< bool > gt_matched( num_gt, false );

    for( size_t ci : sorted_local )
    {
      double best_iou = 0;
      int best_gt = -1;

      if( iou_it != m_iou_matrices.end() && num_gt > 0 )
      {
        const auto& iou_matrix = iou_it->second;
        for( size_t gi = 0; gi < num_gt; gi++ )
        {
          if( !gt_matched[gi] && iou_matrix[ci][gi] > best_iou )
          {
            best_iou = iou_matrix[ci][gi];
            best_gt = static_cast< int >( gi );
          }
        }
      }

      bool is_tp = ( best_gt >= 0 && best_iou >= iou_thresh );
      if( is_tp )
      {
        gt_matched[best_gt] = true;
      }

      all_dets.emplace_back( m_computed[comp_indices[ci]].confidence, is_tp );
    }
  }

  return ap_from_scored( all_dets, total_gt );
}

double
model_evaluator::priv::compute_ap_subset(
  const std::vector< detection >& computed,
  const std::vector< detection >& groundtruth,
  double iou_thresh ) const
{
  const double total_gt = static_cast< double >( groundtruth.size() );

  if( total_gt <= 0 || computed.empty() )
  {
    return 0.0;
  }

  // Group the subset's ground truth by frame
  std::map< int, std::vector< size_t > > gt_by_frame;
  for( size_t i = 0; i < groundtruth.size(); i++ )
  {
    gt_by_frame[groundtruth[i].frame_id].push_back( i );
  }

  // Process the subset's detections in descending confidence order
  std::vector< size_t > order( computed.size() );
  std::iota( order.begin(), order.end(), 0 );
  std::stable_sort( order.begin(), order.end(),
    [&computed]( size_t a, size_t b )
    {
      return computed[a].confidence > computed[b].confidence;
    } );

  std::vector< bool > gt_matched( groundtruth.size(), false );
  std::vector< std::pair< double, bool > > all_dets;
  all_dets.reserve( computed.size() );

  for( size_t idx : order )
  {
    const auto& det = computed[idx];

    double best_iou = 0.0;
    int best_gt = -1;

    auto frame_it = gt_by_frame.find( det.frame_id );
    if( frame_it != gt_by_frame.end() )
    {
      for( size_t gi : frame_it->second )
      {
        if( gt_matched[gi] )
        {
          continue;
        }

        double iou = compute_iou( det, groundtruth[gi] );
        if( iou > best_iou )
        {
          best_iou = iou;
          best_gt = static_cast< int >( gi );
        }
      }
    }

    bool is_tp = ( best_gt >= 0 && best_iou >= iou_thresh );
    if( is_tp )
    {
      gt_matched[best_gt] = true;
    }

    all_dets.emplace_back( det.confidence, is_tp );
  }

  return ap_from_scored( all_dets, total_gt );
}

// =============================================================================
// Average Precision computation

void
model_evaluator::priv::compute_average_precision( evaluation_results& results )
{
  results.average_precision = compute_ap_cached( m_config.iou_threshold );
}

// =============================================================================
// Multi-threshold AP computation (COCO-style)

// Any-overlap matching. Not 0.0: the IoU comparison is inclusive, so a zero
// threshold pairs boxes that merely share a corner or nothing at all, which
// inflates AP sharply. The smallest positive value keeps "must actually
// overlap" while asking nothing of how well.
static const double ANY_OVERLAP_IOU = 1e-6;

void
model_evaluator::priv::compute_multi_threshold_ap( evaluation_results& results )
{
  results.ap_any = compute_ap_cached( ANY_OVERLAP_IOU );
  results.ap50 = compute_ap_cached( 0.5 );
  results.ap75 = compute_ap_cached( 0.75 );

  // AP@[0.5:0.95]. Index by integer step: a floating point loop condition
  // (thresh <= 0.95) drops the final, strictest threshold to accumulated
  // rounding error, which silently inflates the average.
  const int num_thresholds = 10;

  double sum_ap = 0;

  #ifdef _OPENMP
  #pragma omp parallel for reduction(+:sum_ap)
  #endif
  for( int i = 0; i < num_thresholds; i++ )
  {
    sum_ap += compute_ap_cached( 0.50 + 0.05 * i );
  }

  results.ap50_95 = sum_ap / num_thresholds;
}

// =============================================================================
// Classification metrics computation

void
model_evaluator::priv::compute_classification_metrics( evaluation_results& results )
{
  // Classification accuracy: among TPs, how many have correct class
  int correct_class = 0;
  int total_matches = 0;

  // Use cached frame groupings
  const auto& computed_by_frame = m_computed_by_frame;
  const auto& gt_by_frame = m_gt_by_frame;

  for( const auto& fm_pair : m_frame_matches )
  {
    int frame_id = fm_pair.first;
    const auto& fm = fm_pair.second;

    auto comp_it = computed_by_frame.find( frame_id );
    auto gt_it = gt_by_frame.find( frame_id );

    std::vector< detection > frame_computed;
    std::vector< detection > frame_gt;

    if( comp_it != computed_by_frame.end() )
    {
      for( size_t idx : comp_it->second )
      {
        frame_computed.push_back( m_computed[idx] );
      }
    }
    if( gt_it != gt_by_frame.end() )
    {
      for( size_t idx : gt_it->second )
      {
        frame_gt.push_back( m_groundtruth[idx] );
      }
    }

    for( const auto& m : fm.matches )
    {
      if( m.computed_idx < 0 || m.gt_idx < 0 )
      {
        continue;
      }
      if( static_cast< size_t >( m.computed_idx ) >= frame_computed.size() ||
          static_cast< size_t >( m.gt_idx ) >= frame_gt.size() )
      {
        continue;
      }

      const auto& comp = frame_computed[m.computed_idx];
      const auto& gt = frame_gt[m.gt_idx];

      if( comp.class_name == gt.class_name )
      {
        correct_class++;
      }
      total_matches++;
    }
  }

  if( total_matches > 0 )
  {
    results.classification_accuracy =
      static_cast< double >( correct_class ) / total_matches;
  }

  // Mean AP: the unweighted mean of per-class AP over every class that has
  // ground truth. Classes the detector missed entirely contribute their AP of
  // zero: dropping them would let a total failure on one class raise the mAP.
  if( m_config.compute_per_class_metrics && !results.per_class_metrics.empty() )
  {
    double sum_ap = 0;
    int num_classes = 0;

    for( const auto& class_metrics : results.per_class_metrics )
    {
      auto gt_it = class_metrics.second.find( "total_gt" );
      if( gt_it == class_metrics.second.end() || gt_it->second <= 0 )
      {
        continue;  // No ground truth for this class, AP is undefined
      }

      auto ap_it = class_metrics.second.find( "average_precision" );
      if( ap_it != class_metrics.second.end() )
      {
        sum_ap += ap_it->second;
        num_classes++;
      }
    }

    if( num_classes > 0 )
    {
      results.mean_ap = sum_ap / num_classes;
    }
  }
}

// =============================================================================
// Per-class metrics computation

void
model_evaluator::priv::compute_per_class_metrics( evaluation_results& results )
{
  if( !m_config.compute_per_class_metrics )
  {
    return;
  }

  // Get all unique classes
  std::set< std::string > all_classes;
  for( const auto& d : m_groundtruth )
  {
    all_classes.insert( d.class_name );
  }
  for( const auto& d : m_computed )
  {
    all_classes.insert( d.class_name );

    if( !m_config.top_class_only )
    {
      for( const auto& cs : d.class_scores )
      {
        all_classes.insert( cs.first );
      }
    }
  }

  // Group detections by class
  std::map< std::string, std::vector< detection > > gt_by_class;
  std::map< std::string, std::vector< detection > > comp_by_class;

  for( const auto& d : m_groundtruth )
  {
    gt_by_class[d.class_name].push_back( d );
  }

  // A detection hedging across classes is offered to each of them, carrying
  // the score it gave that class -- so a secondary guess is scored as the
  // weak detection it is instead of vanishing. top_class_only keeps just the
  // strongest, which is the older behaviour.
  for( const auto& d : m_computed )
  {
    if( m_config.top_class_only || d.class_scores.empty() )
    {
      comp_by_class[d.class_name].push_back( d );
      continue;
    }

    std::set< std::string > seen;
    for( const auto& cs : d.class_scores )
    {
      if( !seen.insert( cs.first ).second )
      {
        continue;  // same class listed twice; the first (best) wins
      }

      detection copy = d;
      copy.class_name = cs.first;
      copy.class_confidence = cs.second;
      copy.confidence =
        m_config.use_aux_confidence ? d.aux_confidence : cs.second;
      comp_by_class[cs.first].push_back( copy );
    }
  }

  // Compute metrics for each class
  for( const auto& class_name : all_classes )
  {
    const auto& class_gt = gt_by_class[class_name];
    const auto& class_comp = comp_by_class[class_name];

    // We need to do per-frame matching for this class only
    // Group by frame
    std::map< int, std::vector< detection > > class_gt_by_frame;
    std::map< int, std::vector< detection > > class_comp_by_frame;

    for( const auto& d : class_gt )
    {
      class_gt_by_frame[d.frame_id].push_back( d );
    }
    for( const auto& d : class_comp )
    {
      class_comp_by_frame[d.frame_id].push_back( d );
    }

    std::set< int > class_frames;
    for( const auto& p : class_gt_by_frame )
    {
      class_frames.insert( p.first );
    }
    for( const auto& p : class_comp_by_frame )
    {
      class_frames.insert( p.first );
    }

    double tp = 0, fp = 0, fn = 0;

    for( int frame_id : class_frames )
    {
      const auto& frame_gt = class_gt_by_frame[frame_id];
      const auto& frame_comp = class_comp_by_frame[frame_id];

      frame_matches fm;
      match_frame( frame_comp, frame_gt, fm );

      tp += fm.matches.size();
      fp += fm.false_positives.size();
      fn += fm.false_negatives.size();
    }

    std::map< std::string, double > class_metrics;
    class_metrics["true_positives"] = tp;
    class_metrics["false_positives"] = fp;
    class_metrics["false_negatives"] = fn;

    if( tp + fp > 0 )
    {
      class_metrics["precision"] = tp / ( tp + fp );
    }
    else
    {
      class_metrics["precision"] = 0;
    }

    if( tp + fn > 0 )
    {
      class_metrics["recall"] = tp / ( tp + fn );
    }
    else
    {
      class_metrics["recall"] = 0;
    }

    double prec = class_metrics["precision"];
    double rec = class_metrics["recall"];
    if( prec + rec > 0 )
    {
      class_metrics["f1_score"] = 2.0 * prec * rec / ( prec + rec );
    }
    else
    {
      class_metrics["f1_score"] = 0;
    }

    class_metrics["total_gt"] = class_gt.size();
    class_metrics["total_computed"] = class_comp.size();

    // Per-class AP, using the same confidence-ordered, all-point convention as
    // the overall AP
    class_metrics["average_precision"] =
      compute_ap_subset( class_comp, class_gt, m_config.iou_threshold );

    // Per-class AP at the fixed COCO thresholds and the 0.5:0.95 mean, mirroring
    // the overall ap50 / ap75 / ap50_95 but restricted to this class's boxes so
    // per-class mAP is available (not just AP at the single configured IoU).
    class_metrics["ap_any"] =
      compute_ap_subset( class_comp, class_gt, ANY_OVERLAP_IOU );
    class_metrics["ap50"] = compute_ap_subset( class_comp, class_gt, 0.5 );
    class_metrics["ap75"] = compute_ap_subset( class_comp, class_gt, 0.75 );
    {
      // Integer-stepped to avoid the floating-point loop-condition drift noted
      // for the overall ap50_95.
      const int num_thresholds = 10;
      double sum_ap = 0.0;
      for( int i = 0; i < num_thresholds; i++ )
      {
        sum_ap += compute_ap_subset( class_comp, class_gt, 0.50 + 0.05 * i );
      }
      class_metrics["ap50_95"] = sum_ap / num_thresholds;
    }

    results.per_class_metrics[class_name] = class_metrics;
  }
}

// =============================================================================
// MaxN count metrics

namespace
{

/// Largest running total of a frame -> count-change map. When allowed is
/// given, the total is only sampled on those frames.
int
maxn_peak( const std::map< int, int >& deltas,
           const std::set< int >* allowed = nullptr )
{
  int running = 0;
  int peak = 0;

  if( !allowed )
  {
    for( const auto& d : deltas )
    {
      running += d.second;
      peak = std::max( peak, running );
    }
    return peak;
  }

  auto it = deltas.begin();
  for( int frame : *allowed )
  {
    for( ; it != deltas.end() && it->first <= frame; ++it )
    {
      running += it->second;
    }
    peak = std::max( peak, running );
  }
  return peak;
}

/// Constant-count frame runs [first, second) of a frame -> count-change map
/// whose count lies in [low, high].
std::vector< std::pair< int, int > >
maxn_runs( const std::map< int, int >& deltas, int low, int high )
{
  std::vector< std::pair< int, int > > runs;
  int running = 0;

  for( auto it = deltas.begin(); it != deltas.end(); ++it )
  {
    running += it->second;
    auto next = std::next( it );
    if( next != deltas.end() && running >= low && running <= high )
    {
      runs.emplace_back( it->first, next->first );
    }
  }
  return runs;
}

/// Whether the computed count is within tolerance of the groundtruth MaxN on
/// a (countable) frame no more than margin frames from a groundtruth peak.
bool
maxn_near_peak( const std::map< int, int >& gt, const std::map< int, int >& comp,
                int truth, int tolerance, int margin,
                const std::set< int >* allowed )
{
  // A tolerance this loose accepts an empty frame, and the peak is countable
  if( tolerance >= truth )
  {
    return true;
  }

  const auto peaks = maxn_runs( gt, truth, truth );
  const auto close = maxn_runs( comp, truth - tolerance, truth + tolerance );

  for( const auto& peak : peaks )
  {
    for( const auto& run : close )
    {
      const int first = std::max( peak.first - margin, run.first );
      const int last = std::min( peak.second + margin, run.second ) - 1;

      if( first > last )
      {
        continue;
      }
      if( !allowed )
      {
        return true;
      }
      auto it = allowed->lower_bound( first );
      if( it != allowed->end() && *it <= last )
      {
        return true;
      }
    }
  }
  return false;
}

/// Frame to review for a class: the centre of the longest run of (countable)
/// frames at the peak count, earliest run on a tie. False when nothing counts.
bool
maxn_proposed_frame( const std::map< int, int >& deltas,
                     const std::set< int >* allowed, int& frame )
{
  const int peak = maxn_peak( deltas, allowed );
  if( peak <= 0 )
  {
    return false;
  }

  int best_length = 0;

  if( !allowed )
  {
    int running = 0, start = 0, end = 0;
    bool open = false;

    for( auto it = deltas.begin(); it != deltas.end(); ++it )
    {
      running += it->second;
      auto next = std::next( it );
      if( next == deltas.end() || running != peak )
      {
        continue;
      }

      // Adjacent constant-count pieces at the peak are one run
      start = ( open && end == it->first ) ? start : it->first;
      end = next->first;
      open = true;

      if( end - start > best_length )
      {
        best_length = end - start;
        frame = start + ( best_length - 1 ) / 2;
      }
    }
    return best_length > 0;
  }

  // With a frame list a run is consecutive listed frames at the peak
  std::vector< int > run;
  int running = 0;
  auto it = deltas.begin();

  for( int f : *allowed )
  {
    for( ; it != deltas.end() && it->first <= f; ++it )
    {
      running += it->second;
    }
    if( running != peak )
    {
      run.clear();
      continue;
    }
    run.push_back( f );
    if( static_cast< int >( run.size() ) > best_length )
    {
      best_length = static_cast< int >( run.size() );
      frame = run[( run.size() - 1 ) / 2];
    }
  }
  return best_length > 0;
}

/// Largest count of a frame -> count-change map on frames first to last.
int
maxn_window_peak( const std::map< int, int >& deltas, int first, int last )
{
  int running = 0;
  int peak = 0;

  for( auto it = deltas.begin(); it != deltas.end() && it->first <= last; ++it )
  {
    running += it->second;
    auto next = std::next( it );
    if( next == deltas.end() || next->first > first )
    {
      peak = std::max( peak, running );
    }
  }
  return peak;
}

/// Frames from a frame to the nearest groundtruth frame at the given count.
int
maxn_peak_distance( const std::map< int, int >& gt, int truth, int frame )
{
  int distance = std::numeric_limits< int >::max();
  for( const auto& run : maxn_runs( gt, truth, truth ) )
  {
    distance = std::min( distance,
      std::max( { 0, run.first - frame, frame - ( run.second - 1 ) } ) );
  }
  return distance;
}

} // end anonymous namespace

void
model_evaluator::priv::compute_maxn_metrics( evaluation_results& results )
{
  if( !m_config.compute_tracking_metrics )
  {
    return;
  }

  // Count changes per frame, keyed by sequence then class; "" is all classes
  typedef std::map< std::string, std::map< int, int > > class_deltas;
  std::map< int, class_deltas > gt_deltas, comp_deltas;

  // Classes outside the MaxN class lists are counted on neither side
  auto counted = [&]( const std::string& name )
  {
    return !m_config.maxn_ignore_classes.count( name ) &&
      ( m_config.maxn_classes.empty() || m_config.maxn_classes.count( name ) );
  };

  // Groundtruth is counted from its states as annotated, no gap filling
  for( const auto& d : m_groundtruth )
  {
    if( !counted( d.class_name ) )
    {
      continue;
    }

    auto& seq = gt_deltas[d.sequence_id];
    for( const std::string& name : { d.class_name, std::string() } )
    {
      seq[name][d.orig_frame_id] += 1;
      seq[name][d.orig_frame_id + 1] -= 1;
    }
  }

  // Ids from the non-CSV readers restart on every frame, so are not tracks
  const bool ids_are_tracks = ( m_config.input_format.empty() ||
                                m_config.input_format == "viame_csv" );

  struct track_info
  {
    int sequence_id = 0;
    std::set< int > frames;
    std::map< std::string, std::pair< double, int > > votes;
  };

  std::map< int, track_info > tracks;
  int next_single_key = -1;

  for( const auto& d : m_computed )
  {
    // A detection without a track id is its own one-frame track
    const int key = ( ids_are_tracks && d.track_id >= 0 ) ? d.track_id
                                                          : next_single_key--;
    auto& track = tracks[key];
    track.sequence_id = d.sequence_id;
    track.frames.insert( d.orig_frame_id );

    auto& vote = track.votes[d.class_name];
    vote.first += std::max( 0.0, d.class_confidence );
    vote.second += 1;
  }

  for( const auto& t : tracks )
  {
    const auto& track = t.second;

    // Weighted vote; ties fall to the state count, then to name order
    const std::string* label = nullptr;
    std::pair< double, int > best( -1.0, 0 );
    for( const auto& v : track.votes )
    {
      if( v.second > best )
      {
        best = v.second;
        label = &v.first;
      }
    }

    if( !counted( *label ) )
    {
      continue;
    }

    auto& seq = comp_deltas[track.sequence_id];
    for( const std::string& name : { *label, std::string() } )
    {
      auto& deltas = seq[name];
      if( m_config.maxn_fill_gaps )
      {
        deltas[*track.frames.begin()] += 1;
        deltas[*track.frames.rbegin() + 1] -= 1;
        continue;
      }
      for( int frame : track.frames )
      {
        deltas[frame] += 1;
        deltas[frame + 1] -= 1;
      }
    }
  }

  // With a frame list, a filled gap only counts on frames that survived it
  // (those holding a state on either side); the rest were never scored.
  std::map< int, std::set< int > > kept_frames;
  if( !m_config.frame_whitelist.empty() )
  {
    for( const auto& d : m_groundtruth )
    {
      kept_frames[d.sequence_id].insert( d.orig_frame_id );
    }
    for( const auto& d : m_computed )
    {
      kept_frames[d.sequence_id].insert( d.orig_frame_id );
    }
  }

  std::set< int > sequences;
  for( const auto& s : gt_deltas ) { sequences.insert( s.first ); }
  for( const auto& s : comp_deltas ) { sequences.insert( s.first ); }

  // Each sequence is counted on its own, then the counts are summed
  std::map< std::string, std::map< std::string, double > > per_class;
  double all_truth_pairs = 0.0, all_frame_hits = 0.0;

  for( int sequence_id : sequences )
  {
    const auto& gt = gt_deltas[sequence_id];
    const auto& comp = comp_deltas[sequence_id];
    const std::set< int >* allowed =
      m_config.frame_whitelist.empty() ? nullptr : &kept_frames[sequence_id];

    // Time margin in frames, at the sequence's own frame rate when known
    auto fps_it = m_sequence_fps.find( sequence_id );
    const double fps = ( fps_it != m_sequence_fps.end() )
      ? fps_it->second : m_config.maxn_frame_rate;
    const int margin = std::max( 0, static_cast< int >(
      std::lround( m_config.maxn_time_margin * fps ) ) );

    std::set< std::string > names;
    for( const auto& c : gt ) { names.insert( c.first ); }
    for( const auto& c : comp ) { names.insert( c.first ); }

    for( const auto& name : names )
    {
      auto gt_it = gt.find( name );
      auto comp_it = comp.find( name );
      const int truth = ( gt_it != gt.end() ) ? maxn_peak( gt_it->second ) : 0;
      const int computed =
        ( comp_it != comp.end() ) ? maxn_peak( comp_it->second, allowed ) : 0;
      const double error = std::abs( truth - computed );

      // Judge the frame the computed peak sends a reviewer to
      bool frame_hit = false;
      double frame_recall = 0.0;
      double frame_distance = m_config.maxn_distance_cap;
      int proposed = 0;

      if( truth > 0 && comp_it != comp.end() &&
          maxn_proposed_frame( comp_it->second, allowed, proposed ) )
      {
        const int distance =
          maxn_peak_distance( gt_it->second, truth, proposed );
        frame_hit = distance <= margin;
        frame_recall = static_cast< double >( maxn_window_peak(
          gt_it->second, proposed - margin, proposed + margin ) ) / truth;
        frame_distance = std::min( frame_distance,
          ( fps > 0 ) ? distance / fps : 0.0 );
      }

      if( name.empty() )
      {
        results.maxn_all_error += error;
        if( truth > 0 )
        {
          all_truth_pairs += 1;
          all_frame_hits += frame_hit ? 1 : 0;
          results.maxn_all_frame_recall += frame_recall;
          results.maxn_all_frame_distance += frame_distance;
        }
        continue;
      }

      results.maxn_error += error;
      results.maxn_truth += truth;
      results.maxn_computed += computed;
      results.maxn_missed += ( truth > 0 && computed == 0 ) ? 1 : 0;
      results.maxn_phantom += ( computed > 0 && truth == 0 ) ? 1 : 0;

      auto& entry = per_class[name];
      entry["maxn_error"] += error;
      entry["maxn_truth"] += truth;
      entry["maxn_computed"] += computed;

      if( truth > 0 )
      {
        results.maxn_truth_pairs += 1;
        results.maxn_frame_hits += frame_hit ? 1 : 0;
        results.maxn_frame_recall += frame_recall;
        results.maxn_frame_distance += frame_distance;
        entry["maxn_truth_pairs"] += 1;
        entry["maxn_frame_hits"] += frame_hit ? 1 : 0;
        entry["maxn_frame_recall"] += frame_recall;
        entry["maxn_frame_distance"] += frame_distance;
      }

      if( truth == 0 && computed == 0 )
      {
        continue;
      }

      // Right total, and reached within the margin of a groundtruth peak
      const int tolerance = static_cast< int >(
        std::floor( m_config.maxn_count_tolerance * truth + 1e-9 ) );
      const bool passed = truth > 0 && error <= tolerance &&
        comp_it != comp.end() &&
        maxn_near_peak( gt_it->second, comp_it->second, truth, tolerance,
                        margin, allowed );
      const double rel_error = std::min( 1.0, error / std::max( truth, 1 ) );

      results.maxn_pairs += 1;
      results.maxn_passed += passed ? 1 : 0;
      results.maxn_rel_error += rel_error;
      entry["maxn_pairs"] += 1;
      entry["maxn_passed"] += passed ? 1 : 0;
      entry["maxn_rel_error"] += rel_error;
    }
  }

  if( results.maxn_pairs > 0 )
  {
    results.maxn_rel_error /= results.maxn_pairs;
    results.maxn_pass_rate = results.maxn_passed / results.maxn_pairs;
  }
  if( results.maxn_truth_pairs > 0 )
  {
    results.maxn_frame_hit_rate =
      results.maxn_frame_hits / results.maxn_truth_pairs;
    results.maxn_frame_recall /= results.maxn_truth_pairs;
    results.maxn_frame_distance /= results.maxn_truth_pairs;
  }
  // Mostly whether the reviewer lands on the peak, partly the count there
  const double frame_weight = m_config.maxn_frame_weight;
  auto weighted = [&]( double truth_pairs, double hit_rate, double rel_error )
  {
    return ( truth_pairs > 0 ? frame_weight * ( 1.0 - hit_rate ) : 0.0 ) +
           ( 1.0 - frame_weight ) * rel_error;
  };
  results.maxn_weighted_error = weighted( results.maxn_truth_pairs,
    results.maxn_frame_hit_rate, results.maxn_rel_error );

  if( all_truth_pairs > 0 )
  {
    results.maxn_all_frame_hit_rate = all_frame_hits / all_truth_pairs;
    results.maxn_all_frame_recall /= all_truth_pairs;
    results.maxn_all_frame_distance /= all_truth_pairs;
  }

  // Fill the per-class table, when there is one; uncounted classes get zeros
  for( auto& entry : results.per_class_metrics )
  {
    const auto& counts = per_class[entry.first];
    for( const char* key : { "maxn_error", "maxn_truth", "maxn_computed",
                             "maxn_pairs", "maxn_passed",
                             "maxn_truth_pairs", "maxn_frame_hits" } )
    {
      auto it = counts.find( key );
      entry.second[key] = ( it != counts.end() ) ? it->second : 0.0;
    }

    // Rates are means over the class's own pairs
    const double pairs = entry.second["maxn_pairs"];
    auto rel = counts.find( "maxn_rel_error" );
    entry.second["maxn_rel_error"] =
      ( pairs > 0 && rel != counts.end() ) ? rel->second / pairs : 0.0;
    entry.second["maxn_pass_rate"] =
      ( pairs > 0 ) ? entry.second["maxn_passed"] / pairs : 0.0;

    // Frame metrics are means over the class's truth pairs
    const double truth_pairs = entry.second["maxn_truth_pairs"];
    entry.second["maxn_frame_hit_rate"] = ( truth_pairs > 0 )
      ? entry.second["maxn_frame_hits"] / truth_pairs : 0.0;
    for( const char* key : { "maxn_frame_recall", "maxn_frame_distance" } )
    {
      auto it = counts.find( key );
      entry.second[key] = ( truth_pairs > 0 && it != counts.end() )
        ? it->second / truth_pairs : 0.0;
    }
    entry.second["maxn_weighted_error"] = weighted( truth_pairs,
      entry.second["maxn_frame_hit_rate"], entry.second["maxn_rel_error"] );
  }
}

// =============================================================================
// evaluation_results implementation

void
evaluation_results::populate_all_metrics()
{
  all_metrics.clear();

  // Detection metrics
  all_metrics["true_positives"] = true_positives;
  all_metrics["false_positives"] = false_positives;
  all_metrics["false_negatives"] = false_negatives;
  all_metrics["precision"] = precision;
  all_metrics["recall"] = recall;
  all_metrics["f1_score"] = f1_score;
  all_metrics["mcc"] = mcc;
  all_metrics["average_precision"] = average_precision;
  all_metrics["ap_any"] = ap_any;
  all_metrics["ap50"] = ap50;
  all_metrics["ap75"] = ap75;
  all_metrics["ap50_95"] = ap50_95;
  all_metrics["false_discovery_rate"] = false_discovery_rate;
  all_metrics["miss_rate"] = miss_rate;

  // Localization metrics
  all_metrics["mean_iou"] = mean_iou;
  all_metrics["median_iou"] = median_iou;
  all_metrics["mean_center_distance"] = mean_center_distance;
  all_metrics["mean_size_error"] = mean_size_error;

  // Segmentation, keypoint and length metrics
  all_metrics["polygon_pairs"] = polygon_pairs;
  all_metrics["mean_polygon_iou"] = mean_polygon_iou;
  all_metrics["median_polygon_iou"] = median_polygon_iou;
  all_metrics["keypoint_pairs"] = keypoint_pairs;
  all_metrics["head_mean_error"] = head_mean_error;
  all_metrics["tail_mean_error"] = tail_mean_error;
  all_metrics["keypoint_mean_error"] = keypoint_mean_error;
  all_metrics["head_pck"] = head_pck;
  all_metrics["tail_pck"] = tail_pck;
  all_metrics["keypoint_pck"] = keypoint_pck;
  all_metrics["length_pairs"] = length_pairs;
  all_metrics["length_mae"] = length_mae;
  all_metrics["length_mape"] = length_mape;
  all_metrics["length_rmse"] = length_rmse;
  all_metrics["length_bias"] = length_bias;

  // MOT metrics
  all_metrics["mota"] = mota;
  all_metrics["motp"] = motp;
  all_metrics["idf1"] = idf1;
  all_metrics["idp"] = idp;
  all_metrics["idr"] = idr;
  all_metrics["id_switches"] = id_switches;
  all_metrics["fragmentations"] = fragmentations;
  all_metrics["mostly_tracked"] = mostly_tracked;
  all_metrics["partially_tracked"] = partially_tracked;
  all_metrics["mostly_lost"] = mostly_lost;
  all_metrics["num_transfer"] = num_transfer;
  all_metrics["num_ascend"] = num_ascend;
  all_metrics["num_migrate"] = num_migrate;

  // HOTA metrics
  all_metrics["hota"] = hota;
  all_metrics["deta"] = deta;
  all_metrics["assa"] = assa;
  all_metrics["loca"] = loca;

  // KWANT metrics
  all_metrics["avg_track_continuity"] = avg_track_continuity;
  all_metrics["avg_track_purity"] = avg_track_purity;
  all_metrics["avg_target_continuity"] = avg_target_continuity;
  all_metrics["avg_target_purity"] = avg_target_purity;
  all_metrics["track_pd"] = track_pd;
  all_metrics["track_fa"] = track_fa;

  // Track quality metrics
  all_metrics["avg_track_length"] = avg_track_length;
  all_metrics["avg_gt_track_length"] = avg_gt_track_length;
  all_metrics["track_completeness"] = track_completeness;
  all_metrics["avg_gap_length"] = avg_gap_length;

  // MaxN count metrics
  all_metrics["maxn_error"] = maxn_error;
  all_metrics["maxn_truth"] = maxn_truth;
  all_metrics["maxn_computed"] = maxn_computed;
  all_metrics["maxn_missed"] = maxn_missed;
  all_metrics["maxn_phantom"] = maxn_phantom;
  all_metrics["maxn_all_error"] = maxn_all_error;
  all_metrics["maxn_rel_error"] = maxn_rel_error;
  all_metrics["maxn_pairs"] = maxn_pairs;
  all_metrics["maxn_passed"] = maxn_passed;
  all_metrics["maxn_pass_rate"] = maxn_pass_rate;
  all_metrics["maxn_truth_pairs"] = maxn_truth_pairs;
  all_metrics["maxn_frame_hits"] = maxn_frame_hits;
  all_metrics["maxn_frame_hit_rate"] = maxn_frame_hit_rate;
  all_metrics["maxn_weighted_error"] = maxn_weighted_error;
  all_metrics["maxn_frame_recall"] = maxn_frame_recall;
  all_metrics["maxn_frame_distance"] = maxn_frame_distance;
  all_metrics["maxn_all_frame_hit_rate"] = maxn_all_frame_hit_rate;
  all_metrics["maxn_all_frame_recall"] = maxn_all_frame_recall;
  all_metrics["maxn_all_frame_distance"] = maxn_all_frame_distance;

  // Normalized rates
  all_metrics["mt_ratio"] = mt_ratio;
  all_metrics["pt_ratio"] = pt_ratio;
  all_metrics["ml_ratio"] = ml_ratio;
  all_metrics["faf"] = faf;

  // Classification metrics
  all_metrics["classification_accuracy"] = classification_accuracy;
  all_metrics["mean_ap"] = mean_ap;

  // Statistics
  all_metrics["total_gt_objects"] = total_gt_objects;
  all_metrics["total_computed"] = total_computed;
  all_metrics["total_frames"] = total_frames;
  all_metrics["total_gt_tracks"] = total_gt_tracks;
  all_metrics["total_computed_tracks"] = total_computed_tracks;
}

// =============================================================================
// model_evaluator implementation

model_evaluator::model_evaluator()
  : d( new priv )
{
}

model_evaluator::~model_evaluator() = default;

model_evaluator::model_evaluator( model_evaluator&& ) noexcept = default;

model_evaluator&
model_evaluator::operator=( model_evaluator&& ) noexcept = default;

void
model_evaluator::set_config( const evaluation_config& config )
{
  d->m_config = config;
}

evaluation_config
model_evaluator::get_config() const
{
  return d->m_config;
}

evaluation_results
model_evaluator::evaluate(
  const std::vector< std::string >& computed_files,
  const std::vector< std::string >& groundtruth_files )
{
  evaluation_results results;

  if( computed_files.size() != groundtruth_files.size() )
  {
    LOG_ERROR( d->m_logger,
      "Mismatch between computed files (" << computed_files.size()
      << ") and groundtruth files (" << groundtruth_files.size() << ")" );
    results.populate_all_metrics();
    return results;
  }

  // Clear previous data
  d->m_computed.clear();
  d->m_groundtruth.clear();
  d->m_frame_id_map.clear();
  d->m_gt_track_id_map.clear();
  d->m_comp_track_id_map.clear();
  d->m_next_frame_key = 0;
  d->m_next_track_key = 0;
  d->m_sequence_fps.clear();

  // Load all files. Each computed/truth pair is one sequence: frame and track
  // IDs are remapped per sequence so that identically numbered frames or
  // tracks in different sequences are never matched against each other.
  for( size_t i = 0; i < computed_files.size(); i++ )
  {
    const int sequence_id = static_cast< int >( i );

    const bool use_csv = ( d->m_config.input_format.empty() ||
                           d->m_config.input_format == "viame_csv" );

    if( !( use_csv
             ? d->parse_viame_csv( computed_files[i], d->m_computed,
                                   false, sequence_id )
             : d->parse_via_kwiver( computed_files[i], d->m_computed,
                                    false, sequence_id ) ) )
    {
      LOG_WARN( d->m_logger, "Failed to parse computed file: " << computed_files[i] );
    }
    if( !( use_csv
             ? d->parse_viame_csv( groundtruth_files[i], d->m_groundtruth,
                                   true, sequence_id )
             : d->parse_via_kwiver( groundtruth_files[i], d->m_groundtruth,
                                    true, sequence_id ) ) )
    {
      LOG_WARN( d->m_logger, "Failed to parse groundtruth file: " << groundtruth_files[i] );
    }

    // The groundtruth file's frame rate wins, as peak frames are its frames
    for( const auto& file : { groundtruth_files[i], computed_files[i] } )
    {
      const double fps = use_csv ? get_file_frame_rate( file ) : -1.0;
      if( fps > 0.0 )
      {
        d->m_sequence_fps[sequence_id] = fps;
        break;
      }
    }
  }

  LOG_INFO( d->m_logger, "Loaded " << d->m_computed.size()
            << " computed detections and " << d->m_groundtruth.size()
            << " ground truth annotations" );

  for( size_t i = 0; i < d->m_computed.size(); ++i )
  {
    d->m_computed[i].all_index = static_cast< int >( i );
  }
  for( size_t i = 0; i < d->m_groundtruth.size(); ++i )
  {
    d->m_groundtruth[i].all_index = static_cast< int >( i );
  }

  // Retained so evaluate_loaded() can re-filter without re-parsing
  d->m_computed_all = d->m_computed;
  d->m_groundtruth_all = d->m_groundtruth;

  d->precompute_polygon_ious();

  // Build caches for efficient processing
  d->build_caches();

  // Perform matching using cached IoU matrices
  d->perform_matching();

  // Compute all metrics
  d->compute_detection_metrics( results );
  d->compute_localization_metrics( results );
  d->compute_mot_metrics( results );
  d->compute_hota_metrics( results );
  d->compute_kwant_metrics( results );
  d->compute_track_quality_metrics( results );
  d->compute_average_precision( results );
  d->compute_multi_threshold_ap( results );
  d->compute_per_class_metrics( results );
  d->compute_maxn_metrics( results );
  d->compute_classification_metrics( results );

  // Populate the combined map
  results.populate_all_metrics();

  LOG_INFO( d->m_logger, "Evaluation complete: "
            << "Precision=" << std::fixed << std::setprecision( 4 ) << results.precision
            << ", Recall=" << results.recall
            << ", F1=" << results.f1_score
            << ", MOTA=" << results.mota
            << ", IDF1=" << results.idf1
            << ", HOTA=" << results.hota );

  return results;
}

std::map< std::string, double >
model_evaluator::evaluate_to_map(
  const std::vector< std::string >& computed_files,
  const std::vector< std::string >& groundtruth_files )
{
  auto results = evaluate( computed_files, groundtruth_files );
  return results.all_metrics;
}

// =============================================================================
// Convenience function

std::map< std::string, double >
evaluate_models(
  const std::vector< std::string >& computed_files,
  const std::vector< std::string >& groundtruth_files,
  const evaluation_config& config )
{
  model_evaluator evaluator;
  evaluator.set_config( config );
  return evaluator.evaluate_to_map( computed_files, groundtruth_files );
}

// =============================================================================
// Plotting data generation
// =============================================================================

namespace {

/// Build a PR curve point from running counts
pr_curve_point
make_pr_point( double confidence, int tp, int fp, int total_gt )
{
  pr_curve_point prp;
  prp.confidence = confidence;
  prp.tp = tp;
  prp.fp = fp;
  prp.fn = total_gt - tp;

  if( tp + fp > 0 )
  {
    prp.precision = static_cast< double >( tp ) / ( tp + fp );
  }
  if( total_gt > 0 )
  {
    prp.recall = static_cast< double >( tp ) / total_gt;
  }
  if( prp.precision + prp.recall > 0 )
  {
    prp.f1 = 2.0 * prp.precision * prp.recall / ( prp.precision + prp.recall );
  }

  return prp;
}

/// Finish a PR curve: max F1, best threshold, and all-point interpolated AP.
///
/// Uses the same all-point interpolation as model_evaluator::priv, so the AP
/// annotated on a plot agrees with the AP in the metric summary. (The 11-point
/// PASCAL VOC 2007 interpolation this previously used disagreed with it.)
void
finalize_pr_curve( pr_curve_data& curve )
{
  double max_f1 = 0.0;
  double best_threshold = 0.0;

  for( const auto& pt : curve.points )
  {
    if( pt.f1 > max_f1 )
    {
      max_f1 = pt.f1;
      best_threshold = pt.confidence;
    }
  }

  curve.max_f1 = max_f1;
  curve.best_threshold = best_threshold;

  // Points are in descending confidence order, i.e. ascending recall.
  // Interpolate precision to be monotonically decreasing, then integrate.
  std::vector< double > precisions;
  precisions.reserve( curve.points.size() );
  for( const auto& pt : curve.points )
  {
    precisions.push_back( pt.precision );
  }

  for( int i = static_cast< int >( precisions.size() ) - 2; i >= 0; i-- )
  {
    precisions[i] = std::max( precisions[i], precisions[i + 1] );
  }

  double ap = 0.0;
  double prev_recall = 0.0;
  for( size_t i = 0; i < curve.points.size(); i++ )
  {
    ap += precisions[i] * ( curve.points[i].recall - prev_recall );
    prev_recall = curve.points[i].recall;
  }

  curve.average_precision = ap;
}

} // anonymous namespace

pr_curve_data
model_evaluator::generate_pr_curve()
{
  pr_curve_data result;

  if( d->m_computed.empty() || d->m_groundtruth.empty() )
  {
    return result;
  }

  // Sort computed detections by confidence descending
  std::vector< size_t > sorted_indices( d->m_computed.size() );
  std::iota( sorted_indices.begin(), sorted_indices.end(), 0 );
  std::stable_sort( sorted_indices.begin(), sorted_indices.end(),
    [this]( size_t a, size_t b )
    {
      return d->m_computed[a].confidence > d->m_computed[b].confidence;
    } );

  const int total_gt = static_cast< int >( d->m_groundtruth.size() );
  int tp = 0, fp = 0;

  // Track which GT have been matched
  std::vector< bool > gt_matched( d->m_groundtruth.size(), false );

  // Group GT by frame for efficient lookup
  std::map< int, std::vector< size_t > > gt_by_frame;
  for( size_t i = 0; i < d->m_groundtruth.size(); i++ )
  {
    gt_by_frame[d->m_groundtruth[i].frame_id].push_back( i );
  }

  // Process detections in confidence order. A curve point is emitted only once
  // an entire group of detections tied on the same confidence has been
  // consumed, so each point corresponds to a threshold that is actually
  // realizable: emitting mid-group would split ties arbitrarily.
  bool have_prev = false;
  double prev_conf = 0.0;

  for( size_t idx : sorted_indices )
  {
    const auto& det = d->m_computed[idx];

    if( have_prev && det.confidence != prev_conf )
    {
      result.points.push_back( make_pr_point( prev_conf, tp, fp, total_gt ) );
    }

    bool matched = false;
    auto frame_it = gt_by_frame.find( det.frame_id );
    if( frame_it != gt_by_frame.end() )
    {
      double best_iou = 0.0;
      size_t best_gt = 0;

      for( size_t gi : frame_it->second )
      {
        if( gt_matched[gi] )
          continue;

        double iou = d->compute_iou( det, d->m_groundtruth[gi] );
        if( iou > best_iou && iou >= d->m_config.iou_threshold )
        {
          best_iou = iou;
          best_gt = gi;
          matched = true;
        }
      }

      if( matched )
      {
        gt_matched[best_gt] = true;
      }
    }

    if( matched )
    {
      tp++;
    }
    else
    {
      fp++;
    }

    prev_conf = det.confidence;
    have_prev = true;
  }

  if( have_prev )
  {
    result.points.push_back( make_pr_point( prev_conf, tp, fp, total_gt ) );
  }

  finalize_pr_curve( result );

  return result;
}

std::map< std::string, pr_curve_data >
model_evaluator::generate_per_class_pr_curves()
{
  std::map< std::string, pr_curve_data > result;

  // Get all class names
  std::set< std::string > all_classes;
  for( const auto& det : d->m_computed )
  {
    if( !det.class_name.empty() )
    {
      all_classes.insert( det.class_name );
    }
  }
  for( const auto& det : d->m_groundtruth )
  {
    if( !det.class_name.empty() )
    {
      all_classes.insert( det.class_name );
    }
  }

  // Generate PR curve for each class
  for( const auto& class_name : all_classes )
  {
    // Filter detections for this class
    std::vector< detection > class_computed;
    std::vector< detection > class_gt;

    for( const auto& det : d->m_computed )
    {
      if( det.class_name == class_name )
      {
        class_computed.push_back( det );
      }
    }
    for( const auto& det : d->m_groundtruth )
    {
      if( det.class_name == class_name )
      {
        class_gt.push_back( det );
      }
    }

    if( class_gt.empty() )
      continue;

    // Sort by confidence descending
    std::stable_sort( class_computed.begin(), class_computed.end(),
      []( const detection& a, const detection& b )
      {
        return a.confidence > b.confidence;
      } );

    pr_curve_data curve;
    curve.class_name = class_name;

    const int total_gt = static_cast< int >( class_gt.size() );
    int tp = 0, fp = 0;

    std::vector< bool > gt_matched( class_gt.size(), false );

    // Group GT by frame
    std::map< int, std::vector< size_t > > gt_by_frame;
    for( size_t i = 0; i < class_gt.size(); i++ )
    {
      gt_by_frame[class_gt[i].frame_id].push_back( i );
    }

    // Emit one point per distinct confidence, after the whole tied group
    bool have_prev = false;
    double prev_conf = 0.0;

    for( const auto& det : class_computed )
    {
      if( have_prev && det.confidence != prev_conf )
      {
        curve.points.push_back( make_pr_point( prev_conf, tp, fp, total_gt ) );
      }

      bool matched = false;
      auto frame_it = gt_by_frame.find( det.frame_id );
      if( frame_it != gt_by_frame.end() )
      {
        double best_iou = 0.0;
        size_t best_gt = 0;

        for( size_t gi : frame_it->second )
        {
          if( gt_matched[gi] )
            continue;

          double iou = d->compute_iou( det, class_gt[gi] );
          if( iou > best_iou && iou >= d->m_config.iou_threshold )
          {
            best_iou = iou;
            best_gt = gi;
            matched = true;
          }
        }

        if( matched )
        {
          gt_matched[best_gt] = true;
        }
      }

      if( matched )
      {
        tp++;
      }
      else
      {
        fp++;
      }

      prev_conf = det.confidence;
      have_prev = true;
    }

    if( have_prev )
    {
      curve.points.push_back( make_pr_point( prev_conf, tp, fp, total_gt ) );
    }

    finalize_pr_curve( curve );

    result[class_name] = curve;
  }

  return result;
}

confusion_matrix_data
model_evaluator::generate_confusion_matrix()
{
  confusion_matrix_data result;

  // Get all class names and assign indices
  std::set< std::string > all_classes;
  for( const auto& det : d->m_computed )
  {
    if( !det.class_name.empty() )
    {
      all_classes.insert( det.class_name );
    }
  }
  for( const auto& det : d->m_groundtruth )
  {
    if( !det.class_name.empty() )
    {
      all_classes.insert( det.class_name );
    }
  }

  // Convert to vector and add "background" class for FP/FN
  result.class_names = std::vector< std::string >( all_classes.begin(), all_classes.end() );
  std::sort( result.class_names.begin(), result.class_names.end() );
  result.class_names.push_back( "background" );

  std::map< std::string, int > class_to_idx;
  for( size_t i = 0; i < result.class_names.size(); i++ )
  {
    class_to_idx[result.class_names[i]] = static_cast< int >( i );
  }

  int bg_idx = static_cast< int >( result.class_names.size() ) - 1;

  // Initialize matrix
  int n = static_cast< int >( result.class_names.size() );
  result.matrix.resize( n, std::vector< int >( n, 0 ) );

  // Use cached frame matches to build confusion matrix
  for( const auto& frame_match_pair : d->m_frame_matches )
  {
    const frame_matches& fm = frame_match_pair.second;
    int frame_id = frame_match_pair.first;

    // Get indices for this frame. A frame with ground truth but no detections
    // at all is present in m_frame_matches yet absent from m_computed_by_frame,
    // so both lookups have to tolerate a missing frame.
    const auto& comp_indices = d->m_computed_by_frame.count( frame_id ) ?
                               d->m_computed_by_frame.at( frame_id ) :
                               std::vector< size_t >();
    const auto& gt_indices = d->m_gt_by_frame.count( frame_id ) ?
                             d->m_gt_by_frame.at( frame_id ) :
                             std::vector< size_t >();

    // True positives - matched pairs
    for( const auto& match : fm.matches )
    {
      size_t comp_global = comp_indices[match.computed_idx];
      size_t gt_global = gt_indices[match.gt_idx];

      std::string gt_class = d->m_groundtruth[gt_global].class_name;
      std::string pred_class = d->m_computed[comp_global].class_name;

      if( gt_class.empty() ) gt_class = "background";
      if( pred_class.empty() ) pred_class = "background";

      int gt_idx = class_to_idx.count( gt_class ) ? class_to_idx[gt_class] : bg_idx;
      int pred_idx = class_to_idx.count( pred_class ) ? class_to_idx[pred_class] : bg_idx;

      result.matrix[gt_idx][pred_idx]++;
    }

    // False positives - predicted but no GT match
    for( int fp_idx : fm.false_positives )
    {
      size_t comp_global = comp_indices[fp_idx];
      std::string pred_class = d->m_computed[comp_global].class_name;
      if( pred_class.empty() ) pred_class = "background";

      int pred_idx = class_to_idx.count( pred_class ) ? class_to_idx[pred_class] : bg_idx;
      result.matrix[bg_idx][pred_idx]++;  // GT is background
    }

    // False negatives - GT with no prediction match
    for( int fn_idx : fm.false_negatives )
    {
      size_t gt_global = gt_indices[fn_idx];
      std::string gt_class = d->m_groundtruth[gt_global].class_name;
      if( gt_class.empty() ) gt_class = "background";

      int gt_idx = class_to_idx.count( gt_class ) ? class_to_idx[gt_class] : bg_idx;
      result.matrix[gt_idx][bg_idx]++;  // Predicted as background
    }
  }

  // Compute normalized matrix
  result.normalized_matrix.resize( n, std::vector< double >( n, 0.0 ) );
  int total = 0;
  int correct = 0;

  for( int i = 0; i < n; i++ )
  {
    int row_sum = 0;
    for( int j = 0; j < n; j++ )
    {
      row_sum += result.matrix[i][j];
    }

    if( row_sum > 0 )
    {
      for( int j = 0; j < n; j++ )
      {
        result.normalized_matrix[i][j] =
          static_cast< double >( result.matrix[i][j] ) / row_sum;
      }
    }

    // Per-class accuracy (diagonal / row sum)
    if( row_sum > 0 && i < bg_idx )
    {
      result.per_class_accuracy[result.class_names[i]] =
        static_cast< double >( result.matrix[i][i] ) / row_sum;
    }

    total += row_sum;
    correct += result.matrix[i][i];
  }

  if( total > 0 )
  {
    result.overall_accuracy = static_cast< double >( correct ) / total;
  }

  return result;
}

roc_curve_data
model_evaluator::generate_roc_curve()
{
  roc_curve_data result;

  if( d->m_computed.empty() || d->m_groundtruth.empty() )
  {
    return result;
  }

  // Sort computed detections by confidence descending
  std::vector< detection > sorted_computed = d->m_computed;
  std::stable_sort( sorted_computed.begin(), sorted_computed.end(),
    []( const detection& a, const detection& b )
    {
      return a.confidence > b.confidence;
    } );

  const int total_gt = static_cast< int >( d->m_groundtruth.size() );
  const int total_frames = static_cast< int >( d->m_frame_list.size() );

  std::vector< bool > gt_matched( d->m_groundtruth.size(), false );

  int tp = 0, fp = 0;

  auto make_point = [&]( double confidence )
  {
    roc_curve_point rp;
    rp.confidence = confidence;
    rp.true_positive_rate = total_gt > 0 ?
      static_cast< double >( tp ) / total_gt : 0.0;
    rp.false_alarms_per_frame = total_frames > 0 ?
      static_cast< double >( fp ) / total_frames : 0.0;
    return rp;
  };

  // Anchor the curve at the origin: at a confidence above every detection,
  // nothing fires, so there are no detections and no false alarms. Without it
  // the area of the first segment is silently dropped.
  roc_curve_point origin;
  origin.confidence = std::numeric_limits< double >::infinity();
  result.points.push_back( origin );

  // As with the PR curve, only emit a point once a whole group of detections
  // tied on one confidence has been consumed.
  bool have_prev = false;
  double prev_conf = 0.0;

  for( const auto& det : sorted_computed )
  {
    if( have_prev && det.confidence != prev_conf )
    {
      result.points.push_back( make_point( prev_conf ) );
    }

    bool matched = false;
    auto frame_it = d->m_gt_by_frame.find( det.frame_id );
    if( frame_it != d->m_gt_by_frame.end() )
    {
      double best_iou = 0.0;
      size_t best_gt = 0;

      for( size_t gi : frame_it->second )
      {
        if( gt_matched[gi] )
          continue;

        double iou = d->compute_iou( det, d->m_groundtruth[gi] );
        if( iou > best_iou && iou >= d->m_config.iou_threshold )
        {
          best_iou = iou;
          best_gt = gi;
          matched = true;
        }
      }

      if( matched )
      {
        gt_matched[best_gt] = true;
      }
    }

    if( matched )
    {
      tp++;
    }
    else
    {
      fp++;
    }

    prev_conf = det.confidence;
    have_prev = true;
  }

  if( have_prev )
  {
    result.points.push_back( make_point( prev_conf ) );
  }

  result.max_false_alarms_per_frame = result.points.back().false_alarms_per_frame;

  // Integrate Pd over the false alarm axis and normalize by the observed false
  // alarm range. The x axis is false alarms per frame, which is unbounded, so
  // the raw integral is not a classification AUC and is not bounded by one:
  // normalizing yields the mean probability of detection over the range the
  // detector actually operates in.
  double area = 0.0;
  for( size_t i = 1; i < result.points.size(); i++ )
  {
    double dx = result.points[i].false_alarms_per_frame -
                result.points[i-1].false_alarms_per_frame;
    double avg_y = ( result.points[i].true_positive_rate +
                     result.points[i-1].true_positive_rate ) / 2.0;
    area += dx * avg_y;
  }

  if( result.max_false_alarms_per_frame > 0.0 )
  {
    result.mean_pd = area / result.max_false_alarms_per_frame;
  }

  return result;
}


evaluation_results
model_evaluator::evaluate_loaded( double confidence_threshold,
                                  const std::string& class_filter )
{
  evaluation_results results;

  if( d->m_computed_all.empty() && d->m_groundtruth_all.empty() )
  {
    LOG_ERROR( d->m_logger,
      "evaluate_loaded() called before evaluate() loaded any data" );
    results.populate_all_metrics();
    return results;
  }

  d->m_computed.clear();
  d->m_groundtruth.clear();

  for( const auto& det : d->m_computed_all )
  {
    if( det.confidence < confidence_threshold )
    {
      continue;
    }
    if( !class_filter.empty() && det.class_name != class_filter )
    {
      continue;
    }
    d->m_computed.push_back( det );
  }

  // Groundtruth is filtered by class but never by confidence, for the same
  // reason evaluate() does not: dropping it would delete false negatives.
  for( const auto& gt : d->m_groundtruth_all )
  {
    if( !class_filter.empty() && gt.class_name != class_filter )
    {
      continue;
    }
    d->m_groundtruth.push_back( gt );
  }

  d->build_caches();
  d->perform_matching();

  d->compute_detection_metrics( results );
  d->compute_localization_metrics( results );
  d->compute_mot_metrics( results );
  d->compute_hota_metrics( results );
  d->compute_kwant_metrics( results );
  d->compute_track_quality_metrics( results );
  d->compute_average_precision( results );
  d->compute_multi_threshold_ap( results );
  d->compute_maxn_metrics( results );
  d->compute_classification_metrics( results );

  results.populate_all_metrics();
  return results;
}

evaluation_plot_data
model_evaluator::generate_plot_data()
{
  evaluation_plot_data result;

  // Generate PR curves
  result.overall_pr_curve = generate_pr_curve();
  result.per_class_pr_curves = generate_per_class_pr_curves();

  // Generate confusion matrix
  result.confusion_matrix = generate_confusion_matrix();

  // Generate ROC curve
  result.overall_roc_curve = generate_roc_curve();

  // Generate histograms

  // IoU histogram (20 bins from 0 to 1)
  result.iou_histogram.resize( 20, 0 );
  for( const auto& frame_match_pair : d->m_frame_matches )
  {
    for( const auto& match : frame_match_pair.second.matches )
    {
      int bin = std::min( 19, static_cast< int >( match.iou * 20 ) );
      result.iou_histogram[bin]++;
    }
  }

  // Track purity and continuity histograms (10 bins from 0% to 100%), filled
  // from the per-track values retained by the KWANT metric pass
  auto bin_fractions = []( const std::vector< double >& values,
                           std::vector< int >& histogram )
  {
    histogram.assign( 10, 0 );
    for( double value : values )
    {
      int bin = static_cast< int >( value * 10 );
      bin = std::max( 0, std::min( 9, bin ) );
      histogram[bin]++;
    }
  };

  bin_fractions( d->m_comp_track_purities, result.track_purity_histogram );
  bin_fractions( d->m_comp_track_continuities,
                 result.track_continuity_histogram );

  // Track length histogram
  for( const auto& pair : d->m_comp_track_lengths )
  {
    result.track_length_histogram[pair.second]++;
  }

  return result;
}

std::vector< match_record >
model_evaluator::get_matches() const
{
  std::vector< match_record > out;

  for( const auto& fm_pair : d->m_frame_matches )
  {
    const int frame_id = fm_pair.first;
    const auto& fm = fm_pair.second;

    auto comp_it = d->m_computed_by_frame.find( frame_id );
    auto gt_it = d->m_gt_by_frame.find( frame_id );

    static const std::vector< size_t > none;
    const auto& comp_indices =
      ( comp_it != d->m_computed_by_frame.end() ) ? comp_it->second : none;
    const auto& gt_indices =
      ( gt_it != d->m_gt_by_frame.end() ) ? gt_it->second : none;

    auto stamp = []( match_record& rec, const detection& det )
    {
      rec.sequence = det.sequence_id;
      rec.frame_name = det.frame_name;
      rec.frame_id = det.orig_frame_id;
    };

    for( const auto& m : fm.matches )
    {
      if( m.computed_idx < 0 || m.gt_idx < 0 ||
          static_cast< size_t >( m.computed_idx ) >= comp_indices.size() ||
          static_cast< size_t >( m.gt_idx ) >= gt_indices.size() )
      {
        continue;
      }
      const auto& comp = d->m_computed[comp_indices[m.computed_idx]];
      const auto& gt = d->m_groundtruth[gt_indices[m.gt_idx]];

      match_record rec;
      stamp( rec, comp );
      rec.status = "tp";
      rec.computed_id = comp.id;
      rec.gt_id = gt.id;
      rec.iou = m.iou;
      rec.confidence = comp.confidence;
      rec.computed_class = comp.class_name;
      rec.gt_class = gt.class_name;
      out.push_back( rec );
    }

    for( int ci : fm.false_positives )
    {
      if( ci < 0 || static_cast< size_t >( ci ) >= comp_indices.size() )
      {
        continue;
      }
      const auto& comp = d->m_computed[comp_indices[ci]];

      match_record rec;
      stamp( rec, comp );
      rec.status = "fp";
      rec.computed_id = comp.id;
      rec.confidence = comp.confidence;
      rec.computed_class = comp.class_name;
      out.push_back( rec );
    }

    for( int gi : fm.false_negatives )
    {
      if( gi < 0 || static_cast< size_t >( gi ) >= gt_indices.size() )
      {
        continue;
      }
      const auto& gt = d->m_groundtruth[gt_indices[gi]];

      match_record rec;
      stamp( rec, gt );
      rec.status = "fn";
      rec.gt_id = gt.id;
      rec.gt_class = gt.class_name;
      out.push_back( rec );
    }
  }

  return out;
}

// =============================================================================
// Export functions
// =============================================================================

bool
model_evaluator::export_pr_curve_csv(
  const pr_curve_data& curve,
  const std::string& filepath )
{
  std::ofstream file( filepath );
  if( !file.is_open() )
  {
    return false;
  }

  // The curve's own summary statistics, which a renderer annotates the plot
  // with. They cannot be recovered from the points: `average_precision` is
  // all-point interpolated by the evaluator, and anything recomputing it from
  // a sampled curve gets a different number.
  file << "# average_precision=" << std::fixed << std::setprecision( 6 )
       << curve.average_precision
       << ",max_f1=" << curve.max_f1
       << ",best_threshold=" << curve.best_threshold
       << "\n";

  file << "confidence,recall,precision,f1,tp,fp,fn\n";
  for( const auto& pt : curve.points )
  {
    file << std::fixed << std::setprecision( 6 )
         << pt.confidence << ","
         << pt.recall << ","
         << pt.precision << ","
         << pt.f1 << ","
         << pt.tp << ","
         << pt.fp << ","
         << pt.fn << "\n";
  }

  file.close();
  return true;
}

bool
model_evaluator::export_confusion_matrix_csv(
  const confusion_matrix_data& matrix,
  const std::string& filepath )
{
  std::ofstream file( filepath );
  if( !file.is_open() )
  {
    return false;
  }

  // Header row with class names
  file << "gt_class";
  for( const auto& name : matrix.class_names )
  {
    file << "," << name;
  }
  file << "\n";

  // Data rows
  for( size_t i = 0; i < matrix.class_names.size(); i++ )
  {
    file << matrix.class_names[i];
    for( size_t j = 0; j < matrix.class_names.size(); j++ )
    {
      file << "," << matrix.matrix[i][j];
    }
    file << "\n";
  }

  file.close();
  return true;
}

bool
model_evaluator::export_plot_data(
  const evaluation_plot_data& plot_data,
  const std::string& output_dir )
{
  namespace fs = std::filesystem;

  fs::path dir( output_dir );
  if( !fs::exists( dir ) )
  {
    std::error_code ec;
    if( !fs::create_directories( dir, ec ) )
    {
      return false;
    }
  }

  bool success = true;

  // Export overall PR curve
  success &= export_pr_curve_csv(
    plot_data.overall_pr_curve,
    ( dir / "pr_curve_overall.csv" ).string() );

  // Export per-class PR curves
  for( const auto& pair : plot_data.per_class_pr_curves )
  {
    std::string safe_name = pair.first;
    // Replace special characters in filename
    std::replace( safe_name.begin(), safe_name.end(), '/', '_' );
    std::replace( safe_name.begin(), safe_name.end(), '\\', '_' );
    std::replace( safe_name.begin(), safe_name.end(), ' ', '_' );

    success &= export_pr_curve_csv(
      pair.second,
      ( dir / ( "pr_curve_" + safe_name + ".csv" ) ).string() );
  }

  // Export confusion matrix
  success &= export_confusion_matrix_csv(
    plot_data.confusion_matrix,
    ( dir / "confusion_matrix.csv" ).string() );

  // Export ROC curve
  {
    std::ofstream file( ( dir / "roc_curve_overall.csv" ).string() );
    if( file.is_open() )
    {
      file << "confidence,false_alarms_per_frame,true_positive_rate\n";
      for( const auto& pt : plot_data.overall_roc_curve.points )
      {
        file << std::fixed << std::setprecision( 6 );

        // The leading anchor point sits above every detection's confidence
        if( std::isfinite( pt.confidence ) )
        {
          file << pt.confidence;
        }
        else
        {
          file << "inf";
        }

        file << "," << pt.false_alarms_per_frame
             << "," << pt.true_positive_rate << "\n";
      }
      file.close();
    }
    else
    {
      success = false;
    }
  }

  // Export histograms
  {
    std::ofstream file( ( dir / "histograms.csv" ).string() );
    if( file.is_open() )
    {
      // IoU histogram
      file << "iou_histogram\n";
      file << "bin_start,bin_end,count\n";
      for( size_t i = 0; i < plot_data.iou_histogram.size(); i++ )
      {
        file << std::fixed << std::setprecision( 2 )
             << ( i * 0.05 ) << "," << ( ( i + 1 ) * 0.05 ) << ","
             << plot_data.iou_histogram[i] << "\n";
      }

      // Track length histogram
      file << "\ntrack_length_histogram\n";
      file << "length,count\n";
      for( const auto& pair : plot_data.track_length_histogram )
      {
        file << pair.first << "," << pair.second << "\n";
      }

      // Track purity and continuity, ten bins of ten percent each. The
      // renderer used to take these straight from the struct, so they were
      // never written down; one reading this directory needs them here.
      auto write_percent_histogram =
        [ &file ]( const char* name, const std::vector< int >& histogram )
        {
          file << "\n" << name << "\n";
          file << "bin_start,bin_end,count\n";

          for( size_t i = 0; i < histogram.size(); i++ )
          {
            file << ( i * 10 ) << "," << ( ( i + 1 ) * 10 ) << ","
                 << histogram[i] << "\n";
          }
        };

      write_percent_histogram( "track_purity_histogram",
                               plot_data.track_purity_histogram );
      write_percent_histogram( "track_continuity_histogram",
                               plot_data.track_continuity_histogram );

      file.close();
    }
    else
    {
      success = false;
    }
  }

  return success;
}

namespace {

/// Escape a string for embedding in a JSON document
std::string
json_escape( const std::string& value )
{
  std::string out;
  out.reserve( value.size() + 8 );

  for( char c : value )
  {
    switch( c )
    {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n";  break;
      case '\r': out += "\\r";  break;
      case '\t': out += "\\t";  break;
      default:
        if( static_cast< unsigned char >( c ) < 0x20 )
        {
          std::ostringstream oss;
          oss << "\\u" << std::hex << std::setw( 4 ) << std::setfill( '0' )
              << static_cast< int >( c );
          out += oss.str();
        }
        else
        {
          out += c;
        }
        break;
    }
  }

  return out;
}

/// Render a double as a JSON number, or null when it is not finite (bare nan
/// and inf tokens are not valid JSON)
std::string
json_number( double value )
{
  if( !std::isfinite( value ) )
  {
    return "null";
  }

  std::ostringstream oss;
  oss << value;
  return oss.str();
}

} // anonymous namespace

bool
model_evaluator::export_plot_data_json(
  const evaluation_plot_data& plot_data,
  const std::string& filepath )
{
  std::ofstream file( filepath );
  if( !file.is_open() )
  {
    return false;
  }

  file << "{\n";

  // Overall PR curve
  file << "  \"overall_pr_curve\": {\n";
  file << "    \"class_name\": \"" << json_escape( plot_data.overall_pr_curve.class_name ) << "\",\n";
  file << "    \"average_precision\": " << plot_data.overall_pr_curve.average_precision << ",\n";
  file << "    \"max_f1\": " << plot_data.overall_pr_curve.max_f1 << ",\n";
  file << "    \"best_threshold\": " << plot_data.overall_pr_curve.best_threshold << ",\n";
  file << "    \"points\": [\n";
  for( size_t i = 0; i < plot_data.overall_pr_curve.points.size(); i++ )
  {
    const auto& pt = plot_data.overall_pr_curve.points[i];
    file << "      {\"recall\": " << pt.recall
         << ", \"precision\": " << pt.precision
         << ", \"confidence\": " << pt.confidence
         << ", \"f1\": " << pt.f1 << "}";
    if( i < plot_data.overall_pr_curve.points.size() - 1 )
      file << ",";
    file << "\n";
  }
  file << "    ]\n";
  file << "  },\n";

  // Per-class PR curves
  file << "  \"per_class_pr_curves\": {\n";
  size_t class_idx = 0;
  for( const auto& pair : plot_data.per_class_pr_curves )
  {
    file << "    \"" << json_escape( pair.first ) << "\": {\n";
    file << "      \"average_precision\": " << pair.second.average_precision << ",\n";
    file << "      \"max_f1\": " << pair.second.max_f1 << ",\n";
    file << "      \"points\": [\n";
    for( size_t i = 0; i < pair.second.points.size(); i++ )
    {
      const auto& pt = pair.second.points[i];
      file << "        {\"recall\": " << pt.recall
           << ", \"precision\": " << pt.precision
           << ", \"confidence\": " << pt.confidence << "}";
      if( i < pair.second.points.size() - 1 )
        file << ",";
      file << "\n";
    }
    file << "      ]\n";
    file << "    }";
    if( ++class_idx < plot_data.per_class_pr_curves.size() )
      file << ",";
    file << "\n";
  }
  file << "  },\n";

  // Confusion matrix
  file << "  \"confusion_matrix\": {\n";
  file << "    \"class_names\": [";
  for( size_t i = 0; i < plot_data.confusion_matrix.class_names.size(); i++ )
  {
    file << "\"" << json_escape( plot_data.confusion_matrix.class_names[i] ) << "\"";
    if( i < plot_data.confusion_matrix.class_names.size() - 1 )
      file << ", ";
  }
  file << "],\n";
  file << "    \"matrix\": [\n";
  for( size_t i = 0; i < plot_data.confusion_matrix.matrix.size(); i++ )
  {
    file << "      [";
    for( size_t j = 0; j < plot_data.confusion_matrix.matrix[i].size(); j++ )
    {
      file << plot_data.confusion_matrix.matrix[i][j];
      if( j < plot_data.confusion_matrix.matrix[i].size() - 1 )
        file << ", ";
    }
    file << "]";
    if( i < plot_data.confusion_matrix.matrix.size() - 1 )
      file << ",";
    file << "\n";
  }
  file << "    ],\n";
  file << "    \"overall_accuracy\": " << plot_data.confusion_matrix.overall_accuracy << "\n";
  file << "  },\n";

  // Detection ROC / DET curve
  file << "  \"overall_roc_curve\": {\n";
  file << "    \"mean_pd\": "
       << json_number( plot_data.overall_roc_curve.mean_pd ) << ",\n";
  file << "    \"max_false_alarms_per_frame\": "
       << json_number( plot_data.overall_roc_curve.max_false_alarms_per_frame )
       << ",\n";
  file << "    \"points\": [\n";
  for( size_t i = 0; i < plot_data.overall_roc_curve.points.size(); i++ )
  {
    const auto& pt = plot_data.overall_roc_curve.points[i];
    file << "      {\"false_alarms_per_frame\": "
         << json_number( pt.false_alarms_per_frame )
         << ", \"tpr\": " << json_number( pt.true_positive_rate )
         << ", \"confidence\": " << json_number( pt.confidence ) << "}";
    if( i < plot_data.overall_roc_curve.points.size() - 1 )
      file << ",";
    file << "\n";
  }
  file << "    ]\n";
  file << "  },\n";

  // IoU histogram
  file << "  \"iou_histogram\": [";
  for( size_t i = 0; i < plot_data.iou_histogram.size(); i++ )
  {
    file << plot_data.iou_histogram[i];
    if( i < plot_data.iou_histogram.size() - 1 )
      file << ", ";
  }
  file << "],\n";

  // Track length histogram
  file << "  \"track_length_histogram\": {";
  size_t tl_idx = 0;
  for( const auto& pair : plot_data.track_length_histogram )
  {
    file << "\"" << pair.first << "\": " << pair.second;
    if( ++tl_idx < plot_data.track_length_histogram.size() )
      file << ", ";
  }
  file << "}\n";

  file << "}\n";

  file.close();
  return true;
}

} // namespace viame
