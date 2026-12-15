/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#include "train.h"

#include <viame/algorithm_framework/util/file_system.h>

#include <viame/algorithm_framework/plugin/plugin_manager.h>
#include <viame/algorithm_framework/applets/applet_context.h>
#include <viame/algorithm_framework/plugin/plugin_factory.h>
#include <viame/algorithm_framework/config/config_block.h>
#include <viame/algorithm_framework/config/config_block_io.h>
#include <viame/algorithm_framework/util/demangle.h>
#include <viame/algorithm_framework/util/wrap_text_block.h>
#include <viame/algorithm_framework/algo/algorithm.txx>
#include <viame/algorithm_framework/algo/train_detector.h>
#include <viame/algorithm_framework/algo/train_tracker.h>
#include <viame/algorithm_framework/algo/detected_object_set_input.h>
#include <viame/algorithm_framework/algo/image_object_detector.h>
#include <viame/algorithm_framework/algo/read_object_track_set.h>
#include <viame/algorithm_framework/algo/image_io.h>
#include <viame/core_types/image_container.h>
#include <viame/core_types/object_track_set.h>
#include <viame/core_types/category_hierarchy.h>
#include <viame/algorithm_framework/logger/logger.h>
#include <viame/algorithm_framework/util/get_paths.h>

#include <viame/pipeline_framework/process_exception.h>

#include <viame/utilities/utilities_file.h>
#include <viame/utilities/utilities_model_card.h>
#include <viame/utilities/utilities_image.h>
#include <viame/training/utilities_training.h>
#include <viame/utilities/manipulate_pipelines.h>
#include <viame/utilities/python_script_applet.h>
#include <viame/training/train_supervisor.h>

#ifdef VIAME_TOOLS_HAVE_IMAGE_PROCESSING
#include <viame/algorithm_framework/algo/video_input.h>
#include <viame/core_types/bounding_box.h>
#include <viame/image_kernels/draw.h>
#endif

#include <vector>
#include <unordered_set>
#include <string>
#include <map>
#include <set>
#include <fstream>
#include <iostream>
#include <sstream>
#include <memory>
#include <iterator>
#include <cstdlib>
#include <memory>
#include <regex>
#include <thread>
#include <ctime>
#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <random>

#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#include <process.h>
#else
#include <unistd.h>
#include <fcntl.h>
#endif

#if WIN32 || ( __cplusplus >= 201703L && __has_include(<filesystem>) )
  #include <filesystem>
  namespace filesystem = std::filesystem;
#elif __has_include(<experimental/filesystem>)
  #include <experimental/filesystem>
  namespace filesystem = std::experimental::filesystem;
#endif

namespace kv = viame;

namespace viame {
namespace tools {

const unsigned MAX_AUTO_AUGMENTATION_THREADS = 32;

// =======================================================================================
// Assorted configuration related helper functions
static kv::config_block_sptr default_config()
{
  kv::config_block_sptr config
    = kv::config_block::empty_config( "detector_trainer_tool" );

  // groundtruth_reader:type and image_reader:type are the two keys that
  // common_train_detector.conf supplies but the tool did not, so a tracker-only
  // run -- which loads no detector config at all -- failed on them in turn,
  // first with a bare "Configuration not valid." and then with "Invalid image
  // reader type specified". Both are needed by the frame preparation step that
  // detector and tracker runs share. The detector configs set the same values
  // and still override these.
  config->set_value( "groundtruth_reader:type", "auto",
    "Reader for per-frame groundtruth." );
  config->set_value( "track_reader:type", "viame_csv",
    "Reader for groundtruth re-read as tracks, with track ids preserved. Used "
    "by tracker training only; all packaged tracker configs set this same "
    "value and override it." );
  config->set_value( "image_reader:type", "ocv",
    "Reader used to check bit depth and load sample imagery." );
  config->set_value( "groundtruth_extensions", ".csv",
    "Groundtruth file extensions (csv, kw18, txt, etc...). Note: this is independent of "
    "the format that's stored in the file" );
  config->set_value( "groundtruth_style", "one_per_folder",
    "Can be either: \"one_per_file\" or \"one_per_folder\"" );
  config->set_value( "augmentation_pipeline", "",
    "Optional augmentation pipeline. Legacy input_adapter pipelines run per "
    "extracted frame; common_default_input pipelines run once over the whole "
    "input (video or image sequence) in a single pass." );
  config->set_value( "augmentation_cache", "augmented_images",
    "Directory to store augmented samples, a temp directiry is used if not specified." );
  config->set_value( "augmentation_threads", "0",
    "Number of data items to augment concurrently for single-pass (source-driven) "
    "pipelines. Each item is an independent subprocess, so this speeds up "
    "preparation on large multi-video/-folder datasets. 0 = one per logical "
    "core (at most 32), 1 = serial; either way capped at the item count." );
  config->set_value( "original_bit_depth", "false",
    "Keep the source bit depth when running single-pass augmentation, so "
    "bit-depth-sensitive pipelines (e.g. percentile normalization of 16-bit "
    "imagery) see the raw data. Implied by --normalize-16bit." );
  config->set_value( "regenerate_cache", "false",
    "If an augmentation cache already exists, should we regenerate it or use it as-is? "
    "Either way a sequence whose cache folder is missing or holds under 3 files is "
    "extracted; false will not complete a partially extracted one." );
  config->set_value( "augmented_ext_override", ".png",
    "Optional image extension over-ride for augmented images." );
  config->set_value( "default_percent_validation", "0.05",
    "Percent [0.0, 1.0] of validation samples to use if no manual files specified." );
  config->set_value( "validation_burst_frame_count", "500",
    "Number of sequential frames to use in validation set to avoid it being too similar to "
    "the training set." );
  config->set_value( "image_extensions",
    ".jpg;.jpeg;.JPG;.JPEG;.tif;.tiff;.TIF;.TIFF;.png;.PNG;.sgi;.SGI;.bmp;.BMP;.pgm;.PGM",
    "Semicolon list of seperated image extensions to use in training, images without "
    "this extension will not be included." );
  config->set_value( "video_extensions",
    ".mp4;.MP4;.mpg;.MPG;.mpeg;.MPEG;.avi;.AVI;.wmv;.WMV;.mov;.MOV;.webm;.WEBM;.ogg;.OGG",
    "Semicolon list of seperated video extensions to use in training, images without "
    "this extension will not be included." );
  config->set_value( "frame_format", "jpg",
    "Image format for cached frames, extracted or augmented (jpg or png). JPEG costs "
    "roughly a tenth of the disk of PNG and extracts faster, since the encode "
    "rather than the decode is what limits extraction on HD footage. Set to "
    "png for a lossless cache. Ignored when preserving input bit depth, which "
    "requires a lossless format." );
  // extract_video_frames() runs this value as a pipeline; "ffmpeg" was
  // never a code path, only doc text, so the default could not extract a
  // frame. Detector runs are unaffected -- common_train_detector.conf sets the
  // same pipeline as a relativepath and still overrides this -- but a
  // tracker-only run loads no config and so got the broken value.
  config->set_value( "video_extractor", "filter_default.pipe",
    "Pipeline used to extract frames from video. Either a path, or the name of "
    "a pipeline packaged in configs/pipelines." );
  config->set_value( "frame_rate", "5",
    "Default frame rate to use for videos when it is not manually specified inside of a "
    "groundtruth file." );
  config->set_value( "threshold", "0.00",
    "Optional threshold to provide on top of input groundtruth. This is useful if the "
    "truth is derived from some automated detector and is unfiltered." );
  config->set_value( "max_frame_count", "0",
    "Maximum number of frames to use in training, useful for debugging and speed "
    "optimization purposes." );
  config->set_value( "use_labels", "true",
    "Adjust labels based on labels.txt file in this loader instead of passing the "
    "responsibility to individual detector trainer classes." );
  config->set_value( "use_top_class_only", "true",
    "Use only each groundtruth detection's highest scoring class, discarding the "
    "rest of its score vector before it reaches the trainer. Set false to keep "
    "every class, counting each towards the label histogram and warning on any "
    "missing from labels.txt however low it ranks." );
  config->set_value( "downsample", "0",
    "Downsample factor applied across all inputs." );
  config->set_value( "targetted_downsample", "0",
    "Extra downsample factor applied across certain inputs." );
  config->set_value( "targetted_downsample_string", "",
    "Apply extra targetted downsample to inputs containing this string." );
  config->set_value( "secondary_frame_labels", "",
    "Secondary categories should be suppressed if a primary category is present "
    "on a particular frame." );
  config->set_value( "ignore_secondary_burst_count", "0",
    "After receiving a frame with a primary category, ignore this many secondary "
    "category frames before using the next secondary frame." );
  config->set_value( "secondary_downsample", "0",
    "Downsample factor for frames containing only secondary classes." );
  config->set_value( "hard_negative_categories", "",
    "Comma-separated hard-negative categories: kept through label adjustment and "
    "propagated to the windowed ignore_category, but excluded from output labels." );
  config->set_value( "check_override", "false",
    "Over-ride and ignore data safety checks." );
  config->set_value( "convert_to_full_frame", "false",
    "Convert input detections to full frame labels even if they're not." );
  config->set_value( "data_warning_file", "",
    "Optional file for storing possible data errors and warning." );
  config->set_value( "output_directory", "",
    "Directory to store trained model files and generated pipelines. "
    "If empty, files are written to the current directory, or to a staging "
    "folder named after output_file when that is set." );
  config->set_value( "output_file", "",
    "If specified, everything written to output_directory (pipelines, models, "
    "model card, evaluation) is packed into this zip file at the end of a "
    "successful run and the directory is removed." );
  config->set_value( "evaluation_frame_count", "20",
    "Frames drawn with truth and computed boxes for each evaluated split under "
    "model_evaluation/, sampled at random from frames with any box. 0 draws none." );
  config->set_value( "pipeline_template", "",
    "Optional template file for generating output pipeline. Keywords in the "
    "template will be replaced with values from the trainer." );
  config->set_value( "tracker_pipeline_template", "",
    "Optional template for the tracker trained in the same run. Written as its "
    "own pipe so the detector pipeline keeps its usual shape." );
  config->set_value( "output_tracker_pipeline_name", "tracker.pipe",
    "Name for the generated tracker pipeline file." );
  config->set_value( "tracker_detection_pipeline", "",
    "Detection pipeline run over the training frames to give tracker trainers "
    "the output of the detector they will run behind. Defaults to the detector "
    "trained in the same run; required for a tracker-only run unless each "
    "tracker sets its own computed_detections." );
  config->set_value( "tracker_detections_directory", "tracker_detections",
    "Where that detector output is written, one csv per training sequence." );
  config->set_value( "tracker_training_split", "auto",
    "Which split trackers are fit on. validation: the detector's validation "
    "split, which the detector did not train on, so its output there is what "
    "the tracker will see in use; the training split is then the tracker's "
    "validation data. train: the detector's training split. auto: validation "
    "when a detector is trained in the same run, else train." );
  config->set_value( "output_pipeline_name", "detector.pipe",
    "Name for the generated output pipeline file." );
  config->set_value( "bundle_dependencies", "false",
    "Copy every file the generated pipelines read from the install (detector "
    "and descriptor models, included pipe files) into the trained model, so it "
    "runs the same after the install's copies change or are removed." );

  kv::get_nested_algo_configuration< kv::algo::detected_object_set_input >
    ( "groundtruth_reader", config, kv::algo::detected_object_set_input_sptr() );
  kv::get_nested_algo_configuration< kv::algo::image_io >
    ( "image_reader", config, kv::algo::image_io_sptr() );
  kv::get_nested_algo_configuration< kv::algo::train_detector >
    ( "detector_trainer", config, kv::algo::train_detector_sptr() );
  kv::get_nested_algo_configuration< kv::algo::train_tracker >
    ( "tracker_trainer", config, kv::algo::train_tracker_sptr() );
  kv::get_nested_algo_configuration< kv::algo::read_object_track_set >
    ( "track_reader", config, kv::algo::read_object_track_set_sptr() );

  return config;
}

// =======================================================================================
// Setting over-ride helpers, shared by the --setting flag and --settings-file
typedef std::pair< kv::config_block_key_t, kv::config_block_value_t > config_setting_t;

// Split a "block:key=value" string into its key and value halves. Returns false
// with a populated error message if the string is not a valid setting.
//
// Any keypath depth is accepted, top level tool keys such as "downsample"
// included. Typos are caught by apply_command_line_setting checking the key
// against the config's registered defaults, which rejects a misspelled block
// key too -- the old "must be at least a:b" rule caught neither.
static bool parse_config_setting( const std::string& setting,
                                  config_setting_t& parsed,
                                  std::string& error,
                                  bool require_block_key = true )
{
  size_t const split_pos = setting.find( "=" );

  if( split_pos == std::string::npos )
  {
    error = "Error: The setting \'" + setting + "\' does not contain the \'=\' "
      "string which separates the key from the value";
    return false;
  }

  kv::config_block_key_t setting_key = setting.substr( 0, split_pos );
  kv::config_block_value_t setting_value = setting.substr( split_pos + 1 );

  kv::config_block_keys_t keys;

  kv::tokenize( setting_key, keys,
    kv::config_block::block_sep(),
    kv::TokenizeTrimEmpty );

  if( keys.empty() )
  {
    error = "Error: The setting \'" + setting + "\' has an empty key";
    return false;
  }

  ( void ) require_block_key;

  parsed = config_setting_t( setting_key, setting_value );
  return true;
}

// Load key=value lines from a settings file. Blank lines and # comments are
// skipped; malformed lines are reported and ignored.
static bool load_settings_file( const std::string& filename,
                                std::vector< config_setting_t >& settings )
{
  std::ifstream input( filename.c_str() );

  if( !input )
  {
    std::cerr << "Unable to open settings file: " << filename << std::endl;
    return false;
  }

  std::string line;

  while( std::getline( input, line ) )
  {
    std::size_t start = line.find_first_not_of( " \t\r\n" );

    if( start == std::string::npos || line[ start ] == '#' )
    {
      continue;
    }

    std::size_t end = line.find_last_not_of( " \t\r\n" );
    std::string setting = line.substr( start, end - start + 1 );

    config_setting_t parsed;
    std::string error;

    if( parse_config_setting( setting, parsed, error, false ) )
    {
      settings.push_back( parsed );
    }
    else
    {
      std::cerr << "Warning: ignoring line in " << filename
                << ": " << error << std::endl;
    }
  }

  return true;
}

static void apply_settings( kv::config_block_sptr config,
                            const std::vector< config_setting_t >& settings )
{
  for( const auto& setting : settings )
  {
    config->set_value( setting.first, setting.second );
  }
}

// Apply every --setting command line over-ride, in the order given.
//
// A misspelled top-level key would otherwise be accepted and silently ignored,
// so those are checked against the config's registered defaults. Block keys
// cannot be checked here: an algorithm's keys only exist once it is
// instantiated, which is long after this runs, so every correct nested
// over-ride would fail the same test.
static void apply_command_line_setting(
  kv::config_block_sptr config,
  const std::vector< std::string >& opt_settings )
{
  for( const auto& setting : opt_settings )
  {
    if( setting.empty() )
    {
      continue;
    }

    config_setting_t parsed;
    std::string error;

    if( !parse_config_setting( setting, parsed, error ) )
    {
      throw std::runtime_error( error );
    }

    if( parsed.first.find( kv::config_block::block_sep() ) ==
          std::string::npos &&
        !config->has_value( parsed.first ) )
    {
      throw std::runtime_error(
        "Error: \'" + parsed.first + "\' is not a setting this tool knows. "
        "Check the spelling, or use -o to dump the available keys." );
    }

    config->set_value( parsed.first, parsed.second );
  }
}

// Apply --continue: reuse the extracted-frame and chip caches from a prior run
// in the same directory, and resume trainer checkpoints where the trainer
// supports it. Called before the --setting over-rides so those still win.
static void apply_continue_settings( kv::config_block_sptr config,
                                     const std::string& trainer_root )
{
  config->set_value( "regenerate_cache", "false" );

  std::string base_type =
    config->get_value< std::string >( trainer_root + ":type", "" );

  if( base_type.empty() )
  {
    return;
  }

  std::string base = trainer_root + ":" + base_type;
  std::string trainer_type = base_type;
  std::string trainer_prefix = base;

  if( base_type == "ocv_windowed" || base_type == "windowed" )
  {
    config->set_value( base + ":reuse_cache", "true" );

    trainer_type =
      config->get_value< std::string >( base + ":trainer:type", "" );

    if( trainer_type.empty() )
    {
      return;
    }

    trainer_prefix = base + ":trainer:" + trainer_type;
  }

  std::string train_dir =
    config->get_value< std::string >( trainer_prefix + ":train_directory",
      config->get_value< std::string >( base + ":train_directory",
        "deep_training" ) );

  if( !does_folder_exist( train_dir ) )
  {
    std::cout << "Continue: no prior train directory " << train_dir
              << ", starting fresh" << std::endl;
    return;
  }

  if( trainer_type == "rf_detr" )
  {
    std::string ckpt = append_path(
      append_path( train_dir, "rf_detr_output" ), "last.ckpt" );

    if( does_file_exist( ckpt ) )
    {
      config->set_value( trainer_prefix + ":resume", "true" );
      config->set_value( trainer_prefix + ":seed_model", ckpt );
      std::cout << "Continue: resuming from " << ckpt << std::endl;
    }
    else
    {
      std::cout << "Continue: no checkpoint at " << ckpt
                << ", reusing caches only" << std::endl;
    }
  }
  else if( trainer_type == "ultralytics" )
  {
    if( does_folder_exist( append_path( train_dir, "yolo_runs" ) ) )
    {
      config->set_value( trainer_prefix + ":resume", "true" );
      std::cout << "Continue: resuming last ultralytics checkpoint in "
                << train_dir << "/yolo_runs" << std::endl;
    }
  }
  else if( trainer_type == "detectron2" )
  {
    config->set_value( trainer_prefix + ":no_format", "true" );
    config->set_value( trainer_prefix + ":resume", "true" );
    std::cout << "Continue: resuming detectron2 run in "
              << train_dir << std::endl;
  }
  else if( trainer_type == "netharn" ||
           trainer_type == "mit_yolo" ||
           trainer_type == "litdet" )
  {
    // Reuses the trainer's formatted dataset; netharn additionally
    // auto-resumes from the checkpoints in its run directory.
    config->set_value( trainer_prefix + ":no_format", "true" );
    std::cout << "Continue: reusing formatted " << trainer_type
              << " dataset in " << train_dir << std::endl;
  }
}

// =======================================================================================
// True if a token is the value of the option preceding it rather than the next
// option. Used for flags that may be given without a value.
static bool is_option_value( const std::string& token )
{
  return ( !token.empty() && token[0] != '-' );
}

static bool ends_with( const std::string& str, const std::string& suffix )
{
  return str.size() >= suffix.size() &&
    str.compare( str.size() - suffix.size(), suffix.size(), suffix ) == 0;
}

// =======================================================================================
// Context gathering for LLM-assisted training

// Newline-separated list of all trainable detector types in this install
static std::string gather_trainable_types()
{
  std::string output;

  auto fact_list =
    kv::plugin_manager::instance().get_factories( "train_detector" );

  for( auto fact : fact_list )
  {
    std::string name;

    if( fact->get_attribute( kv::plugin_factory::PLUGIN_NAME, name ) )
    {
      output += name + "\n";
    }
  }

  return output;
}

static std::vector< std::string > packaged_config_dirs()
{
  std::vector< std::string > search_dirs;

  const char* viame_install = std::getenv( "VIAME_INSTALL" );

  if( viame_install )
  {
    search_dirs.push_back(
      append_path( std::string( viame_install ), "configs/pipelines" ) );
  }

  search_dirs.push_back(
    append_path( kv::get_executable_path(), "../configs/pipelines" ) );

  return search_dirs;
}

static const std::string default_train_config = "train_detector_default.conf";

// Full path of a config or pipeline packaged under configs/pipelines, or
// empty if no such file is installed
static std::string find_packaged_config( const std::string& name )
{
  for( const auto& dir : packaged_config_dirs() )
  {
    const std::string candidate = append_path( dir, name );

    if( does_file_exist( candidate ) )
    {
      return candidate;
    }
  }

  return "";
}

// Full path of the packaged default training config, or empty if none is
// installed
static std::string find_default_train_config()
{
  return find_packaged_config( default_train_config );
}

// Newline-separated list of packaged train_*.conf files, as full paths so any
// suggestion made against this list can be used directly
static std::string gather_available_train_configs()
{
  for( const auto& dir : packaged_config_dirs() )
  {
    if( !does_folder_exist( dir ) )
    {
      continue;
    }

    std::vector< std::string > files;
    list_files_in_folder( dir, files, false, { ".conf" } );
    std::sort( files.begin(), files.end() );

    std::string output;

    for( const auto& file : files )
    {
      if( get_filename_no_path( file ).rfind( "train_", 0 ) == 0 )
      {
        output += file + "\n";
      }
    }

    if( !output.empty() )
    {
      return output;
    }
  }

  return "";
}

// Dump the effective configuration as key=value lines, which are the exact keys
// the model is allowed to suggest over-rides for
static std::string gather_config_text( kv::config_block_sptr config )
{
  const std::size_t max_length = 48000;

  std::ostringstream output;

  for( const auto& key : config->available_values() )
  {
    output << key << "="
           << config->get_value< std::string >( key, "" ) << std::endl;
  }

  std::string result = output.str();

  if( result.size() > max_length )
  {
    result.resize( max_length );
    result += "\n... (configuration truncated)\n";
  }

  return result;
}

// =======================================================================================
// Copy of everything this process (and its children) write to stdout/stderr
// into a log file, so `viame monitor` can follow a run that was started from a
// terminal. Both file descriptors are pointed at a pipe drained by a thread
// which forwards the bytes to the original console and the log.
class output_tee
{
public:
  explicit output_tee( const std::string& log_path )
  {
    log_.open( log_path, std::ios::out | std::ios::trunc | std::ios::binary );

    if( !log_ )
    {
      return;
    }

    int fds[2];

#ifdef _WIN32
    if( _pipe( fds, 65536, _O_BINARY ) != 0 )
    {
      return;
    }
#else
    if( ::pipe( fds ) != 0 )
    {
      return;
    }
    ::fcntl( fds[0], F_SETFD, FD_CLOEXEC );
#endif

    std::fflush( stdout );
    std::fflush( stderr );
    std::cout.flush();
    std::cerr.flush();

    saved_stdout_ = tee_dup( 1 );
    saved_stderr_ = tee_dup( 2 );
    read_fd_ = fds[0];

    // The pump writes to the saved console descriptors; keep them out of
    // child processes so a lingering child cannot hold the console open.
#ifndef _WIN32
    ::fcntl( saved_stdout_, F_SETFD, FD_CLOEXEC );
    ::fcntl( saved_stderr_, F_SETFD, FD_CLOEXEC );
#endif

    pump_ = std::thread( [this]{ pump(); } );

    tee_dup2( fds[1], 1 );
    tee_dup2( fds[1], 2 );
    tee_close( fds[1] );

    // stdout is now a pipe, which would otherwise switch it to full buffering
#ifdef _WIN32
    std::setvbuf( stdout, nullptr, _IONBF, 0 );
#else
    std::setvbuf( stdout, nullptr, _IOLBF, 0 );
#endif

    active_ = true;
  }

  ~output_tee()
  {
    if( !active_ )
    {
      return;
    }

    std::fflush( stdout );
    std::fflush( stderr );
    std::cout.flush();
    std::cerr.flush();

    // Restoring the console closes our copies of the pipe's write end, so the
    // pump sees end-of-file once every child that inherited it has exited.
    tee_dup2( saved_stdout_, 1 );
    tee_dup2( saved_stderr_, 2 );
    pump_.join();

    tee_close( saved_stdout_ );
    tee_close( saved_stderr_ );
    tee_close( read_fd_ );
    log_.close();
  }

  bool active() const { return active_; }

private:
  void pump()
  {
    char buffer[ 4096 ];

    for(;;)
    {
      const int count = tee_read( read_fd_, buffer, sizeof( buffer ) );

      if( count <= 0 )
      {
        break;
      }

      tee_write( saved_stdout_, buffer, count );
      log_.write( buffer, count );
      log_.flush();
    }
  }

#ifdef _WIN32
  static int tee_dup( int fd ) { return _dup( fd ); }
  static int tee_dup2( int fd, int to ) { return _dup2( fd, to ); }
  static int tee_close( int fd ) { return _close( fd ); }
  static int tee_read( int fd, char* buf, size_t n )
    { return _read( fd, buf, static_cast< unsigned >( n ) ); }
  static void tee_write( int fd, const char* buf, int n )
    { _write( fd, buf, static_cast< unsigned >( n ) ); }
#else
  static int tee_dup( int fd ) { return ::dup( fd ); }
  static int tee_dup2( int fd, int to ) { return ::dup2( fd, to ); }
  static int tee_close( int fd ) { return ::close( fd ); }
  static int tee_read( int fd, char* buf, size_t n )
    { return static_cast< int >( ::read( fd, buf, n ) ); }
  static void tee_write( int fd, const char* buf, int n )
  {
    int written = 0;
    while( written < n )
    {
      const ssize_t r = ::write( fd, buf + written, n - written );
      if( r <= 0 ) { break; }
      written += static_cast< int >( r );
    }
  }
#endif

  std::ofstream log_;
  std::thread pump_;
  int saved_stdout_ = -1;
  int saved_stderr_ = -1;
  int read_fd_ = -1;
  bool active_ = false;
};

// Tee active for the current run, when --monitor-email is in use
static std::unique_ptr< output_tee > s_monitor_tee;

// Line the monitor looks for to know a run finished (its default done pattern)
static const std::string monitor_done_prefix = "TRAIN DONE (exit ";

// =======================================================================================
// Keep the previous log of a re-run (e.g. --continue) rather than overwriting it
static void rotate_log( const std::string& log_path )
{
  if( viame::file_is_regular( log_path ) )
  {
    const std::string previous = log_path + ".old";
    viame::remove_file( previous );
    std::rename( log_path.c_str(), previous.c_str() );
  }
}

// =======================================================================================
// Start a detached `viame monitor` following this process and the given log.
static bool launch_training_monitor( const std::string& output_dir,
                                     const std::string& log_path,
                                     const std::string& email,
                                     const std::string& smtp_server,
                                     const std::string& smtp_user,
                                     const std::string& poll_seconds,
                                     const std::string& name )
{
  const std::string script = find_tool_script( "monitor.py" );

  if( script.empty() )
  {
    std::cerr << "Unable to locate monitor.py; --monitor-email requires an "
              << "installed VIAME tree" << std::endl;
    return false;
  }

#ifdef _WIN32
  const int pid = _getpid();
#else
  const int pid = static_cast< int >( ::getpid() );
#endif

  std::vector< std::string > args =
    { "start", "-o", output_dir, "-l", log_path,
      "--pid", std::to_string( pid ), "--email", email,
      "--poll-seconds", poll_seconds };

  if( !smtp_server.empty() )
  {
    args.push_back( "--smtp-server" );
    args.push_back( smtp_server );
  }
  if( !smtp_user.empty() )
  {
    args.push_back( "--smtp-user" );
    args.push_back( smtp_user );
  }
  if( !name.empty() )
  {
    args.push_back( "--name" );
    args.push_back( name );
  }

  if( run_tool_script( script, args ) != EXIT_SUCCESS )
  {
    std::cerr << "Failed to start the training monitor" << std::endl;
    return false;
  }

  return true;
}

// Rebuild the argument list used to relaunch this tool as a monitored training
// child. All model selection, settings file and LLM options are stripped, since
// the supervisor supplies its own; queries are disabled so the child never
// blocks on stdin during an unattended restart.
static std::vector< std::string > build_child_train_args(
    const std::string& applet_name,
    const std::vector< std::string >& applet_args )
{
  static const std::set< std::string > dropped_long_options =
    { "config", "detector", "settings-file", "llm-assist", "llm-poll",
      "llm-max-restarts", "llm-model", "llm-cmd", "monitor-email",
      "monitor-smtp", "monitor-smtp-user", "monitor-poll" };

  const auto is_positional_config = []( const std::string& arg )
  {
    return !arg.empty() && arg[0] != '-' &&
      arg.find( '=' ) == std::string::npos && ends_with( arg, ".conf" );
  };

  std::vector< std::string > output;
  output.push_back( applet_name );

  bool has_no_query = false;

  // Index 0 is the program name placeholder inserted by the tool runner
  for( std::size_t i = 1; i < applet_args.size(); ++i )
  {
    const std::string& arg = applet_args[i];

    if( arg.rfind( "--", 0 ) == 0 )
    {
      std::string name = arg.substr( 2 );
      std::size_t equals = name.find( '=' );
      bool value_attached = ( equals != std::string::npos );

      if( value_attached )
      {
        name = name.substr( 0, equals );
      }

      if( dropped_long_options.count( name ) )
      {
        // --llm-assist is the only one of these that may appear with no value;
        // the rest always take the following token as theirs
        const bool takes_next_token =
          ( name != "llm-assist" ) ||
          ( i + 1 < applet_args.size() && is_option_value( applet_args[i + 1] ) );

        if( !value_attached && takes_next_token )
        {
          ++i; // skip the separate value token
        }
        continue;
      }

      if( name == "no-query" )
      {
        has_no_query = true;
      }
    }
    else if( arg.size() >= 2 && arg[0] == '-' )
    {
      if( arg[1] == 'c' || arg[1] == 'd' )
      {
        if( arg.size() == 2 )
        {
          ++i; // skip the separate value token
        }
        continue;
      }
    }
    else if( is_positional_config( arg ) )
    {
      continue;
    }

    output.push_back( arg );
  }

  if( !has_no_query )
  {
    output.push_back( "--no-query" );
  }

  return output;
}

// =======================================================================================
// Look up the config keys a detector declares, without constructing it.
//
// Instantiating instead would run the detector's set_configuration, which for
// the GPU detectors builds a CUDA context and loads a full set of weights just
// to read back key names -- and tearing that down inside the embedded
// interpreter at the end of a training run aborts the process.
//
// Returns nullptr when the keys cannot be determined, which includes every
// python implementation: those register a no-op get_default_config, so an empty
// block means "unknown", not "no valid keys".
static kv::config_block_sptr try_get_detector_config(
    const std::string& algo_type )
{
  if( algo_type.empty() )
  {
    return nullptr;
  }

  try
  {
    kv::implementation_factory_by_name< kv::algo::image_object_detector > factory;
    kv::plugin_factory_handle_t fact = factory.find_factory( algo_type );

    kv::config_block_sptr config = kv::config_block::empty_config();
    fact->get_default_config( *config );

    if( !config->available_values().empty() )
    {
      return config;
    }
  }
  catch( ... )
  {
  }

  return nullptr;
}

// =======================================================================================
// Validate that trainer output keys match the inference algorithm's config.
// Returns true if all keys are valid, false otherwise.
static bool validate_trainer_output_keys(
    const std::map< std::string, std::string >& output_map,
    const std::string& algorithm_type,
    bool is_detector )
{
  if( output_map.empty() || algorithm_type.empty() )
  {
    return true;
  }

  if( !is_detector )
  {
    // For trackers, validation is less strict since tracker configs vary more
    return true;
  }

  // Check for nested detector type (e.g., "ocv_windowed:detector:type" = "netharn")
  std::string nested_type;
  std::string nested_type_key = algorithm_type + ":detector:type";
  auto nested_it = output_map.find( nested_type_key );
  if( nested_it != output_map.end() && !nested_it->second.empty() )
  {
    nested_type = nested_it->second;
  }

  // Get the outer algorithm's config (e.g., ocv_windowed)
  kv::config_block_sptr outer_config = try_get_detector_config( algorithm_type );

  // Get nested algorithm's config if available
  kv::config_block_sptr nested_config = try_get_detector_config( nested_type );

  // If neither config could be obtained, skip validation silently. This is
  // expected for the python detectors, which declare no keys to the factory.
  if( !outer_config && !nested_config )
  {
    return true;
  }

  // Validate keys against appropriate configs
  bool all_valid = true;
  std::string outer_prefix = algorithm_type + ":";
  std::string nested_prefix = outer_prefix + "detector:";

  for( const auto& pair : output_map )
  {
    const std::string& key = pair.first;
    const std::string& value = pair.second;

    // Skip file copies and special keys
    if( !value.empty() && ( does_file_exist( value ) || does_folder_exist( value ) ) )
    {
      continue;
    }
    if( key == "eval" || key == "type" || key == "eval_folder" ||
        key == "tracker_pipeline_template" || key == nested_type_key )
    {
      continue;
    }

    // Determine which config to validate against based on key prefix
    if( key.find( nested_prefix ) == 0 )
    {
      // Key like "ocv_windowed:detector:netharn:deployed" - validate against nested config
      std::string after_prefix = key.substr( nested_prefix.size() );
      std::string expected_start = nested_type + ":";

      if( nested_type.empty() ||
          after_prefix.size() <= expected_start.size() ||
          after_prefix.substr( 0, expected_start.size() ) != expected_start )
      {
        continue;
      }

      if( nested_config )
      {
        std::string nested_key = after_prefix.substr( expected_start.size() );

        if( !nested_config->has_value( nested_key ) )
        {
          std::cerr << "Warning: Invalid nested key '" << key << "' for algorithm '"
                    << nested_type << "'" << std::endl;
          all_valid = false;
        }
      }
      // else: nested detector declares no keys through its factory, skip it
    }
    else if( key.find( outer_prefix ) == 0 && outer_config )
    {
      // Key like "ocv_windowed:mode" - validate against outer config
      std::string outer_key = key.substr( outer_prefix.size() );

      if( !outer_config->has_value( outer_key ) )
      {
        std::cerr << "Warning: Invalid key '" << key << "' for algorithm '"
                  << algorithm_type << "'" << std::endl;
        all_valid = false;
      }
    }
    // Keys without prefix are silently skipped (they may be template-only keys)
  }

  return all_valid;
}

// =======================================================================================
// Process the output map returned by a trainer's update_model() method.
// - If the value is an existing file path, it's a file copy (key=output filename)
// - Otherwise, it's a template replacement (key becomes [-KEY-] in template)
static void process_trainer_output(
    const std::map< std::string, std::string >& output_map,
    const std::string& output_directory,
    const std::string& pipeline_template,
    const std::string& output_pipeline_name,
    const std::string& algorithm_type = "",
    bool is_detector = true,
    bool fill_into_existing_pipeline = false,
    const std::string& secondary_template = "",
    const std::string& secondary_pipeline_name = "" )
{
  if( output_map.empty() )
  {
    return;
  }

  // Validate output keys against the inference algorithm's config. A mismatch
  // only means the generated pipeline carries a key the detector ignores, so it
  // is reported and the model is still written out -- discarding a finished
  // training run over it would be far worse than the bad key.
  if( !algorithm_type.empty() )
  {
    if( !validate_trainer_output_keys( output_map, algorithm_type, is_detector ) )
    {
      std::cerr << "Warning: trainer output contains keys not declared by "
                << "algorithm '" << algorithm_type << "'" << std::endl;
    }
  }

  // Separate template replacements from file copies based on whether value is a file
  std::map< std::string, std::string > template_replacements;
  std::map< std::string, std::string > file_copies;
  std::string eval_folder;  // Optional evaluation folder to copy
  std::string branch_tracker_template;  // Trainer's own tracker template, if any

  for( const auto& pair : output_map )
  {
    const std::string& key = pair.first;
    const std::string& value = pair.second;

    // Special key for evaluation folder
    if( key == "eval_folder" && !value.empty() && does_folder_exist( value ) )
    {
      eval_folder = value;
      continue;
    }

    // Consumed here, not copied through like the other keys
    if( key == "tracker_pipeline_template" && !value.empty() )
    {
      branch_tracker_template = value;
      continue;
    }

    // If value is an existing file, treat as file copy
    if( !value.empty() && does_file_exist( value ) )
    {
      file_copies[ key ] = value;
    }
    else
    {
      // Strip group prefix (everything up to and including the last ':')
      // so that "netharn:deployed" becomes "deployed", producing [-DEPLOYED-]
      std::string param_name = key;
      std::size_t last_colon = key.rfind( ':' );
      if( last_colon != std::string::npos )
      {
        param_name = key.substr( last_colon + 1 );
      }

      // Build template key: convert lowercase param to [-PARAM-] format
      std::string template_key = "[-";
      for( char c : param_name )
      {
        if( c == '_' )
        {
          template_key += '-';
        }
        else
        {
          template_key += std::toupper( static_cast< unsigned char >( c ) );
        }
      }
      template_key += "-]";
      template_replacements[ template_key ] = value;
    }
  }

  const std::string output_pipeline = output_directory.empty() ?
    output_pipeline_name : append_path( output_directory, output_pipeline_name );

  // A tracker continues the pipeline the detector pass wrote, not the template
  const std::string source_template =
    ( fill_into_existing_pipeline && does_file_exist( output_pipeline ) ) ? output_pipeline : pipeline_template;

  // Each trainer fills only its own slot, so a shared template never gets
  // a tracker substituted in as the detector or vice versa.
  const std::string impl_marker =
    is_detector ? "[-DETECTOR-IMPL-]" : "[-TRACKER-IMPL-]";
  const std::string impl = is_detector
    ? generate_detector_impl_replacement( output_map, source_template )
    : generate_tracker_impl_replacement( output_map, source_template );

  if( !impl.empty() )
  {
    template_replacements[ impl_marker ] = impl;
  }

  // Create output directory if needed
  if( !output_directory.empty() )
  {
    create_folder( output_directory );
  }

  // Copy model files to output directory
  std::cout << std::endl;

  for( const auto& pair : file_copies )
  {
    const std::string& dest_filename = pair.first;
    const std::string& source_path = pair.second;

    std::string dest_path = output_directory.empty() ?
      dest_filename : append_path( output_directory, dest_filename );

    if( copy_file( source_path, dest_path ) )
    {
      std::cout << "Copied model file: " << dest_filename << std::endl;
    }
    else
    {
      std::cerr << "Warning: failed to copy " << source_path
                << " to " << dest_path << std::endl;
    }
  }

  // Copy evaluation folder if specified
  if( !eval_folder.empty() )
  {
    std::string eval_dest = output_directory.empty() ?
      "model_evaluation" : append_path( output_directory, "model_evaluation" );

    if( copy_folder( eval_folder, eval_dest ) )
    {
      std::cout << "Copied evaluation results to: " << eval_dest << std::endl;
    }
    else
    {
      std::cerr << "Warning: failed to copy evaluation folder" << std::endl;
    }
  }

  // Generate pipeline from template if configured
  if( !pipeline_template.empty() && does_file_exist( pipeline_template ) )
  {
    if( replace_keywords_in_template_file(
          source_template, output_pipeline, template_replacements ) )
    {
      std::cout << "Generated pipeline: " << output_pipeline << std::endl;
    }
    else
    {
      std::cerr << "Warning: failed to generate pipeline from template" << std::endl;
    }

    // A multi-process detector needs a tracker template built around its chain
    const std::string tracker_template = branch_tracker_template.empty() ?
      secondary_template : branch_tracker_template;

    // Pre-render the pipeline a later training stage will finish
    if( !tracker_template.empty() && does_file_exist( tracker_template ) &&
        !secondary_pipeline_name.empty() )
    {
      std::string secondary_pipeline = output_directory.empty() ?
        secondary_pipeline_name :
        append_path( output_directory, secondary_pipeline_name );

      if( replace_keywords_in_template_file(
            tracker_template, secondary_pipeline, template_replacements ) )
      {
        std::cout << "Generated pipeline: " << secondary_pipeline << std::endl;
      }
      else
      {
        std::cerr << "Warning: failed to generate tracker pipeline from template"
                  << std::endl;
      }
    }
  }

  std::cout << std::endl;
}

// =======================================================================================
// Fold everything the generated pipelines read from the install into the
// output directory (see bundle_pipeline_dependencies), so the trained model
// keeps working when the install's copies change or go away.
static void bundle_output_pipelines( const std::string& output_directory )
{
  const char* install = std::getenv( "VIAME_INSTALL" );

  if( !install || !*install )
  {
    std::cerr << "Warning: VIAME_INSTALL is not set, so the trained model's "
              << "pipelines still read their dependencies from the install"
              << std::endl;
    return;
  }

  const std::string folder = output_directory.empty() ? "." : output_directory;
  std::vector< std::string > pipes;

  std::error_code ec;

  for( filesystem::directory_iterator it( folder, ec ), end; !ec && it != end;
       it.increment( ec ) )
  {
    if( filesystem::is_regular_file( it->path() ) &&
        it->path().extension() == ".pipe" )
    {
      pipes.push_back( it->path().string() );
    }
  }

  for( const auto& pipe : pipes )
  {
    std::vector< std::string > warnings;

    if( viame::bundle_pipeline_dependencies( pipe, install, warnings ) )
    {
      std::cout << "Bundled the install files " << pipe << " uses into "
                << folder << std::endl;
    }
    else
    {
      std::cerr << "Warning: could not bundle the dependencies of " << pipe
                << std::endl;
    }

    for( const auto& warning : warnings )
    {
      std::cerr << "Warning: " << pipe << ": " << warning << std::endl;
    }
  }
}

// =======================================================================================
train_applet
::train_applet()
{
}


// =======================================================================================
namespace {

// Runs an applet of this executable in-process, the way `viame <name>` would.
int
run_applet( const std::string& name, std::vector< std::string > args )
{
  using applet_factory =
    viame::implementation_factory_by_name< viame::tools::kwiver_applet >;

  applet_factory app_fact;
  viame::tools::kwiver_applet_sptr applet(
    app_fact.create( name, viame::config_block::empty_config() ) );

  viame::tools::applet_context context;
  context.m_applet_name = name;
  context.m_argv = args;
  context.m_wtb.set_indent_string( "      " );

  applet->initialize( &context );
  applet->add_command_options();

  std::vector< char* > argv( args.size() + 1, nullptr );

  for( size_t i = 0; i < args.size(); ++i )
  {
    argv[i] = &args[i][0];
  }

  int argc = static_cast< int >( args.size() );
  char** argv_ptr = argv.data();

  cxxopts::ParseResult result = applet->m_cmd_options->parse( argc, argv_ptr );
  context.m_result = &result;

  return applet->run();
}

// The name tracker trainers look a sequence's detections up by: the data
// item's file or folder name without its extension, as read back from the
// sequence manifest (training_data.read_sequence_manifest).
std::string
tracker_sequence_name( std::string item )
{
  while( item.size() > 1 && ( item.back() == '/' || item.back() == '\\' ) )
  {
    item.pop_back();
  }

  return filesystem::path( get_filename_no_path( item ) ).stem().string();
}

// Run a detection pipeline over the frames of each training sequence and write
// one viame_csv per sequence into output_dir, named for tracker_sequence_name
// and numbered by each frame's position in its sequence, which is how the
// tracker trainers read computed_detections. One pipeline run covers every
// sequence so the model loads once. Returns the number of sequence files
// written, or -1 when the pipeline could not be run.
int
write_tracker_detections(
  const std::string& pipeline,
  const std::vector< std::string >& data_items,
  const std::vector< const sequence_frames* >& splits,
  const std::string& output_dir,
  double frame_rate )
{
  if( !create_folder( output_dir ) )
  {
    std::cerr << "Unable to create " << output_dir << std::endl;
    return -1;
  }

  // Global frame index -> ( sequence name, position within the sequence ).
  // An item in more than one split keeps the first split's frames, which is
  // the training split, the one whose manifest the trainers read.
  std::vector< std::pair< std::string, size_t > > owners;
  std::set< std::string > names;
  std::set< size_t > claimed_items;
  const std::string list_file = append_path( output_dir, "frames.txt" );
  std::ofstream list( list_file );

  for( const sequence_frames* split : splits )
  {
    for( size_t item = 0; item < data_items.size() && item < split->count.size(); ++item )
    {
      if( split->count[item] == 0 || claimed_items.count( item ) )
      {
        continue;
      }
      claimed_items.insert( item );

      const std::string name = tracker_sequence_name( data_items[item] );

      if( !names.insert( name ).second )
      {
        std::cout << "Warning: more than one sequence is named " << name
                  << "; the tracker trainers cannot tell their detections "
                  << "apart, so only the first is used" << std::endl;
        continue;
      }

      for( size_t i = 0; i < split->count[item]; ++i )
      {
        list << split->images[ split->first[item] + i ] << std::endl;
        owners.emplace_back( name, i );
      }
    }
  }
  list.close();

  if( owners.empty() )
  {
    return 0;
  }

  const std::string combined = append_path( output_dir, "all_detections.csv" );

  std::string cmd = "viame";

#ifdef WIN32
  cmd = cmd + ".exe";
#endif

  cmd = cmd + " runner " + add_quotes( pipeline ) + " ";
  cmd = cmd + "-s input:video_filename=" + add_quotes( list_file ) + " ";
  cmd = cmd + "-s input:video_reader:type=image_list ";
  cmd = cmd + "-s downsampler:target_frame_rate=-1 ";
  if( frame_rate > 0.0 )
  {
    // The list carries no rate of its own; time-based filters need one.
    cmd = cmd + "-s input:frame_time=" + std::to_string( 1.0 / frame_rate ) + " ";
  }
  cmd = cmd + "-s detector_writer:file_name=" + add_quotes( combined );

  std::cout << "Running " << pipeline << " over " << owners.size()
            << " training frame(s) in " << names.size()
            << " sequence(s) for tracker training" << std::endl;

  if( std::system( cmd.c_str() ) != 0 || !does_file_exist( combined ) )
  {
    std::cerr << "The detection pipeline failed or wrote nothing" << std::endl;
    return -1;
  }

  // Split the combined output by sequence, renumbering frames and ids
  std::map< std::string, std::unique_ptr< std::ofstream > > outputs;
  std::map< std::string, size_t > next_id;

  for( const auto& name : names )
  {
    outputs[ name ].reset(
      new std::ofstream( append_path( output_dir, name + ".csv" ) ) );
  }

  std::ifstream input( combined );
  std::string line;

  while( std::getline( input, line ) )
  {
    if( line.empty() || line[0] == '#' )
    {
      continue;
    }

    const size_t c1 = line.find( ',' );
    const size_t c2 = ( c1 == std::string::npos ? c1 : line.find( ',', c1 + 1 ) );
    const size_t c3 = ( c2 == std::string::npos ? c2 : line.find( ',', c2 + 1 ) );

    if( c3 == std::string::npos )
    {
      continue;
    }

    size_t frame = 0;

    try
    {
      frame = std::stoul( line.substr( c2 + 1, c3 - c2 - 1 ) );
    }
    catch( const std::exception& )
    {
      continue;
    }

    if( frame >= owners.size() )
    {
      continue;
    }

    const auto& owner = owners[ frame ];
    *outputs[ owner.first ] << next_id[ owner.first ]++ << ","
                            << line.substr( c1 + 1, c2 - c1 ) << owner.second
                            << line.substr( c3 ) << std::endl;
  }

  return static_cast< int >( names.size() );
}

struct split_evaluation_inputs
{
  std::string split;                 // "validation" or "test"
  std::vector< std::string > data;   // Folders, image lists, images, or videos
  std::vector< std::string > truth;  // Parallel to data when not auto-detected
  std::string pipeline;              // Trained detector pipeline to run
  std::string output_directory;      // Holds model_evaluation/<split>
  std::string labels_file;           // Class synonyms handed to the scorer
  double default_frame_rate = 0.0;   // Video rate when the truth carries none
  unsigned frame_count = 0;          // Frames drawn with truth and computed boxes
  std::vector< std::string > image_exts;
  std::vector< std::string > video_exts;
  std::vector< std::string > groundtruth_exts;
};

// One scored item and where its frames come from, for drawing
struct evaluated_item
{
  std::string stem;
  std::vector< std::string > images; // Frame id indexes this when non-empty
  std::string video;
  double frame_rate = 0.0;
};

#ifdef VIAME_TOOLS_HAVE_IMAGE_PROCESSING
struct drawn_box
{
  kv::bounding_box_d box;
  std::string label;
  double score = -1.0;
};

// Boxes per frame id from a viame_csv file, labeled with each row's top class
std::map< int, std::vector< drawn_box > >
read_csv_boxes( const std::string& file )
{
  std::map< int, std::vector< drawn_box > > boxes;
  std::ifstream input( file );
  std::string line;

  while( std::getline( input, line ) )
  {
    if( line.empty() || line[0] == '#' )
    {
      continue;
    }

    std::vector< std::string > cols;
    std::stringstream row( line );
    std::string col;

    while( std::getline( row, col, ',' ) )
    {
      cols.push_back( col );
    }

    if( cols.size() < 7 )
    {
      continue;
    }

    try
    {
      drawn_box b;
      const double x1 = std::stod( cols[3] ), y1 = std::stod( cols[4] );
      b.box = kv::bounding_box_d( x1, y1, std::stod( cols[5] ), std::stod( cols[6] ) );

      for( size_t i = 9; i + 1 < cols.size() && cols[i].rfind( "(", 0 ) != 0; i += 2 )
      {
        const double score = std::stod( cols[i + 1] );

        if( score > b.score )
        {
          b.label = cols[i];
          b.score = score;
        }
      }
      boxes[ std::stoi( cols[2] ) ].push_back( b );
    }
    catch( const std::exception& )
    {
      continue;
    }
  }
  return boxes;
}

kv::image_of< uint8_t >
load_evaluation_frame( const evaluated_item& item, int frame,
                       kv::algo::video_input_sptr& video,
                       kv::algo::image_io_sptr const& reader )
{
  kv::image_container_sptr container;
  if( !item.images.empty() )
  {
    if( frame < 0 || frame >= static_cast< int >( item.images.size() ) )
    {
      return {};
    }
    container = reader->load( item.images[frame] );
  }
  else
  {
    if( !video )
    {
      video = kv::create_algorithm< kv::algo::video_input >( "ffmpeg" );
      video->open( item.video );
    }
    if( item.frame_rate <= 0.0 || !video->seek_time(
          static_cast< kv::time_usec_t >( 1000000.0 * frame / item.frame_rate ) ) )
    {
      return {};
    }
    container = video->frame_image();
  }
  if( !container )
  {
    return {};
  }
  const kv::image_of< uint8_t > source( container->get_image() );
  // Work on an RGB copy: readers may expose borrowed video buffers or grey images.
  kv::image_of< uint8_t > image( source.width(), source.height(), 3 );
  for( size_t y = 0; y < source.height(); ++y )
    for( size_t x = 0; x < source.width(); ++x )
      for( size_t c = 0; c < 3; ++c )
        image( x, y, c ) = source( x, y, source.depth() < 3 ? 0 : c );
  return image;
}

void
draw_boxes( kv::image_of< uint8_t >& image, const std::vector< drawn_box >& boxes,
            const image_kernels::colour& color, bool label_above )
{
  for( const auto& b : boxes )
  {
    image_kernels::rect bounds{ static_cast< long >( b.box.min_x() ),
      static_cast< long >( b.box.min_y() ), static_cast< long >( b.box.max_x() ),
      static_cast< long >( b.box.max_y() ) };
    image_kernels::draw_rect( image, bounds, color, 2 );

    std::string text = b.label;
    if( b.score >= 0.0 )
    {
      char score[16];
      std::snprintf( score, sizeof( score ), " %.2f", b.score );
      text += score;
    }

    if( !text.empty() )
    {
      image_kernels::draw_text( image, text,
        static_cast< long >( b.box.min_x() ),
        static_cast< long >( label_above ? b.box.min_y() - 11 : b.box.max_y() + 7 ),
        color );
    }
  }
}

// Draws truth (green) and computed (red) boxes on a random sample of the
// frames that have either, so results can be judged at a glance
void
draw_evaluation_frames( const std::vector< evaluated_item >& items,
                        const std::string& computed_dir,
                        const std::string& truth_dir,
                        const std::string& frames_dir,
                        unsigned frame_count )
{
  std::vector< std::map< int, std::vector< drawn_box > > > truth, computed;
  std::vector< std::pair< size_t, int > > candidates;

  for( size_t i = 0; i < items.size(); ++i )
  {
    truth.push_back( read_csv_boxes( append_path( truth_dir, items[i].stem + ".csv" ) ) );
    computed.push_back( read_csv_boxes( append_path( computed_dir, items[i].stem + ".csv" ) ) );

    std::set< int > frames;
    for( const auto& f : truth.back() ) frames.insert( f.first );
    for( const auto& f : computed.back() ) frames.insert( f.first );
    for( int f : frames ) candidates.emplace_back( i, f );
  }

  // Seeded so a rerun draws the same frames
  std::mt19937 rng( 0 );
  std::shuffle( candidates.begin(), candidates.end(), rng );
  if( candidates.size() > frame_count )
  {
    candidates.resize( frame_count );
  }
  std::sort( candidates.begin(), candidates.end() );

  if( candidates.empty() || !create_folder( frames_dir ) )
  {
    return;
  }

  const image_kernels::colour truth_color{ 0, 200, 0 }, computed_color{ 255, 0, 0 };
  std::map< size_t, kv::algo::video_input_sptr > videos;
  auto reader = kv::create_algorithm< kv::algo::image_io >( "core" );
  auto config = reader->get_configuration();
  config->set_value( "force_byte", true );
  reader->set_configuration( config );
  unsigned drawn = 0;

  for( const auto& candidate : candidates )
  {
    const evaluated_item& item = items[ candidate.first ];
    const int frame = candidate.second;
    auto image = load_evaluation_frame( item, frame, videos[ candidate.first ], reader );

    if( image.width() == 0 || image.height() == 0 )
    {
      continue;
    }

    draw_boxes( image, truth[ candidate.first ][ frame ], truth_color, false );
    draw_boxes( image, computed[ candidate.first ][ frame ], computed_color, true );
    image_kernels::draw_text( image, "truth", 8, 8, truth_color, 2 );
    image_kernels::draw_text( image, "computed", 8, 30, computed_color, 2 );

    char name[32];
    std::snprintf( name, sizeof( name ), "_frame%06d.jpg", frame );

    reader->save( append_path( frames_dir, item.stem + name ),
                  std::make_shared< kv::simple_image_container >( image ) );
    ++drawn;
  }

  std::cout << "Drew " << drawn << " evaluation frame(s) in " << frames_dir << std::endl;
}
#endif

// Runs the trained detector over every item of one split, scores the results
// against their truth with the score applet, and draws a sample of frames.
// Never fatal: training already succeeded, so problems here are reported and
// the model is kept.
std::string
evaluate_split( const split_evaluation_inputs& in )
{
  std::cout << std::endl << "========================================" << std::endl;
  std::cout << "Evaluating on " << in.data.size() << " " << in.split << " item(s)" << std::endl;
  std::cout << "========================================" << std::endl;

  if( !does_file_exist( in.pipeline ) )
  {
    std::cout << "No runnable pipeline at " << in.pipeline
              << ", skipping " << in.split << " evaluation" << std::endl;
    return std::string();
  }

  const std::string results_dir = append_path(
    append_path( in.output_directory, "model_evaluation" ), in.split );
  const std::string computed_dir = append_path( results_dir, "computed" );
  const std::string truth_dir = append_path( results_dir, "truth" );

  if( !create_folder( computed_dir ) || !create_folder( truth_dir ) )
  {
    std::cout << "Unable to create " << results_dir << std::endl;
    return std::string();
  }

  std::set< std::string > used_stems;
  std::vector< evaluated_item > evaluated;

  for( size_t i = 0; i < in.data.size(); ++i )
  {
    const std::string& item = in.data[i];

    std::string stem = filesystem::path( get_filename_no_path( item ) ).stem().string();

    if( stem.empty() || used_stems.count( stem ) )
    {
      stem = stem + "_" + std::to_string( i );
    }
    used_stems.insert( stem );

    // Resolve the truth first: an item without usable truth cannot be scored.
    std::string truth = ( i < in.truth.size() ? in.truth[i] : std::string() );

    if( truth.empty() )
    {
      auto found = find_files_in_folder_or_alongside( item, in.groundtruth_exts );

      if( found.size() != 1 )
      {
        std::cout << "Skipping " << item << ": expected one truth file, found "
                  << found.size() << std::endl;
        continue;
      }
      truth = found[0];
    }

    if( !does_file_exist( truth ) || get_file_extension( truth ) != ".csv" )
    {
      std::cout << "Skipping " << item << ": truth must be an existing .csv, got "
                << truth << std::endl;
      continue;
    }

    // Work out how the pipeline reads this item and at what rate. Videos
    // follow the truth's rate so frame ids line up; image lists keep every
    // frame (downsampler off) but tell the reader their real rate.
    std::string video_filename, reader_type;
    double rate = 0.0;
    std::vector< std::string > images;

    if( ends_with_extension( item, in.video_exts ) )
    {
      video_filename = item;
      reader_type = "vidl_ffmpeg";
    }
    else if( does_folder_exist( item ) )
    {
      list_files_in_folder( item, images, false, in.image_exts );
      std::sort( images.begin(), images.end() );

      if( images.empty() )
      {
        std::vector< std::string > videos;
        list_files_in_folder( item, videos, false, in.video_exts );

        if( videos.size() == 1 )
        {
          video_filename = videos[0];
          reader_type = "vidl_ffmpeg";
        }
      }
    }
    else if( ends_with_extension( item, in.image_exts ) )
    {
      images.push_back( item );
    }
    else if( does_file_exist( item ) )
    {
      video_filename = item; // An image list
      reader_type = "image_list";
    }

    if( video_filename.empty() && !images.empty() )
    {
      video_filename = append_path( results_dir, stem + "_images.txt" );
      reader_type = "image_list";

      std::ofstream list_stream( video_filename );

      for( const auto& image : images )
      {
        list_stream << image << std::endl;
      }
    }

    if( video_filename.empty() )
    {
      std::cout << "Skipping " << item << ": no video or images found" << std::endl;
      continue;
    }

    const double truth_rate = get_file_frame_rate( truth );
    rate = ( truth_rate > 0 ? truth_rate : in.default_frame_rate );

    const std::string computed = append_path( computed_dir, stem + ".csv" );

    std::string cmd = "viame";

#ifdef WIN32
    cmd = cmd + ".exe";
#endif

    cmd = cmd + " runner " + add_quotes( in.pipeline ) + " ";
    cmd = cmd + "-s input:video_filename=" + add_quotes( video_filename ) + " ";
    cmd = cmd + "-s input:video_reader:type=" + reader_type + " ";

    if( reader_type == "vidl_ffmpeg" )
    {
      cmd = cmd + "-s downsampler:target_frame_rate=" + std::to_string( rate ) + " ";
    }
    else
    {
      cmd = cmd + "-s downsampler:target_frame_rate=-1 ";
      if( rate > 0.0 )
      {
        cmd = cmd + "-s input:frame_time=" + std::to_string( 1.0 / rate ) + " ";
      }
    }
    cmd = cmd + "-s detector_writer:file_name=" + add_quotes( computed );

    std::cout << "Running trained detector on " << item << std::endl;

    if( std::system( cmd.c_str() ) != 0 || !does_file_exist( computed ) )
    {
      std::cout << "Skipping " << item << ": the detector run produced no output"
                << std::endl;
      continue;
    }

    if( !copy_file( truth, append_path( truth_dir, stem + ".csv" ) ) )
    {
      std::cout << "Skipping " << item << ": unable to copy " << truth << std::endl;
      continue;
    }

    evaluated_item scored;
    scored.stem = stem;
    scored.images = images;

    if( scored.images.empty() && reader_type == "image_list" )
    {
      std::ifstream list( video_filename );
      std::string image;

      while( std::getline( list, image ) )
      {
        if( !image.empty() )
        {
          scored.images.push_back( image );
        }
      }
    }
    scored.video = ( reader_type == "vidl_ffmpeg" ? video_filename : std::string() );
    scored.frame_rate = rate;
    evaluated.push_back( scored );
  }

  if( evaluated.empty() )
  {
    std::cout << "No " << in.split << " item could be run, nothing to score" << std::endl;
    return std::string();
  }

  std::vector< std::string > args = {
    "score",
    "--computed", computed_dir,
    "--truth", truth_dir,
    "--per-class",
    "--output-metrics", append_path( results_dir, "metrics.json" ),
    "--output-summary", append_path( results_dir, "summary.txt" ),
    "--output-plots", results_dir };

  // The scorer takes "canonical: alias, alias" lines, not the training
  // labels format, so the hierarchy's synonyms are rewritten for it.
  if( !in.labels_file.empty() && does_file_exist( in.labels_file ) )
  {
    try
    {
      kv::category_hierarchy labels( in.labels_file );
      const std::string synonyms_file = append_path( results_dir, "label_synonyms.txt" );
      std::ofstream synonyms( synonyms_file );

      for( const auto& name : labels.all_class_names() )
      {
        synonyms << name << ":";
        std::string sep = " ";

        for( const auto& alias : labels.get_class_synonyms( name ) )
        {
          synonyms << sep << alias;
          sep = ", ";
        }
        synonyms << std::endl;
      }

      args.push_back( "--labels" );
      args.push_back( synonyms_file );
    }
    catch( const std::exception& e )
    {
      std::cout << "Scoring without label synonyms: " << e.what() << std::endl;
    }
  }

  int score_status = EXIT_FAILURE;

  try
  {
    score_status = run_applet( "score", args );
  }
  catch( const std::exception& e )
  {
    std::cout << "Scoring failed: " << e.what() << std::endl;
  }

  if( score_status != EXIT_SUCCESS )
  {
    std::cout << "Scoring the " << in.split << " set did not complete; detections are in "
              << computed_dir << std::endl;
    return std::string();
  }

  std::cout << "Metrics for the " << in.split << " set written to " << results_dir << std::endl;

#ifdef VIAME_TOOLS_HAVE_IMAGE_PROCESSING
  if( in.frame_count > 0 )
  {
    try
    {
      draw_evaluation_frames( evaluated, computed_dir, truth_dir,
                              append_path( results_dir, "frames" ), in.frame_count );
    }
    catch( const std::exception& e )
    {
      std::cout << "Drawing evaluation frames failed: " << e.what() << std::endl;
    }
  }
#endif

  return results_dir;
}

} // end anonymous namespace

// =======================================================================================
void
train_applet
::add_command_options()
{
  m_cmd_options->add_options()
    ( "h,help", "Display usage information",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "l,list", "Display list of all trainable algorithms",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "no-query", "Do not query the user for anything",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "no-adv-prints", "Do not print out any advanced chars",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "embedded-pipe", "Output embedded pipeline fragments for inclusion in "
      "other pipelines, rather than directly runnable ones",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "no-embedded-pipe", "Deprecated: runnable pipelines are now the default",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "gt-frames-only", "Use frames with annotations only",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "continue", "Continue a prior training run in the current directory: "
      "reuse the extracted-frame and chip caches and resume from the last "
      "checkpoint when the trainer supports it. A run that already finished "
      "its epoch schedule trains another full round of epochs",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "c,config", "Input configuration file(s) with parameters. Defaults to "
      "the installed " + default_train_config + " when neither this, "
      "--detector nor --tracker is given",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "i,input", "Input directory containing groundtruth, or a list of data "
      "folders or videos (as --input-list, with the labels file beside it)",
      ::cxxopts::value< std::string >()->default_value( "" ), "dir|list" )
    ( "positional", "Training data directory and .conf file, in either "
      "order, given without -i and -c",
      ::cxxopts::value< std::vector< std::string > >(), "input|config" )
    ( "input-list", "Input list with data for training",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "input-truth", "Input list containing training truth",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "validation-list", "Optional list of data held out of training for "
      "validation, in the same format as --input-list",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "validation-truth", "Truth for --validation-list, given the same way "
      "as --input-truth",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "test-list", "Optional list of test data excluded from training and "
      "validation; the trained detector is run on it and scored with the "
      "score tool into <output_directory>/model_evaluation/test",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "test-truth", "Truth for --test-list, given the same way as --input-truth",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "labels", "Input label file for train categories (.txt, .csv, or .json)",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "v,validation", "Optional validation input directory",
      ::cxxopts::value< std::string >()->default_value( "" ), "dir" )
    ( "d,detector", "Type of detector(s) to train if no config",
      ::cxxopts::value< std::string >()->default_value( "" ), "type" )
    ( "tracker", "Type of tracker(s) to train (optional)",
      ::cxxopts::value< std::string >()->default_value( "" ), "type" )
    ( "o,output-config", "Output a sample configuration to file",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "s,setting", "Over-ride some setting in the config, at any keypath "
      "depth (repeatable)",
      ::cxxopts::value< std::vector< std::string > >()->default_value( "" ),
      "key=value" )
    ( "settings-file", "File of key=value config over-rides, one per line",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "t,threshold", "Threshold override to apply over input",
      ::cxxopts::value< std::string >()->default_value( "" ), "value" )
    ( "p,pipeline", "Pipeline file",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "default-vfr", "Default video frame rate for extraction",
      ::cxxopts::value< std::string >()->default_value( "" ), "rate" )
    ( "max-frame-count", "Maximum frame count to use",
      ::cxxopts::value< std::string >()->default_value( "" ), "count" )
    ( "timeout", "Maximum time in seconds",
      ::cxxopts::value< std::string >()->default_value( "" ), "seconds" )
    ( "init-weights", "Optional input seed weights over-ride",
      ::cxxopts::value< std::string >()->default_value( "" ), "path" )
    ( "output-file", "Pack the whole output directory (pipelines, models, model "
      "card, evaluation) into this zip on success and remove the directory",
      ::cxxopts::value< std::string >()->default_value( "" ), "file" )
    ( "skip-packaging", "Leave the trained output as a folder instead of packing "
      "it into the output_file zip the config or --output-file requests",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "normalize-16bit", "Enable percentile normalization for 16-bit/float imagery",
      ::cxxopts::value< bool >()->default_value( "false" ) )
    ( "llm-assist", "Run training under claude supervision, which suggests config "
      "improvements up front then monitors and restarts the run as needed. Either "
      "\"off\" (the default), \"on\" (require claude, no prompt), or \"auto\" "
      "(if claude is installed, offer it at start up; otherwise train normally). "
      "Given with no value, means \"on\"",
      ::cxxopts::value< std::string >()->default_value( "off" )
                                       ->implicit_value( "on" ), "mode" )
    ( "llm-poll", "Seconds between LLM training checkups",
      ::cxxopts::value< std::string >()->default_value( "600" ), "seconds" )
    ( "llm-max-restarts", "Maximum LLM-initiated restarts of the training process",
      ::cxxopts::value< std::string >()->default_value( "2" ), "count" )
    ( "llm-model", "Optional claude model over-ride used by --llm-assist",
      ::cxxopts::value< std::string >()->default_value( "" ), "name" )
    ( "llm-cmd", "Claude executable used by --llm-assist",
      ::cxxopts::value< std::string >()->default_value( "claude" ), "path" )
    ( "monitor-email", "Launch \"viame monitor\" alongside training, which follows "
      "this run through a copy of its output written to train.log in the output "
      "directory and emails progress, error and completion reports to this address. "
      "Mail goes through --monitor-smtp (or VIAME_SMTP_SERVER) when set, otherwise "
      "a local sendmail",
      ::cxxopts::value< std::string >()->default_value( "" ), "address" )
    ( "monitor-smtp", "SMTP host[:port] used for --monitor-email reports; the "
      "password, if any, is read from the VIAME_SMTP_PASSWORD environment variable",
      ::cxxopts::value< std::string >()->default_value( "" ), "host" )
    ( "monitor-smtp-user", "SMTP login user for --monitor-smtp",
      ::cxxopts::value< std::string >()->default_value( "" ), "user" )
    ( "monitor-poll", "Seconds between training monitor checks",
      ::cxxopts::value< std::string >()->default_value( "1200" ), "seconds" )
    ;

  m_cmd_options->positional_help( "[input] [config]" );
  m_cmd_options->parse_positional( { "positional" } );
}

// =======================================================================================
int
train_applet
::run()
{
  int result = EXIT_FAILURE;

  try
  {
    result = run_training();
  }
  catch( ... )
  {
    if( s_monitor_tee )
    {
      std::cout << monitor_done_prefix << EXIT_FAILURE << ")" << std::endl;
      s_monitor_tee.reset();
    }
    throw;
  }

  if( s_monitor_tee )
  {
    // Lands in train.log for the monitor before this process exits
    std::cout << monitor_done_prefix << result << ")" << std::endl;
    s_monitor_tee.reset();
  }

  return result;
}

// =======================================================================================
int
train_applet
::run_training()
{
  // Get logger
  kv::logger_handle_t logger = kv::get_logger( "viame.tools.train" );

  // Get command line arguments
  auto& cmd_args = command_args();

  // Print help
  if( cmd_args[ "help" ].as< bool >() )
  {
    std::cout << "Usage: viame train [input] [config] [options]\n"
              << "\nTrain one of several object detectors in the system.\n"
              << m_cmd_options->help()
              << "\nExamples:\n"
              << "  viame train data/                     # " << default_train_config << "\n"
              << "  viame train data/ train_detector.conf\n"
              << "  viame train -i data/ -c train_detector.conf --threshold 0.0\n"
              << std::endl;
    return EXIT_SUCCESS;
  }

  // Extract options
  bool opt_list = cmd_args[ "list" ].as< bool >();
  bool opt_no_query = cmd_args[ "no-query" ].as< bool >();
  bool opt_no_adv_print = cmd_args[ "no-adv-prints" ].as< bool >();
  bool opt_emb_pipe = cmd_args[ "embedded-pipe" ].as< bool >();
  bool opt_gt_only = cmd_args[ "gt-frames-only" ].as< bool >();
  bool opt_continue = cmd_args[ "continue" ].as< bool >();
  std::string opt_monitor_email = cmd_args[ "monitor-email" ].as< std::string >();
  std::string opt_monitor_smtp = cmd_args[ "monitor-smtp" ].as< std::string >();
  std::string opt_monitor_smtp_user = cmd_args[ "monitor-smtp-user" ].as< std::string >();
  std::string opt_monitor_poll = cmd_args[ "monitor-poll" ].as< std::string >();

  std::string opt_config = cmd_args[ "config" ].as< std::string >();
  std::string opt_input_dir = cmd_args[ "input" ].as< std::string >();

  if( cmd_args.count( "positional" ) )
  {
    for( const std::string& arg :
         cmd_args[ "positional" ].as< std::vector< std::string > >() )
    {
      std::string* target = nullptr;
      const char* label = nullptr;

      if( ends_with( arg, ".conf" ) )
      {
        target = &opt_config;
        label = "config";
      }
      else if( does_folder_exist( arg ) || does_file_exist( arg ) )
      {
        target = &opt_input_dir;
        label = "input";
      }
      else
      {
        std::cerr << "Unrecognized argument \"" << arg << "\": expected a "
                  << "training data directory or list, or a .conf file"
                  << std::endl;
        return EXIT_FAILURE;
      }

      if( !target->empty() )
      {
        std::cerr << "The " << label << " was given twice: \"" << *target
                  << "\" and \"" << arg << "\"" << std::endl;
        return EXIT_FAILURE;
      }

      *target = arg;
    }
  }
  std::string opt_input_list = cmd_args[ "input-list" ].as< std::string >();
  std::string opt_input_truth = cmd_args[ "input-truth" ].as< std::string >();
  std::string opt_validation_list = cmd_args[ "validation-list" ].as< std::string >();
  std::string opt_validation_truth = cmd_args[ "validation-truth" ].as< std::string >();
  std::string opt_test_list = cmd_args[ "test-list" ].as< std::string >();
  std::string opt_test_truth = cmd_args[ "test-truth" ].as< std::string >();
  std::string opt_label_file = cmd_args[ "labels" ].as< std::string >();

  // The input may also be a list of data folders or videos instead of a
  // folder, so a script's input variable can name either: train from it as
  // --input-list, with the labels file found beside the list
  if( !opt_input_dir.empty() && opt_input_list.empty() &&
      !does_folder_exist( opt_input_dir ) && does_file_exist( opt_input_dir ) )
  {
    opt_input_list = opt_input_dir;
    opt_input_dir.clear();

    if( opt_label_file.empty() )
    {
      std::string list_dir =
        filesystem::path( opt_input_list ).parent_path().string();
      opt_label_file = find_labels_file( list_dir.empty() ? "." : list_dir );
    }
  }

  std::string opt_validation_dir = cmd_args[ "validation" ].as< std::string >();
  std::string opt_detector = cmd_args[ "detector" ].as< std::string >();
  std::string opt_tracker = cmd_args[ "tracker" ].as< std::string >();
  std::string opt_out_config = cmd_args[ "output-config" ].as< std::string >();
  std::vector< std::string > opt_settings =
    cmd_args[ "setting" ].as< std::vector< std::string > >();
  std::string opt_threshold = cmd_args[ "threshold" ].as< std::string >();
  std::string opt_pipeline_file = cmd_args[ "pipeline" ].as< std::string >();
  std::string opt_frame_rate = cmd_args[ "default-vfr" ].as< std::string >();
  std::string opt_max_frame_count = cmd_args[ "max-frame-count" ].as< std::string >();
  std::string opt_timeout = cmd_args[ "timeout" ].as< std::string >();
  std::string opt_init_weights = cmd_args[ "init-weights" ].as< std::string >();
  std::string opt_output_file = cmd_args[ "output-file" ].as< std::string >();
  bool opt_skip_packaging = cmd_args[ "skip-packaging" ].as< bool >();
  std::string opt_settings_file = cmd_args[ "settings-file" ].as< std::string >();
  bool opt_normalize_16bit = cmd_args[ "normalize-16bit" ].as< bool >();

  std::string opt_llm_assist = cmd_args[ "llm-assist" ].as< std::string >();

  // --llm-assist may be given with no value, meaning "on". cxxopts hands an
  // option with an implicit value that value and never consumes the token after
  // it, so "--llm-assist off" would otherwise come back as "on" with a stray
  // "off". Recover the intended mode from the raw arguments: a following token
  // that is not itself a flag is the mode, valid or not, so that a mistyped one
  // is reported below rather than silently turning supervision on.
  {
    const std::vector< std::string >& raw_args = applet_args();

    for( std::size_t i = 1; i + 1 < raw_args.size(); ++i )
    {
      if( raw_args[i] == "--llm-assist" && is_option_value( raw_args[i + 1] ) )
      {
        opt_llm_assist = raw_args[i + 1];
      }
    }
  }
  std::string opt_llm_poll = cmd_args[ "llm-poll" ].as< std::string >();
  std::string opt_llm_max_restarts = cmd_args[ "llm-max-restarts" ].as< std::string >();
  std::string opt_llm_model = cmd_args[ "llm-model" ].as< std::string >();
  std::string opt_llm_cmd = cmd_args[ "llm-cmd" ].as< std::string >();

  if( opt_llm_assist != "auto" && opt_llm_assist != "on" && opt_llm_assist != "off" )
  {
    std::cerr << "Invalid --llm-assist mode \"" << opt_llm_assist
              << "\", must be one of: auto, on, off" << std::endl;
    return EXIT_FAILURE;
  }

  // Settings applied ahead of any --setting, so an explicit command line
  // over-ride always wins over one loaded from a file
  std::vector< config_setting_t > file_settings;

  if( !opt_settings_file.empty() &&
      !load_settings_file( opt_settings_file, file_settings ) )
  {
    return EXIT_FAILURE;
  }

  // List option
  if( opt_list )
  {
    kv::plugin_manager& vpm = kv::plugin_manager::instance();
    vpm.load_all_plugins();

    auto fact_list = vpm.get_factories( "train_detector" );

    if( fact_list.empty() )
    {
      std::cerr << "No loaded detectors to list" << std::endl;
    }
    else
    {
      std::cout << std::endl << "Trainable detector variants:" << std::endl << std::endl;
    }

    for( auto fact : fact_list )
    {
      std::string name;
      if( fact->get_attribute( kv::plugin_factory::PLUGIN_NAME, name ) )
      {
        std::cout << name << std::endl;
      }
    }
    return EXIT_SUCCESS;
  }

  // Test for presence of conflicting options
  if( !opt_config.empty() && !opt_detector.empty() )
  {
    std::cerr << "Only one of --config and --detector allowed." << std::endl;
    return EXIT_FAILURE;
  }

  if( opt_config.empty() && opt_detector.empty() && opt_tracker.empty() )
  {
    opt_config = find_default_train_config();

    if( opt_config.empty() )
    {
      std::cerr << "One of --config, --detector, or --tracker must be set, "
                << "and no " << default_train_config << " is installed."
                << std::endl;
      return EXIT_FAILURE;
    }

    std::cout << "No config given, using " << opt_config << std::endl;
  }

  // Parse comma-separated configs or detectors/trackers for multi-model training
  std::vector< std::string > training_configs;
  std::vector< std::string > training_detectors;
  std::vector< std::string > training_trackers;

  if( !opt_config.empty() )
  {
    string_to_vector( opt_config, training_configs, "," );
  }
  if( !opt_detector.empty() )
  {
    string_to_vector( opt_detector, training_detectors, "," );
  }
  if( !opt_tracker.empty() )
  {
    string_to_vector( opt_tracker, training_trackers, "," );
  }

  const bool multi_model_training =
    ( training_configs.size() > 1 || training_detectors.size() > 1 );
  unsigned model_count =
    std::max( training_configs.size(), training_detectors.size() );
  bool train_trackers = !training_trackers.empty();

  if( multi_model_training )
  {
    std::cout << "Multi-model training enabled: " << model_count
              << " models will be trained sequentially" << std::endl;
  }

  // Resolve claude up front so auto mode can make its offer before setup
  std::string claude_cmd;
  bool llm_supervised = false;

  if( opt_llm_assist != "off" && opt_out_config.empty() &&
      !std::getenv( claude::child_env_marker ) )
  {
    claude_cmd = claude::find_claude_binary( opt_llm_cmd );

    if( claude_cmd.empty() )
    {
      if( opt_llm_assist == "on" )
      {
        std::cerr << "Unable to find claude executable \"" << opt_llm_cmd
                  << "\" required by --llm-assist on" << std::endl;
        return EXIT_FAILURE;
      }

      // Auto mode: claude is not installed, train normally without comment
    }
    else if( opt_llm_assist == "on" )
    {
      llm_supervised = true;
    }
    else if( !opt_no_query )
    {
      std::cout << std::endl
                << "Claude was detected on this machine (" << claude_cmd << ")."
                << std::endl << std::endl
                << "Would you like to use it to assist with this training run? "
                << "It will suggest" << std::endl
                << "configuration improvements before training starts, then "
                << "monitor the run and" << std::endl
                << "restart it with new settings if it fails. (y/n) ";

      std::string response;
      std::cin >> response;

      llm_supervised = ( response == "y" || response == "Y" ||
                         response == "yes" || response == "Yes" );

      std::cout << std::endl;
    }
    // Auto mode with --no-query cannot ask, so it stays off
  }

  // Load KWIVER plugins
  kv::plugin_manager::instance().load_all_plugins();
  kv::config_block_sptr config = default_config();
  kv::algo::detected_object_set_input_sptr groundtruth_reader;
  kv::algo::image_io_sptr image_reader;
  kv::algo::train_detector_sptr detector_trainer;
  kv::algo::train_tracker_sptr tracker_trainer;
  kv::algo::read_object_track_set_sptr track_reader;

  // Read all configuration options and check settings (use first config/detector for data loading)
  std::string first_config = training_configs.empty() ? "" : training_configs[0];
  std::string first_detector = training_detectors.empty() ? "" : training_detectors[0];

  if( !first_config.empty() )
  {
    try
    {
      config->merge_config( kv::read_config_file( first_config ) );
    }
    catch( const std::exception& e )
    {
      std::cerr << "Received exception: " << e.what() << std::endl
                << "Unable to load configuration file: "
                << first_config << std::endl;

      return EXIT_FAILURE;
    }
  }
  else
  {
    // `--tracker x` with no -c and no detector: the packaged
    // train_tracker_x.conf stands in for the -c it would otherwise need, so
    // its run-level settings (output_directory, output_file,
    // tracker_pipeline_template, ...) apply too, not just its trainer
    // settings. Command-line settings are applied after and still win.
    if( first_detector.empty() && !training_trackers.empty() )
    {
      const std::string packaged = find_packaged_config(
        "train_tracker_" + training_trackers[ 0 ] + ".conf" );

      if( !packaged.empty() )
      {
        try
        {
          config->merge_config( kv::read_config_file( packaged ) );
        }
        catch( const std::exception& e )
        {
          std::cerr << "Warning: could not read " << packaged << ": "
                    << e.what() << std::endl;
        }
      }
    }

    config->set_value( "detector_trainer:type", first_detector );
  }

  // A config that names a tracker trainer and no detector trainer, such as
  // train_tracker_tree_link.conf, asks for that tracker. Without --tracker it
  // failed with a bare "Configuration not valid.", since only --tracker
  // turned tracker training on and the run was then checked as a detector run.
  if( !train_trackers &&
      config->get_value< std::string >( "detector_trainer:type", "" ).empty() )
  {
    const std::string config_tracker =
      config->get_value< std::string >( "tracker_trainer:type", "" );

    if( !config_tracker.empty() )
    {
      string_to_vector( config_tracker, training_trackers, "," );
      train_trackers = !training_trackers.empty();

      std::cout << "Training tracker " << config_tracker
                << ", which the configuration names" << std::endl;
    }
  }

  // `-c train_tracker_x.conf --tracker x` is one config and so counted as one
  // detector model, which turned the detector_trainer requirement back on and
  // failed the run with "Configuration not valid." A config that names no
  // detector_trainer trains no detector, so do not count it as one. Only when
  // a tracker is also being trained, so that a detector run with a mistyped
  // config still reports the problem rather than quietly training nothing.
  if( train_trackers && model_count > 0 &&
      config->get_value< std::string >( "detector_trainer:type", "" ).empty() )
  {
    model_count = 0;
  }

  if( opt_continue )
  {
    apply_continue_settings( config, "detector_trainer" );
  }

  apply_settings( config, file_settings );
  apply_command_line_setting( config, opt_settings );

  if( opt_no_adv_print )
  {
    const std::string prefix1 = "detector_trainer:netharn";
    const std::string prefix2 = "detector_trainer:ocv_windowed:trainer:netharn";

    config->set_value( prefix1 + ":allow_unicode", "False" );
    config->set_value( prefix2 + ":allow_unicode", "False" );
  }

  // No need for conf_values to be in scope for rest of func taking up stack
  {
    auto conf_values = config->available_values();

    for( auto conf : conf_values )
    {
      // The trainer's own "timeout" only, not e.g. rf_detr:ddp_timeout
      if( conf == "timeout" || ( conf.size() > 8 &&
          conf.compare( conf.size() - 8, 8, ":timeout" ) == 0 ) )
      {
        if( config->get_value< std::string >( conf ) == "default" ||
            !opt_timeout.empty() )
        {
          if( !opt_timeout.empty() )
          {
            config->set_value( conf, opt_timeout );
          }
          else
          {
            config->set_value( conf, "1209600" );
          }
        }
      }
    }

    if( !opt_emb_pipe )
    {
      for( auto conf : conf_values )
      {
        if( conf.find( "pipeline_template" ) != std::string::npos )
        {
          std::string new_value = std::regex_replace(
            config->get_value< std::string >( conf ),
            std::regex( "embedded_tracker" ),
            "tracker_default" );

          new_value = std::regex_replace(
            new_value, std::regex( "embedded_(.+)_tracker" ), "tracker_$1" );

          new_value = std::regex_replace(
            new_value, std::regex( "embedded_" ), "detector_" );

          config->set_value( conf, new_value );
        }
      }
    }
  }

  if( !opt_init_weights.empty() )
  {
    bool any_config_found = false;
    auto conf_values = config->available_values();

    std::map< std::string, std::vector< std::string > > weight_ext =
      {
        { ".zip", { "seed_model" } },
        { ".pth", { "backbone", "seed_weights", "rf_detr:seed_model" } },
        { ".pt", { "backbone", "seed_weights", "rf_detr:seed_model" } },
        { ".py", { "config" } },
        { ".weights", { "seed_weights" } },
        { ".wt", { "seed_weights" } }
      };

    std::map< std::string, std::string > found_files;

    // A model pack (a zip holding a .pipe) is unpacked so its model file can
    // seed training like a folder of weights would.
    if( does_file_exist( opt_init_weights ) && ends_with_extension( opt_init_weights, ".zip" ) )
    {
      std::vector< std::string > entries;

      if( list_zip_entries( opt_init_weights, entries ) &&
          std::any_of( entries.begin(), entries.end(),
            []( const std::string& e ) { return ends_with_extension( e, ".pipe" ); } ) )
      {
        const std::string unpacked = append_path(
          filesystem::temp_directory_path().string(),
          "viame_seed_" + std::to_string( static_cast< long long >( std::time( nullptr ) ) ) );

        if( !extract_zip_file( opt_init_weights, unpacked ) )
        {
          std::cout << "Unable to unpack seed model " << opt_init_weights << std::endl;
          return EXIT_FAILURE;
        }

        std::cout << "Seeding from model pack " << opt_init_weights << std::endl;
        opt_init_weights = unpacked;
      }
    }

    if( does_folder_exist( opt_init_weights ) )
    {
      for( auto itr : weight_ext )
      {
        std::vector< std::string > files_of_ext;

        list_files_in_folder( opt_init_weights,
                              files_of_ext,
                              false,
                              { itr.first } );

        if( files_of_ext.size() == 1 )
        {
          found_files[ itr.first ] = files_of_ext[0];
        }
        else if( files_of_ext.size() > 1 )
        {
          std::cout << "Folder contains multiple files of type "
                    << itr.first << std::endl;

          return EXIT_FAILURE;
        }
      }
    }
    else if( does_file_exist( opt_init_weights ) )
    {
      for( auto ext_itr : weight_ext )
      {
        if( ends_with_extension( opt_init_weights, ext_itr.first ) )
        {
          found_files[ ext_itr.first ] = opt_init_weights;
          break;
        }
      }
    }
    else
    {
      std::cout << "Seed weight path does not exist." << std::endl;
      return EXIT_FAILURE;
    }

    if( found_files.empty() )
    {
      std::cout << "Seed weight file or folder is of unknown type." << std::endl;
      return EXIT_FAILURE;
    }

    for( auto conf : conf_values )
    {
      for( auto found_itr : found_files )
      {
        for( auto search_str : weight_ext[ found_itr.first ] )
        {
          if( conf.find( search_str ) != std::string::npos )
          {
            config->set_value( conf, found_itr.second );
            any_config_found = true;
          }
        }
      }
    }

    if( !any_config_found )
    {
      std::cout << "Input seed weights are from a different model type." << std::endl;
      return EXIT_FAILURE;
    }
  }

  // Propagate hard negatives to the windowed trainer's ignore_category
  {
    std::string hard_neg_cats =
      config->get_value< std::string >( "hard_negative_categories" );
    std::string dt_type =
      config->get_value< std::string >( "detector_trainer:type", "" );

    if( !hard_neg_cats.empty() && !dt_type.empty() )
    {
      config->set_value( "detector_trainer:" + dt_type + ":ignore_category",
                         hard_neg_cats );
    }
  }

  kv::set_nested_algo_configuration< kv::algo::train_detector >
    ( "detector_trainer", config, detector_trainer );
  kv::get_nested_algo_configuration< kv::algo::train_detector >
    ( "detector_trainer", config, detector_trainer );

  kv::set_nested_algo_configuration< kv::algo::detected_object_set_input >
    ( "groundtruth_reader", config, groundtruth_reader );
  kv::get_nested_algo_configuration< kv::algo::detected_object_set_input >
    ( "groundtruth_reader", config, groundtruth_reader );

  bool valid_config = true;

  if( !kv::check_nested_algo_configuration< kv::algo::detected_object_set_input >( "groundtruth_reader", config ) )
  {
    valid_config = false;
  }

  // A tracker-only run has no detector_trainer to validate. model_count is the
  // number of detector models about to be trained, and the detector loop below
  // is bounded by it, so when it is zero nothing ever reads detector_trainer.
  // Demanding one anyway is what made the form the tracker examples document,
  //   viame train -i data --tracker bytetrack
  // exit with "Configuration not valid" before reaching the tracker at all.
  const bool detector_trainer_required = ( model_count > 0 || !train_trackers );

  if( detector_trainer_required &&
      !kv::check_nested_algo_configuration< kv::algo::train_detector >(
        "detector_trainer", config ) )
  {
    if( config->get_value< std::string >( "detector_trainer:type", "" ).empty() )
    {
      std::cerr << "Error: nothing to train. The configuration sets neither "
                << "detector_trainer:type nor tracker_trainer:type; give "
                << "--detector, --tracker, or a config that sets one, such "
                << "as train_detector_default.conf or "
                << "train_tracker_default.conf." << std::endl;
    }
    else
    {
      std::cerr << "Error: detector_trainer:type "
                << config->get_value< std::string >( "detector_trainer:type" )
                << " is unknown or misconfigured; check that its plugin is "
                << "built and its settings are valid." << std::endl;
    }

    valid_config = false;
  }

  if( !opt_out_config.empty() )
  {
    write_config_file( config, opt_out_config );

    if( valid_config )
    {
      std::cout << "Configuration file contained valid parameters "
        "and may be used for running" << std::endl;
      return EXIT_SUCCESS;
    }
    else
    {
      std::cout << "Configuration deemed not valid." << std::endl;
      return EXIT_FAILURE;
    }
  }
  else if( !valid_config )
  {
    std::cout << "Configuration not valid." << std::endl;
    return EXIT_FAILURE;
  }

  // Read setup configs
  std::string groundtruth_exts_str =
    config->get_value< std::string >( "groundtruth_extensions" );
  std::string groundtruth_style =
    config->get_value< std::string >( "groundtruth_style" );
  std::string pipeline_file =
    config->get_value< std::string >( "augmentation_pipeline" );
  std::string augmented_cache =
    config->get_value< std::string >( "augmentation_cache" );
  unsigned augmentation_threads =
    config->get_value< unsigned >( "augmentation_threads" );
  bool preserve_bit_depth =
    config->get_value< bool >( "original_bit_depth" ) ||
    opt_normalize_16bit;
  bool regenerate_cache =
    config->get_value< bool >( "regenerate_cache" );
  std::string augmented_ext_override =
    config->get_value< std::string >( "augmented_ext_override" );
  double percent_validation =
    config->get_value< double >( "default_percent_validation" );
  unsigned validation_burst_frame_count =
    config->get_value< unsigned >( "validation_burst_frame_count" );
  std::string image_exts_str =
    config->get_value< std::string >( "image_extensions" );
  std::string video_exts_str =
    config->get_value< std::string >( "video_extensions" );
  std::string video_extractor =
    config->get_value< std::string >( "video_extractor" );

  // A config that sets this as a relativepath already hands over a full path.
  // A bare name -- including the default above -- resolves against the same
  // packaged directories -c searches, so that a run with no config at all
  // still finds the shipped extractor.
  if( !video_extractor.empty() && !does_file_exist( video_extractor ) )
  {
    const std::string packaged = find_packaged_config( video_extractor );

    if( !packaged.empty() )
    {
      video_extractor = packaged;
    }
  }
  std::string frame_format =
    config->get_value< std::string >( "frame_format" );
  double frame_rate =
    config->get_value< double >( "frame_rate" );
  unsigned max_frame_count =
    config->get_value< unsigned >( "max_frame_count" );
  bool use_labels =
    config->get_value< bool >( "use_labels" );
  bool use_top_class_only =
    config->get_value< bool >( "use_top_class_only" );
  double downsample =
    config->get_value< double >( "downsample" );
  double targetted_downsample =
    config->get_value< double >( "targetted_downsample" );
  std::string targetted_downsample_string =
    config->get_value< std::string >( "targetted_downsample_string" );
  std::string secondary_frame_labels_str =
    config->get_value< std::string >( "secondary_frame_labels" );
  std::string hard_negative_categories_str =
    config->get_value< std::string >( "hard_negative_categories" );
  unsigned ignore_secondary_burst_count =
    config->get_value< unsigned >( "ignore_secondary_burst_count" );
  unsigned secondary_downsample =
    config->get_value< unsigned >( "secondary_downsample" );
  double threshold =
    config->get_value< double >( "threshold" );
  bool check_override =
    config->get_value< bool >( "check_override" );
  bool convert_to_full_frame =
    config->get_value< bool >( "convert_to_full_frame" );
  std::string data_warning_file =
    config->get_value< std::string >( "data_warning_file" );
  std::string output_directory =
    config->get_value< std::string >( "output_directory" );
  std::string output_file =
    config->get_value< std::string >( "output_file" );
  const unsigned evaluation_frame_count =
    config->get_value< unsigned >( "evaluation_frame_count" );
  std::string pipeline_template =
    config->get_value< std::string >( "pipeline_template" );
  std::string tracker_pipeline_template =
    config->get_value< std::string >( "tracker_pipeline_template" );
  std::string output_tracker_pipeline_name =
    config->get_value< std::string >( "output_tracker_pipeline_name" );
  std::string output_pipeline_name =
    config->get_value< std::string >( "output_pipeline_name" );
  const bool bundle_dependencies =
    config->get_value< bool >( "bundle_dependencies", false );

  // Start the training monitor once the output location is known. Under LLM
  // supervision the supervisor already logs the training output, so the
  // monitor follows that file; otherwise a copy of this process's output is
  // written to train.log for it.
  if( !opt_monitor_email.empty() )
  {
    const std::string monitor_dir =
      output_directory.empty() ? std::string( "." ) : output_directory;

    create_folder( monitor_dir );

    std::string monitor_log;

    if( llm_supervised )
    {
      monitor_log = append_path(
        append_path( monitor_dir, "llm_supervisor" ), "training_output.log" );
    }
    else
    {
      monitor_log = append_path( monitor_dir, "train.log" );
      rotate_log( monitor_log );
      s_monitor_tee.reset( new output_tee( monitor_log ) );

      if( !s_monitor_tee->active() )
      {
        std::cerr << "Unable to write " << monitor_log
                  << " for the training monitor" << std::endl;
        return EXIT_FAILURE;
      }
    }

    // Report label: the last two components of the output location, e.g.
    // "seals_2026/trained_model", falling back to the detector type
    std::string monitor_name = opt_detector;
    {
      const std::string full =
        viame::collapse_full_path( monitor_dir );
      const std::string parent = viame::filename_path( full );
      const std::string leaf = viame::filename_name( full );
      const std::string parent_leaf =
        viame::filename_name( parent );

      if( !leaf.empty() )
      {
        monitor_name = parent_leaf.empty() ? leaf : parent_leaf + "/" + leaf;
      }
    }

    if( !launch_training_monitor( monitor_dir, monitor_log, opt_monitor_email,
          opt_monitor_smtp, opt_monitor_smtp_user, opt_monitor_poll,
          monitor_name ) )
    {
      return EXIT_FAILURE;
    }
  }

  // Command line override for output_file
  if( !opt_output_file.empty() )
  {
    output_file = opt_output_file;
  }

  // A pack is assembled in a folder first; without one configured, stage it
  // next to the zip under the zip's own name.
  if( !output_file.empty() && output_directory.empty() )
  {
    output_directory = output_file;

    if( ends_with_extension( output_directory, ".zip" ) )
    {
      output_directory = output_directory.substr( 0, output_directory.size() - 4 );
    }
    if( output_directory.empty() || output_directory == output_file )
    {
      output_directory = output_file + "_files";
    }
  }

  // Cleared after staging so the folder keeps the name the pack would have had
  if( opt_skip_packaging )
  {
    output_file.clear();
  }

  if( !kv::check_nested_algo_configuration< kv::algo::image_io >( "image_reader", config ) )
  {
    std::cout << "Invalid image reader type specified" << std::endl;
    return EXIT_FAILURE;
  }

  if( targetted_downsample > 0 && targetted_downsample_string.empty() )
  {
    std::cout << "Target downsample string must be set to use target sampling" << std::endl;
    return EXIT_FAILURE;
  }

  if( !opt_threshold.empty() )
  {
    threshold = atof( opt_threshold.c_str() );
    std::cout << "Using command line provided threshold: " << threshold << std::endl;
  }

  if( !opt_pipeline_file.empty() )
  {
    pipeline_file = opt_pipeline_file;
  }

  // Handle --normalize-16bit option
  if( opt_normalize_16bit )
  {
    // Get VIAME_INSTALL from environment to build full paths
    const char* viame_install = std::getenv( "VIAME_INSTALL" );
    std::string pipeline_prefix;
    if( viame_install )
    {
      pipeline_prefix = std::string( viame_install ) + "/configs/pipelines/";
    }

    if( pipeline_file.empty() )
    {
      pipeline_file = pipeline_prefix + "train_aug_equalize_via_percentiles.pipe";
      std::cout << "Using percentile normalization augmentation pipeline" << std::endl;
    }
    if( pipeline_template.empty() ||
        pipeline_template.find( "default" ) != std::string::npos )
    {
      pipeline_template = pipeline_prefix + ( opt_emb_pipe ?
        "templates/embedded_16bit.pipe" : "templates/detector_16bit.pipe" );
      std::cout << "Using 16-bit normalization inference template" << std::endl;
    }
  }

  if( !augmented_cache.empty() &&
      !pipeline_file.empty() &&
      !does_folder_exist( augmented_cache ) )
  {
    create_folder( augmented_cache );
    regenerate_cache = true;
  }

  std::unique_ptr< std::ofstream > data_warning_writer;
  std::vector< std::string > mentioned_warnings;

  if( !data_warning_file.empty() )
  {
    data_warning_writer.reset( new std::ofstream( data_warning_file.c_str() ) );
  }

  if( !opt_frame_rate.empty() )
  {
    frame_rate = std::stod( opt_frame_rate );
  }

  if( !opt_max_frame_count.empty() )
  {
    max_frame_count = std::stoi( opt_max_frame_count );
  }

  std::vector< std::string > image_exts, video_exts, groundtruth_exts;
  std::unordered_set< std::string > secondary_frame_labels;
  std::unordered_set< std::string > hard_negative_categories;
  bool one_file_per_image;

  if( groundtruth_style == "one_per_file" )
  {
    one_file_per_image = true;
  }
  else if( groundtruth_style == "one_per_folder" )
  {
    one_file_per_image = false;
  }
  else
  {
    std::cerr << "Invalid groundtruth style: " << groundtruth_style << std::endl;
    return EXIT_FAILURE;
  }

  if( !std::isfinite(percent_validation) || percent_validation < 0.0 || percent_validation >= 1.0 ||
      (percent_validation > 0.0 && validation_burst_frame_count == 0) )
  {
    std::cerr << "Percent validation must be finite and in [0.0,1.0); validation burst must be positive" << std::endl;
    return EXIT_FAILURE;
  }

  string_to_vector( image_exts_str, image_exts, "\n\t\v,; " );
  string_to_vector( video_exts_str, video_exts, "\n\t\v,; " );
  string_to_vector( groundtruth_exts_str, groundtruth_exts, "\n\t\v,; " );

  string_to_set( secondary_frame_labels_str, secondary_frame_labels, "\n\t\v,;" );
  string_to_set( hard_negative_categories_str, hard_negative_categories, "\n\t\v,;" );

  // Load the category and synonym file.
  std::string label_fn;

  if( !opt_label_file.empty() )
  {
    label_fn = opt_label_file;
  }
  else if( !opt_input_dir.empty() )
  {
    label_fn = find_labels_file( opt_input_dir );
  }

  kv::category_hierarchy_sptr model_labels;
  bool detection_without_label = false;

  if( !does_file_exist( label_fn ) && opt_out_config.empty() )
  {
    if( !opt_label_file.empty() )
    {
      std::cerr << "Label file does not exist: " << opt_label_file << std::endl;
      return EXIT_FAILURE;
    }
    std::cout << "No labels.txt, labels.csv, or labels.json in input folder" << std::endl;
    std::cout << std::endl << "Would you like to train over all category labels? (y/n) ";

    if( !opt_no_query )
    {
      std::string response;
      std::cin >> response;

      if( response != "y" && response != "Y" && response != "yes" && response != "Yes" )
      {
        std::cout << std::endl << "Exiting training without a label file" << std::endl;
        return EXIT_FAILURE;
      }
    }
  }
  else if( opt_out_config.empty() )
  {
    try
    {
      model_labels.reset( new kv::category_hierarchy( label_fn ) );
    }
    catch( const std::exception& e )
    {
      std::cerr << "Error reading " << label_fn << ": " << e.what() << std::endl;
      return EXIT_FAILURE;
    }
  }

  // Hand the run over to the LLM supervisor, which relaunches this tool as a
  // monitored child. Placed after config validation and the labels query so
  // cheap setup happens once, in this process, but before any data loading,
  // which is left to the child.
  if( llm_supervised )
  {
    claude::llm_train_options llm;

    llm.claude_cmd = claude_cmd;
    llm.model = opt_llm_model;
    llm.no_query = opt_no_query;
    llm.required = ( opt_llm_assist == "on" );

    try
    {
      llm.poll_seconds = std::stoi( opt_llm_poll );
      llm.max_restarts = std::stoi( opt_llm_max_restarts );
    }
    catch( const std::exception& )
    {
      std::cerr << "--llm-poll and --llm-max-restarts must be integers" << std::endl;
      return EXIT_FAILURE;
    }

    llm.state_dir = output_directory.empty() ?
      std::string( "llm_supervisor" ) :
      append_path( output_directory, "llm_supervisor" );

    llm.config_text = gather_config_text( config );
    llm.trainable_types = gather_trainable_types();
    llm.available_configs = gather_available_train_configs();

    llm.original_config = opt_config;
    llm.original_detector = opt_detector;
    llm.user_settings_file = opt_settings_file;

    std::ostringstream cmdline;
    cmdline << "viame " << applet_name();

    for( std::size_t i = 1; i < applet_args().size(); ++i )
    {
      cmdline << " " << applet_args()[i];
    }

    llm.original_cmdline = cmdline.str();
    llm.child_args_base = build_child_train_args( applet_name(), applet_args() );

    std::ostringstream dataset;

    if( model_labels )
    {
      dataset << "Training categories (" << model_labels->size() << "): ";

      for( const auto& name : model_labels->all_class_names() )
      {
        dataset << name << " ";
      }

      dataset << std::endl;
    }

    if( !opt_input_dir.empty() )
    {
      std::vector< std::string > subfolders, videos;

      list_all_subfolders( opt_input_dir, subfolders );
      list_files_in_folder( opt_input_dir, videos, false, video_exts );

      dataset << "Input directory: " << opt_input_dir << std::endl
              << "  image sequence sub-folders: " << subfolders.size() << std::endl
              << "  videos: " << videos.size() << std::endl;

      const unsigned max_listed = 20;

      for( unsigned i = 0; i < subfolders.size() && i < max_listed; ++i )
      {
        dataset << "    " << get_filename_no_path( subfolders[i] ) << std::endl;
      }
      for( unsigned i = 0; i < videos.size() && i < max_listed; ++i )
      {
        dataset << "    " << get_filename_no_path( videos[i] ) << std::endl;
      }
    }

    if( !opt_input_list.empty() )
    {
      dataset << "Input list: " << opt_input_list << std::endl;
    }
    if( !opt_validation_list.empty() )
    {
      dataset << "Validation list: " << opt_validation_list << std::endl;
    }
    if( !opt_test_list.empty() )
    {
      dataset << "Test list (excluded): " << opt_test_list << std::endl;
    }
    if( !opt_validation_dir.empty() )
    {
      dataset << "Validation directory: " << opt_validation_dir << std::endl;
    }

    llm.dataset_summary = dataset.str();

    int llm_return_code = claude::run_llm_supervised_training( llm );

    if( llm_return_code >= 0 )
    {
      return llm_return_code;
    }

    // Claude turned out to be unusable in auto mode, train normally
  }

  // Image reader used for convert_to_full_frame and bit depth checking
  kv::set_nested_algo_configuration< kv::algo::image_io >
    ( "image_reader", config, image_reader );
  kv::get_nested_algo_configuration< kv::algo::image_io >
    ( "image_reader", config, image_reader );

  unsigned image_width = 0, image_height = 0;
  bool variable_resolution_sequences = false;
  bool bit_depth_checked = false;

  // Data regardless of source
  std::vector< std::string > all_data;  // List of folders, image lists, or videos
  std::vector< std::string > test_data; // Held out entirely, scored after training
  std::vector< std::string > test_truth;
  std::vector< std::string > all_truth; // Corresponding list of groundtruth files
  int validation_pivot = -1;            // Validation index start, if manually set
  bool auto_detect_truth = false;       // Auto-detect truth if not manually specified

  auto find_truth_files = [&]( const std::string& data_item )
  {
    auto files = find_files_in_folder_or_alongside( data_item, groundtruth_exts );
    files.erase( std::remove_if( files.begin(), files.end(),
      [&]( const std::string& path ) { return is_labels_file( path, label_fn ); } ), files.end() );
    // A label file inside the folder must not prevent the alongside fallback.
    if( files.empty() && !groundtruth_exts.empty() )
    {
      const auto alongside = add_ext_unto( data_item, groundtruth_exts[0] );
      if( does_file_exist( alongside ) && !is_labels_file( alongside, label_fn ) )
      {
        files.push_back( alongside );
      }
    }
    return files;
  };

  // Option 1: a typical training data directory is input
  if( !opt_input_dir.empty() )
  {
    std::string input_dir = resolve_path_with_link( opt_input_dir );

    if( !does_folder_exist( input_dir ) && opt_out_config.empty() )
    {
      std::cerr << "Input directory does not exist, exiting." << std::endl;
      return EXIT_FAILURE;
    }

    // Load train.txt, if available
    const std::string train_fn = append_path( input_dir, "train.txt" );

    if( does_file_exist( train_fn ) && !file_to_vector( train_fn, all_data ) )
    {
      std::cerr << "Unable to open " << train_fn << std::endl;
      return EXIT_FAILURE;
    }

    // Special use case for multiple overlapping streams (stereo, eo/ir fusion, etc..)
    const std::string train1_fn = append_path( input_dir, "train1.txt" );
    const std::string train2_fn = append_path( input_dir, "train2.txt" );

    if( does_file_exist( train1_fn ) )
    {
      if( does_file_exist( train_fn ) )
      {
        std::cerr << "Folder cannot contain both train.txt and train1.txt" << std::endl;
        return EXIT_FAILURE;
      }

      if( !file_to_vector( train1_fn, all_data ) )
      {
        std::cerr << "Unable to open " << label_fn << std::endl;
        return EXIT_FAILURE;
      }
    }

    // Note: Currently no option to use 2nd input stream in pipelines, just validate it
    std::vector< std::string > train2_files;
    if( does_file_exist( train2_fn ) && !file_to_vector( train2_fn, train2_files ) )
    {
      std::cerr << "Unable to open " << train2_fn << std::endl;
      return EXIT_FAILURE;
    }

    // Load validation.txt, if available
    std::string validation_fn = append_path( input_dir, "validation.txt" );

    if( does_file_exist( validation_fn ) )
    {
      validation_pivot = all_data.size();

      if( !file_to_vector( validation_fn, all_data, false ) )
      {
        std::cerr << "Unable to open " << validation_fn << std::endl;
        return EXIT_FAILURE;
      }
    }

    // First case, custom .txts are provided, second for just a directory
    if( !all_data.empty() )
    {
      // If validation set specified, confirm there is some training data
      if( !validation_pivot )
      {
        std::cerr << "If validation.txt is specified, so must a train.txt" << std::endl;
        return EXIT_FAILURE;
      }

      // Append path to all train and validation files, test to see if they all exist
      bool absolute_paths = false;
      std::string to_test = all_data[0];
      std::string full_path = append_path( opt_input_dir, to_test );

      if( !does_file_exist( full_path ) && does_file_exist( to_test ) )
      {
        absolute_paths = true;
        std::cout << "Using absolute paths in train.txt and validation.txt" << std::endl;
      }

      for( unsigned i = 0; i < all_data.size(); i++ )
      {
        if( !absolute_paths )
        {
          all_data[i] = append_path( opt_input_dir, all_data[i] );
        }

        if( !does_file_exist( all_data[i] ) )
        {
          std::cerr << "Could not find train file: " << all_data[i] << std::endl;
        }
      }
    }
    else
    {
      std::cout << "Automatically identifying train files from input directory" << std::endl;

      // Identify all sub-directories containing data
      std::vector< std::string > subfolders, videos;
      list_all_subfolders( opt_input_dir, subfolders );
      list_files_in_folder( opt_input_dir, videos, false, video_exts );

      all_data.insert( all_data.end(), subfolders.begin(), subfolders.end() );
      all_data.insert( all_data.end(), videos.begin(), videos.end() );

      if( all_data.empty() )
      {
        std::cout << "Error: training folder contains no sub-folders" << std::endl;
        return EXIT_FAILURE;
      }
    }

    auto_detect_truth = true;
  }
  else if( !opt_input_list.empty() )
  {
    // Loads a data list plus its truth, which is either a single groundtruth
    // file used for every entry or a list matched line by line.
    auto load_data_list = [&]( const std::string& list_fn,
                               const std::string& truth_fn,
                               const std::string& purpose,
                               std::vector< std::string >& data,
                               std::vector< std::string >& truth )
    {
      if( !does_file_exist( list_fn ) || !load_file_list( list_fn, data ) )
      {
        std::cout << "Unable to load: " << list_fn << std::endl;
        return false;
      }

      while( !data.empty() && data.back().empty() )
      {
        data.pop_back();
      }

      if( data.empty() )
      {
        std::cout << "Input " << purpose << " data list contains no entries" << std::endl;
        return false;
      }

      if( truth_fn.empty() )
      {
        return true;
      }

      if( !does_file_exist( truth_fn ) )
      {
        std::cout << "Unable to find: " << truth_fn << std::endl;
        return false;
      }

      if( ends_with_extension( truth_fn, groundtruth_exts ) )
      {
        truth.resize( data.size(), truth_fn );
        return true;
      }

      if( !load_file_list( truth_fn, truth ) )
      {
        std::cout << "Unable to load: " << truth_fn << std::endl;
        return false;
      }

      while( truth.size() > data.size() && truth.back().empty() )
      {
        truth.pop_back();
      }

      if( data.size() != truth.size() )
      {
        std::cout << "Input " << purpose << " data and truth list lengths do not match"
                  << std::endl;
        return false;
      }

      return true;
    };

    if( !load_data_list( opt_input_list, opt_input_truth, "training", all_data, all_truth ) )
    {
      return EXIT_FAILURE;
    }

    auto_detect_truth = opt_input_truth.empty();

    if( !opt_validation_list.empty() )
    {
      if( auto_detect_truth != opt_validation_truth.empty() )
      {
        std::cout << "--validation-truth must be given exactly when --input-truth is"
                  << std::endl;
        return EXIT_FAILURE;
      }

      std::vector< std::string > validation_data, validation_truth;

      if( !load_data_list( opt_validation_list, opt_validation_truth, "validation",
                           validation_data, validation_truth ) )
      {
        return EXIT_FAILURE;
      }

      validation_pivot = all_data.size();

      all_data.insert( all_data.end(), validation_data.begin(), validation_data.end() );
      all_truth.insert( all_truth.end(), validation_truth.begin(), validation_truth.end() );
    }

    if( !opt_test_list.empty() )
    {
      if( auto_detect_truth != opt_test_truth.empty() )
      {
        std::cout << "--test-truth must be given exactly when --input-truth is"
                  << std::endl;
        return EXIT_FAILURE;
      }

      if( !load_data_list( opt_test_list, opt_test_truth, "test", test_data, test_truth ) )
      {
        return EXIT_FAILURE;
      }

      const std::string test_dir =
        output_directory.empty() ? std::string( "." ) : output_directory;

      create_folder( test_dir );

      std::ofstream test_list( append_path( test_dir, "test_list.txt" ) );
      std::ofstream test_truth_list( append_path( test_dir, "test_truth_list.txt" ) );

      for( unsigned i = 0; i < test_data.size(); ++i )
      {
        test_list << test_data[i] << std::endl;

        if( i < test_truth.size() )
        {
          test_truth_list << test_truth[i] << std::endl;
        }
      }

      std::cout << "Excluding " << test_data.size() << " test item(s) from training, "
                << "recorded in " << test_dir << std::endl;
    }
  }
  else if( !opt_validation_list.empty() || !opt_test_list.empty() )
  {
    std::cout << "--validation-list and --test-list require --input-list" << std::endl;
    return EXIT_FAILURE;
  }

  // Load optional manual validation folder
  if( !opt_validation_dir.empty() )
  {
    std::vector< std::string > subfolders, videos;

    if( validation_pivot < 0 )
    {
      validation_pivot = all_data.size();
    }

    if( !does_folder_exist( opt_validation_dir ) )
    {
      std::cerr << "Unable to open " << opt_validation_dir << std::endl;
      return EXIT_FAILURE;
    }

    list_all_subfolders( opt_validation_dir, subfolders );
    list_files_in_folder( opt_validation_dir, videos, false, video_exts );

    all_data.insert( all_data.end(), subfolders.begin(), subfolders.end() );
    all_data.insert( all_data.end(), videos.begin(), videos.end() );
  }

  const int validation_sequence_pivot = validation_pivot;
  validation_pivot = -1; // Frame boundary, populated while consuming sequences.

  // Load groundtruth for all image files in all folders using reader class
  std::vector< std::string > train_image_fn;
  std::vector< kv::detected_object_set_sptr > train_gt;
  std::vector< std::string > validation_image_fn;
  std::vector< kv::detected_object_set_sptr > validation_gt;

  // Retain class counts for error checking
  std::map< std::string, int > label_counts;

  // Pre-compute which image base filenames appear more than once
  std::map< std::string, int > augmented_name_counts;

  for( unsigned i = 0; i < all_data.size(); i++ )
  {
    if( ends_with_extension( all_data[i], image_exts ) )
    {
      std::string base_name =
        viame::filename_name( all_data[i] );
      augmented_name_counts[base_name]++;
    }
  }

  // Legacy pipelines wrap an input_adapter and run per frame; common_default_input
  // pipelines are run once over the whole input via viame runner instead.
  const bool unified_augmentation =
    !pipeline_file.empty() && !file_contains_string( pipeline_file, "input_adapter" );

  if( unified_augmentation )
  {
    std::cout << "Using single-pass source-driven augmentation pipeline: "
              << pipeline_file << std::endl;
  }

  // Legacy adapter pipelines only; unified ones are run via viame runner.
  pipeline_t shared_augmentation_pipe =
    unified_augmentation ? pipeline_t() : load_embedded_pipeline( pipeline_file );

  // Per-item context, computed up front so the expensive augmentation step can
  // be parallelized across items while the stateful consumption stays serial.
  struct item_context
  {
    std::string data_item;
    bool is_video = false;
    bool is_image = false;
    double frame_rate = 0.0;
    std::vector< std::string > gt_files;
    std::vector< std::string > image_files;   // video: augmented frames; image seq: originals
    std::vector< std::string > preaug_frames; // image seq: augmented frames, aligned to image_files
    bool frames_preaugmented = false;
    bool augmented = false;
  };

  // Run the single-pass augmentation for one item. Thread-safe: each item writes
  // to its own cache subdirectory. Returns false on a fatal frame-count mismatch.
  auto augment_item = [&]( item_context& ctx ) -> bool
  {
    if( ctx.is_video )
    {
      const std::string& extraction_pipeline =
        unified_augmentation ? pipeline_file : video_extractor;

      // Pass the clip's groundtruth so the extractor's track_reader has a real
      // path instead of the "[INSERT_ME]" placeholder (which otherwise throws
      // and yields zero frames -- silently dropping the video from training).
      const std::string video_gt =
        ctx.gt_files.empty() ? std::string() : ctx.gt_files[0];

      ctx.image_files = extract_video_frames( ctx.data_item, extraction_pipeline,
        ctx.frame_rate, augmented_cache, !regenerate_cache, max_frame_count,
        "vidl_ffmpeg", "", preserve_bit_depth, video_gt, frame_format );

      ctx.frames_preaugmented = unified_augmentation;
    }

    std::sort( ctx.image_files.begin(), ctx.image_files.end() );

    if( unified_augmentation && !ctx.is_video && !ctx.image_files.empty() )
    {
      ctx.preaug_frames = augment_image_sequence( ctx.image_files, pipeline_file,
        augmented_cache, get_filename_no_path( ctx.data_item ), !regenerate_cache,
        preserve_bit_depth, frame_format, ctx.frame_rate );

      if( ctx.preaug_frames.size() != ctx.image_files.size() )
      {
        std::cout << "Error: unified augmentation of " << ctx.data_item
                  << " produced " << ctx.preaug_frames.size() << " frames for "
                  << ctx.image_files.size() << " inputs" << std::endl;
        return false;
      }

      ctx.frames_preaugmented = true;
    }

    ctx.augmented = true;
    return true;
  };

  // ---- Phase 1: classify every data item (serial; cheap file I/O) ----
  std::vector< item_context > contexts( all_data.size() );

  for( unsigned i = 0; i < all_data.size(); i++ )
  {
    item_context& ctx = contexts[i];
    ctx.data_item = all_data[i];

    std::vector< std::string > video_files;

    // Identify all truth files for this entry
    ctx.is_video = ends_with_extension( ctx.data_item, video_exts );

    if( ctx.is_video && auto_detect_truth )
    {
      std::string video_truth = find_associated_file( ctx.data_item, groundtruth_exts[0] );

      if( video_truth.empty() )
      {
        std::cout << "Error: cannot find groundtruth for " << ctx.data_item << std::endl;
        return EXIT_FAILURE;
      }

      ctx.gt_files.resize( 1, video_truth );
    }
    else if( !ctx.is_video && auto_detect_truth )
    {
      ctx.gt_files = find_truth_files( ctx.data_item );

      // A DIVE export folder holds config.json -- dataset metadata (fps, id,
      // ffprobe output), not annotations -- beside the annotation files. It
      // matches the .json groundtruth extension, so drop it by name before the
      // truth files are counted or ranked.
      remove_non_groundtruth_sidecars( ctx.gt_files );

      // Handle multiple groundtruth files: allow if different extensions, select by priority
      if( !one_file_per_image && ctx.gt_files.size() > 1 )
      {
        std::vector< std::string > priority_exts = { ".csv", ".json", ".xml", ".kw18" };
        std::string selected, error_msg;

        if( !select_file_by_extension_priority(
              ctx.gt_files, priority_exts, groundtruth_exts, selected, error_msg ) )
        {
          std::cout << "Error: item " << ctx.data_item
                    << " contains " << error_msg << std::endl;
          return EXIT_FAILURE;
        }

        std::cout << "Multiple groundtruth files found, selected: "
                  << get_filename_no_path( selected ) << std::endl;

        ctx.gt_files.clear();
        ctx.gt_files.push_back( selected );
      }

      if( one_file_per_image && ( ctx.image_files.size() != ctx.gt_files.size() ) )
      {
        std::cout << "Error: item " << ctx.data_item << " contains unequal truth and "
                  << "image file counts" << std::endl << " - Consider turning on "
                  << "the one_per_folder groundtruth style" << std::endl;
        return EXIT_FAILURE;
      }
      else if( ctx.gt_files.empty() )
      {
        std::cout << "Error reading item " << ctx.data_item << ", no groundtruth." << std::endl;
        return EXIT_FAILURE;
      }
    }
    else
    {
      ctx.gt_files.resize( 1, all_truth[i] );
    }

    // Either the input is a video file directly, a single image file, or a directory
    // containing images or video. In case of the latter, autodetect presence of images or video.
    ctx.is_image = ends_with_extension( ctx.data_item, image_exts );

    if( ctx.is_image )
    {
      // Single image file provided directly
      ctx.image_files.push_back( ctx.data_item );
    }
    else
    {
      list_files_in_folder( ctx.data_item, video_files, true, video_exts );

      if( !ctx.is_video )
      {
        list_files_in_folder( ctx.data_item, ctx.image_files, true, image_exts );

        if( video_files.size() == 1 && ctx.image_files.size() < 2 )
        {
          ctx.image_files.clear();
          ctx.is_video = true;
          ctx.data_item = video_files[0];
        }
      }
    }

    if( ctx.is_video )
    {
      if( video_extractor.find( "_only" ) != std::string::npos )
      {
        std::cout << "Detection and track only frame extractors not yet supported" << std::endl;
        return EXIT_FAILURE;
      }

      double file_frame_rate = get_file_frame_rate( ctx.gt_files[0] );
      ctx.frame_rate = ( file_frame_rate > 0 ? file_frame_rate : frame_rate );
    }
    else
    {
      // Image sequences keep every frame, but time-based augmentation filters
      // still need their real rate: the truth's, else the configured default.
      double file_frame_rate =
        ctx.gt_files.empty() ? 0.0 : get_file_frame_rate( ctx.gt_files[0] );
      ctx.frame_rate = ( file_frame_rate > 0 ? file_frame_rate : frame_rate );
    }
  }

  // ---- Phase 2: augment / extract items concurrently ----
  // Each item's augmentation or video-frame extraction is an independent
  // viame runner subprocess writing to its own cache subdir, so they run in
  // parallel. This also covers plain video-frame extraction (no augmentation
  // pipeline), which otherwise decoded one clip at a time in the serial phase
  // below -- a major bottleneck on datasets that are mostly video. Skipped for
  // the max_frame_count debug path, which stops after the first video.
  bool any_video_extraction = false;
  for( const auto& c : contexts )
  {
    if( c.is_video )
    {
      any_video_extraction = true;
      break;
    }
  }

  if( ( unified_augmentation || any_video_extraction ) &&
      max_frame_count == 0 && !contexts.empty() )
  {
    // Auto stops at MAX_AUTO_AUGMENTATION_THREADS: each worker is a subprocess
    // running a full pipeline, so a core-count-wide fan-out on a many-core box
    // oversubscribes both the disk and whatever those pipelines thread over.
    unsigned auto_threads = ( augmentation_threads > 0 )
      ? augmentation_threads
      : std::min( std::thread::hardware_concurrency(),
                  MAX_AUTO_AUGMENTATION_THREADS );

    unsigned n_workers = std::min< unsigned >(
      std::max< unsigned >( auto_threads, 1u ),
      static_cast< unsigned >( contexts.size() ) );

    std::cout << "Preparing " << contexts.size() << " data item(s) "
              << "(augmentation / video extraction) using "
              << n_workers << " worker thread(s)" << std::endl;

    std::atomic< unsigned > next_index( 0 );
    std::atomic< bool > augment_ok( true );

    auto worker = [&]()
    {
      unsigned idx;
      while( ( idx = next_index.fetch_add( 1 ) ) < contexts.size() )
      {
        if( !augment_item( contexts[idx] ) )
        {
          augment_ok = false;
        }
      }
    };

    std::vector< std::thread > pool;
    for( unsigned w = 0; w < n_workers; ++w )
    {
      pool.emplace_back( worker );
    }
    for( auto& t : pool )
    {
      t.join();
    }

    if( !augment_ok )
    {
      return EXIT_FAILURE;
    }
  }

  // ---- Phase 3: consume each item's frames and groundtruth (serial) ----
  // Frames contributed by each data item, in item order. The tracker
  // trainers are handed one flat list of frames and a separate list of track
  // sets, and nothing else says which frames belong to which set: the two are
  // filtered independently here, so their counts need not even match. Recorded
  // so the association can be written out rather than guessed at downstream.
  std::vector< std::vector< std::string > > item_frame_paths( all_data.size() );

  for( unsigned i = 0; i < all_data.size(); i++ )
  {
    item_context& ctx = contexts[i];
    const size_t frames_before_item = train_image_fn.size();

    std::string& data_item = ctx.data_item;
    bool is_video = ctx.is_video;
    bool is_image = ctx.is_image;
    std::vector< std::string >& gt_files = ctx.gt_files;
    std::vector< std::string >& image_files = ctx.image_files;
    std::vector< std::string >& preaug_frames = ctx.preaug_frames;

    // Get next data entry to process
    std::cout << "Processing " << data_item << std::endl;

    // If train/validation partition divide already set, updated from
    // data sequence to image id level.
    if( validation_sequence_pivot == static_cast< int >( i ) )
    {
      validation_pivot = train_image_fn.size();
    }

    // Augment serially if the parallel phase did not (legacy pipelines, the
    // max_frame_count debug path, or an empty pipeline).
    //
    // The max_frame_count cap is applied at the bottom of this loop, once the
    // item's frames and truth have actually been consumed. Breaking here
    // instead left the run with zero frames and zero detections -- extracting
    // the first video and then discarding it -- so every --max-frame-count run
    // died with "training set contains no truth detections".
    if( !ctx.augmented && !augment_item( ctx ) )
    {
      return EXIT_FAILURE;
    }

    bool frames_preaugmented = ctx.frames_preaugmented;

    // Check bit depth of a few sample images to detect non-8-bit imagery
    if( !bit_depth_checked && !image_files.empty() )
    {
      bit_depth_checked = true;

      // Sample up to 3 images to check bit depth
      const unsigned num_samples = std::min( static_cast< unsigned >( image_files.size() ), 3u );

      for( unsigned s = 0; s < num_samples; ++s )
      {
        try
        {
          auto sample_image = image_reader->load( image_files[s] );
          std::string bit_depth_desc;

          if( is_non_8bit_image( sample_image, bit_depth_desc ) )
          {
            if( pipeline_file.empty() )
            {
              std::cerr << std::endl;
              std::cerr << "ERROR: Input imagery is " << bit_depth_desc << " format." << std::endl;
              std::cerr << "       Most detection models expect 8-bit imagery. Either use the" << std::endl;
              std::cerr << "       --normalize-16bit flag or specify an augmentation_pipeline" << std::endl;
              std::cerr << "       to normalize the imagery to 8-bit before training." << std::endl;
              std::cerr << std::endl;
              return EXIT_FAILURE;
            }
            break; // Found non-8-bit, but pipeline is set, so proceed
          }
        }
        catch( const std::exception& e )
        {
          // Ignore errors during bit depth check for individual images
        }
      }
    }

    // Load groundtruth file for this entry
    kv::algo::detected_object_set_input_sptr gt_reader;

    if( !one_file_per_image )
    {
      if( gt_files.size() != 1 )
      {
        std::cout << "Error: item " << data_item
                  << " must contain only 1 groundtruth file" << std::endl;
        return EXIT_FAILURE;
      }

      kv::set_nested_algo_configuration< kv::algo::detected_object_set_input >
        ( "groundtruth_reader", config, gt_reader );
      kv::get_nested_algo_configuration< kv::algo::detected_object_set_input >
        ( "groundtruth_reader", config, gt_reader );

      std::cout << "Opening groundtruth file " << gt_files[0] << std::endl;

      gt_reader->open( gt_files[0] );
    }

    // Perform any augmentation for this entry, if enabled
    pipeline_t augmentation_pipe;

    if( !is_image && !frames_preaugmented )
    {
      // Legacy adapter pipelines only; preaugmented frames skip this.
      augmentation_pipe = load_embedded_pipeline( pipeline_file );
    }

    pipeline_t& active_pipe = is_image ? shared_augmentation_pipe : augmentation_pipe;
    std::string last_subdir;

    if( !augmented_cache.empty() && !pipeline_file.empty() )
    {
      if( is_image )
      {
        // For single images, only use a subdirectory if the base filename
        // appears more than once (to avoid output file collisions)
        std::string base_name =
          viame::filename_name( data_item );

        if( augmented_name_counts[base_name] > 1 )
        {
          // Use parent directory to disambiguate
          std::vector< std::string > split_folder;
          viame::split_path( data_item, split_folder );

          if( split_folder.size() >= 2 )
          {
            last_subdir = split_folder[split_folder.size() - 2];
          }
          else
          {
            last_subdir = base_name;
          }
        }
      }
      else
      {
        // For directories/videos, use the last path component as a subdirectory
        std::vector< std::string > split_folder;
        viame::split_path( data_item, split_folder );
        last_subdir = ( split_folder.empty() ? data_item : split_folder.back() );
      }

      std::vector< std::string > cache_path;
      cache_path.push_back( "" );
      cache_path.push_back( augmented_cache );

      if( !last_subdir.empty() )
      {
        cache_path.push_back( last_subdir );
      }

      create_folder( viame::join_path( cache_path ) );
    }

    // Read all images and detections in sequence
    if( image_files.size() == 0 )
    {
      std::cout << "Error: entry " << data_item << " contains no image files." << std::endl;
    }

    for( unsigned j = 0; j < image_files.size(); ++j )
    {
      const std::string& image_file = image_files[j];

      bool use_image = true;
      std::string filtered_image_file;

      if( !preaug_frames.empty() )
      {
        // Frame already augmented in the single unified pass above.
        filtered_image_file = preaug_frames[j];
        use_image = filesystem::exists( filtered_image_file );
      }
      else if( active_pipe )
      {
        filtered_image_file = get_augmented_filename( image_file, last_subdir,
          augmented_cache, augmented_ext_override );

        if( regenerate_cache )
        {
          if( !run_pipeline_on_image( active_pipe, pipeline_file,
                image_file, filtered_image_file ) )
          {
            use_image = false;
          }
        }
        else
        {
          use_image = filesystem::exists( filtered_image_file );
        }
      }
      else
      {
        filtered_image_file = image_file;
      }

      // Read groundtruth for image
      kv::detected_object_set_sptr frame_dets =
        std::make_shared< kv::detected_object_set>();

      if( one_file_per_image )
      {
        gt_reader.reset();

        kv::set_nested_algo_configuration< kv::algo::detected_object_set_input >
          ( "groundtruth_reader", config, gt_reader );
        kv::get_nested_algo_configuration< kv::algo::detected_object_set_input >
          ( "groundtruth_reader", config, gt_reader );

        gt_reader->open( gt_files[j] );

        std::string read_fn = get_filename_no_path( image_file );

        gt_reader->read_set( frame_dets, read_fn );
        gt_reader->close();
      }
      else
      {
        std::string read_fn = get_filename_no_path( image_file );

        try
        {
          gt_reader->read_set( frame_dets, read_fn );
        }
        catch( const std::exception& e )
        {
          std::cerr << "Received exception: " << e.what() << std::endl
                    << "Unable to load groundtruth file: " << read_fn << std::endl;
          return EXIT_FAILURE;
        }
      }

      correct_manual_annotations( frame_dets );

      if( convert_to_full_frame )
      {
        if( j < 4 || variable_resolution_sequences )
        {
          auto image = image_reader->load( image_file );

          unsigned new_width = image->width();
          unsigned new_height = image->height();

          if( j > 0 && ( new_width != image_width || new_height != image_height ) )
          {
            variable_resolution_sequences = true;
          }

          image_width = new_width;
          image_height = new_height;
        }

        frame_dets = adjust_to_full_frame( frame_dets, image_width, image_height );
      }

      // Apply threshold to frame detections
      if( use_image )
      {
        std::cout << "Read " << frame_dets->size()
                  << " detections for "
                  << image_file << std::endl;

        kv::detected_object_set_sptr filtered_dets =
          std::make_shared< kv::detected_object_set>();

        for( auto det : *frame_dets )
        {
          bool add_detection = false;
          auto class_scores = det->type();

          if( class_scores )
          {
            // Truth exported as a full score vector carries every candidate
            // class per detection; keeping only the top one avoids counting
            // and warning on low-ranked entries.
            std::vector< std::string > gt_classes;

            if( use_top_class_only )
            {
              if( class_scores->size() > 0 )
              {
                std::string top_class;
                class_scores->get_most_likely( top_class );

                for( auto other_class : class_scores->class_names() )
                {
                  if( other_class != top_class )
                  {
                    class_scores->delete_score( other_class );
                  }
                }

                gt_classes.push_back( top_class );
              }
            }
            else
            {
              gt_classes = class_scores->class_names();
            }

            for( auto gt_class : gt_classes )
            {
              if( !model_labels || model_labels->has_class_name( gt_class ) )
              {
                if( class_scores->score( gt_class ) >= threshold )
                {
                  if( model_labels )
                  {
                    gt_class = model_labels->get_class_name( gt_class );
                  }

                  label_counts[ gt_class ]++;
                  add_detection = true;
                }
              }
              else
              {
                class_scores->delete_score( gt_class );

                if( data_warning_writer &&
                    std::find(
                      mentioned_warnings.begin(),
                      mentioned_warnings.end(),
                      gt_class ) == mentioned_warnings.end() )
                {
                  *data_warning_writer << "Observed class: "
                    << gt_class << " not in input label file" << std::endl;

                  mentioned_warnings.push_back( gt_class );
                }
              }
            }
          }
          else if( !model_labels || model_labels->size() == 1 )
          {
            add_detection = true; // single class problem, doesn't need dot
            detection_without_label = true; // at least 1 detection lacks a label
          }

          if( add_detection )
          {
            filtered_dets->add( det );
          }
        }

        train_image_fn.push_back( filtered_image_file );
        train_gt.push_back( filtered_dets );
      }

      if( max_frame_count > 0 && train_image_fn.size() > max_frame_count )
      {
        break;
      }
    }

    if( augmentation_pipe )
    {
      augmentation_pipe->send_end_of_input();
      augmentation_pipe->wait();
    }

    if( !one_file_per_image )
    {
      gt_reader->close();
    }

    item_frame_paths[i].assign(train_image_fn.begin() + frames_before_item, train_image_fn.end());

    if( max_frame_count > 0 && train_image_fn.size() > max_frame_count )
    {
      break;
    }
  }

  if( shared_augmentation_pipe )
  {
    shared_augmentation_pipe->send_end_of_input();
    shared_augmentation_pipe->wait();
  }

  if( validation_pivot >= 0 )
  {
    validation_image_fn.insert( validation_image_fn.begin(),
      train_image_fn.begin() + validation_pivot, train_image_fn.end() );
    validation_gt.insert( validation_gt.begin(),
      train_gt.begin() + validation_pivot, train_gt.end() );

    train_image_fn.erase(
      train_image_fn.begin() + validation_pivot, train_image_fn.end() );
    train_gt.erase(
      train_gt.begin() + validation_pivot, train_gt.end() );
  }

  // Train a tracker only when the groundtruth is tracks: every csv row has an
  // id, so repetition rather than presence is what distinguishes them.
  const std::string auto_tracker =
    config->get_value< std::string >( "auto_train_tracker", "" );

  if( !auto_tracker.empty() )
  {
    const double min_track_length =
      config->get_value< double >( "auto_train_tracker_min_track_length", 2.0 );
    const size_t min_tracks =
      config->get_value< size_t >( "auto_train_tracker_min_tracks", 10 );

    // Track ids are only unique within one groundtruth file: most writers
    // number from 0 in every file. Pooled across files, the ids of separate
    // one-state detections in different clips merge into long fake tracks,
    // so count states per (item, id) using which item each frame came from.
    std::map< std::string, size_t > frame_item;

    for( size_t item = 0; item < item_frame_paths.size(); ++item )
    {
      for( const auto& frame : item_frame_paths[item] )
      {
        frame_item.emplace( frame, item );
      }
    }

    std::map< std::pair< size_t, uint64_t >, size_t > states_per_track;

    for( size_t f = 0; f < train_gt.size(); ++f )
    {
      if( !train_gt[f] )
      {
        continue;
      }

      const auto found = ( f < train_image_fn.size() ?
        frame_item.find( train_image_fn[f] ) : frame_item.end() );
      const size_t item = ( found != frame_item.end() ?
        found->second : item_frame_paths.size() + f );

      for( auto det : *train_gt[f] )
      {
        states_per_track[ std::make_pair( item, det->index() ) ]++;
      }
    }

    // A tracker can be fit from the tracks the groundtruth has, however many
    // single-state annotations sit beside them, so count those tracks rather
    // than averaging over every id: sparsely annotated clips have a low mean
    // and thousands of usable tracks.
    size_t tracks = 0;

    for( const auto& entry : states_per_track )
    {
      if( static_cast< double >( entry.second ) >= min_track_length )
      {
        tracks++;
      }
    }

    const bool already_requested =
      ( std::find( training_trackers.begin(), training_trackers.end(),
                   auto_tracker ) != training_trackers.end() );

    if( tracks >= min_tracks )
    {
      if( !already_requested )
      {
        std::cout << "Groundtruth has " << tracks << " of "
                  << states_per_track.size() << " track ids with at least "
                  << min_track_length << " states; also training the "
                  << auto_tracker << " tracker" << std::endl;

        training_trackers.push_back( auto_tracker );
        train_trackers = true;
      }
    }
    else
    {
      std::cout << "Groundtruth has " << tracks << " track ids with at least "
                << min_track_length << " states, below the " << min_tracks
                << " needed; not adding a tracker automatically" << std::endl;
    }
  }

  if( label_counts.empty() )
  {
    for( auto det_set : train_gt )
    {
      for( auto det : *det_set )
      {
        if( det->type() )
        {
          std::string gt_class;
          det->type()->get_most_likely( gt_class );

          if( !model_labels || model_labels->has_class_name( gt_class ) )
          {
            if( model_labels )
            {
              gt_class = model_labels->get_class_name( gt_class );
            }

            label_counts[ gt_class ]++;
          }
          else if( data_warning_writer &&
                  std::find(
                    mentioned_warnings.begin(),
                    mentioned_warnings.end(),
                    gt_class ) == mentioned_warnings.end() )
          {
            *data_warning_writer << "Observed class: "
               << gt_class << " not in input label file" << std::endl;

            mentioned_warnings.push_back( gt_class );
          }
        }
      }
    }
  }

  if( label_counts.empty() ) // groundtruth has no classification labels
  {
    // Only 1 class, is okay but inject the classification into the groundtruth
    if( !model_labels || model_labels->size() == 1 )
    {
      std::string label = model_labels ? model_labels->all_class_names()[0] : "object";

      for( auto det_set : train_gt )
      {
        for( auto det : *det_set )
        {
          det->set_type(
            kv::detected_object_type_sptr(
              new kv::detected_object_type( label, 1.0 ) ) );

          label_counts[ label ]++;
        }
      }
      for( auto det_set : validation_gt )
      {
        for( auto det : *det_set )
        {
          det->set_type(
            kv::detected_object_type_sptr(
              new kv::detected_object_type( label, 1.0 ) ) );
        }
      }
    }
    else // Not okay
    {
      std::cout << "Error: input label file contains multiple classes, but supplied "
                << "truth files do not contain the training classes of interest, or "
                << "there was an error reading them from the input annotations."
                << std::endl;

      return EXIT_FAILURE;
    }
  }
  else if( !check_override && model_labels )
  {
    for( auto cls : model_labels->all_class_names() )
    {
      if( label_counts[ cls ] == 0 )
      {
        std::cout << "Error: no entries in groundtruth of class " << cls << std::endl
                  << std::endl
                  << "Optionally set \"check_override\" parameter to ignore this check."
                  << std::endl;

        return EXIT_FAILURE;
      }
    }
  }
  else if( detection_without_label )
  {
    std::cout << "Warning: one or more annotations contain no class label specified"
              << std::endl
              << "Consider checking your groundtruth for consisitency"
              << std::endl;
  }

  if( !model_labels )
  {
    model_labels.reset( new kv::category_hierarchy() );

    int id = 0;

    for( auto label : label_counts )
    {
      model_labels->add_class( label.first, "", id++ );
    }
  }

  // Use GT frames only if enabled
  if( opt_gt_only )
  {
    std::vector< std::string > adj_train_image_fn;
    std::vector< kv::detected_object_set_sptr > adj_train_gt;

    for( unsigned i = 0; i < train_image_fn.size(); ++i )
    {
      if( !train_gt[i]->empty() )
      {
        adj_train_image_fn.push_back( train_image_fn[i] );
        adj_train_gt.push_back( train_gt[i] );
      }
    }

    train_image_fn = adj_train_image_fn;
    train_gt = adj_train_gt;
  }

  // Generate a validation set automatically if enabled
  bool invalid_train_set = false, invalid_validation_set = false, found_any = false;

  if( percent_validation > 0.0 && validation_image_fn.empty() )
  {
    unsigned total_images = train_image_fn.size();

    unsigned total_segment = static_cast< unsigned >( std::min<double>(
      total_images, validation_burst_frame_count / percent_validation) );
    unsigned train_segment = total_segment - validation_burst_frame_count;

    if( total_images <= total_segment )
    {
      total_segment = total_images;
      train_segment = total_images - static_cast< unsigned >( percent_validation * total_images );

      if( total_segment > 1 && train_segment == total_segment )
      {
        train_segment = total_segment - 1;
      }
    }

    bool found_first = false, found_second = false, initial_override = false;
    std::vector< std::string > adj_train_image_fn;
    std::vector< kv::detected_object_set_sptr > adj_train_gt;

    for( unsigned i = 0; i < train_image_fn.size(); ++i )
    {
      // First 2 conditionals are hack to ensure at least 1 truth frame.
      if( !found_first && !train_gt[i]->empty() )
      {
        validation_image_fn.push_back( train_image_fn[i] );
        validation_gt.push_back( train_gt[i] );
        found_first = true;
        found_any = true;
      }
      else if( !found_second && !train_gt[i]->empty() )
      {
        adj_train_image_fn.push_back( train_image_fn[i] );
        adj_train_gt.push_back( train_gt[i] );
        found_second = true;
        initial_override = true;
      }
      else if( initial_override || i % total_segment < train_segment )
      {
        if( initial_override && i % train_segment == 0 )
        {
          initial_override = false;
        }
        adj_train_image_fn.push_back( train_image_fn[i] );
        adj_train_gt.push_back( train_gt[i] );
      }
      else
      {
        validation_image_fn.push_back( train_image_fn[i] );
        validation_gt.push_back( train_gt[i] );
      }
    }

    invalid_validation_set = !found_first;
    invalid_train_set = !found_second;

    train_image_fn = adj_train_image_fn;
    train_gt = adj_train_gt;
  }

  // Backup case for small datasets
  if( percent_validation > 0.0 )
  {
    invalid_validation_set = is_detection_set_empty( validation_gt );

    if( !train_image_fn.empty() &&
       ( validation_image_fn.empty() || invalid_validation_set ) )
    {
      while( train_image_fn.size() > 1 )
      {
        validation_image_fn.push_back( train_image_fn.back() );
        validation_gt.push_back( train_gt.back() );

        train_image_fn.pop_back();
        train_gt.pop_back();

        if( validation_gt.back() && !validation_gt.back()->empty() )
        {
          invalid_validation_set = false;
          break;
        }
      }
    }

    invalid_train_set = is_detection_set_empty( train_gt );
  }

  // After the split, not before: the burst split assigns frames by index
  // ( i % total_segment ), so downsampling first would silently land validation
  // on a different set of frames. Validation is left whole.
  if( downsample > 0 )
  {
    downsample_data( train_image_fn, train_gt, downsample );
  }

  if( targetted_downsample > 0 )
  {
    downsample_data( train_image_fn, train_gt, targetted_downsample,
                     targetted_downsample_string );
  }

  // Final validation checks
  if( !found_any )
  {
    for( const auto& dets : train_gt )
    {
      if( !dets->empty() )
      {
        found_any = true;
        break;
      }
    }

    if( !found_any )
    {
      std::cout << "Error: training set contains no truth detections to use. "
        "Check to make sure you have appropriately formatted inputs." << std::endl;
      return EXIT_FAILURE;
    }
  }

  if( invalid_train_set || invalid_validation_set )
  {
    std::cout << "Error: Either not enough input diversity to train model, "
      "or improperly formatted input supplied." << std::endl;
    return EXIT_FAILURE;
  }

  // Adjust labels
  if( use_labels )
  {
    std::vector< bool > fg_mask = adjust_labels( train_gt,
      model_labels, secondary_frame_labels, hard_negative_categories );

    adjust_labels( train_image_fn, train_gt, fg_mask,
      secondary_downsample, ignore_secondary_burst_count );

    adjust_labels( validation_gt, model_labels, secondary_frame_labels,
      hard_negative_categories );
  }

  // A training that threw is a failed training, even though we keep going to
  // report every model. Remember it so the process exit code says so: returning
  // EXIT_SUCCESS here makes a crashed run indistinguishable from a good one to
  // any caller (shell "set -e", slurm job state, CI), which silently hides
  // failures that took hours of GPU time to produce. The LLM supervisor relies
  // on this too, to know when to restart a run.
  bool training_failed = false;
  bool training_interrupted = false;
  std::vector< std::string > trained_detectors;
  std::vector< std::string > trained_trackers;

  // Run training algorithm(s) - loop through all configs/detectors for multi-model training
  for( unsigned model_idx = 0; model_idx < model_count; ++model_idx )
  {
    // Use model-specific config for multi-model training, otherwise use main config
    kv::config_block_sptr current_config = config;

    if( multi_model_training )
    {
      std::cout << std::endl << "========================================" << std::endl;
      std::cout << "Training model " << ( model_idx + 1 ) << " of " << model_count << std::endl;
      std::cout << "========================================" << std::endl;

      // Reconfigure for this model
      current_config = default_config();

      if( !training_configs.empty() )
      {
        std::string model_config_file = training_configs[ model_idx ];
        std::cout << "Using config: " << model_config_file << std::endl;

        try
        {
          current_config->merge_config( kv::read_config_file( model_config_file ) );
        }
        catch( const std::exception& e )
        {
          std::cerr << "Received exception: " << e.what() << std::endl
                    << "Unable to load configuration file: "
                    << model_config_file << std::endl;
          continue;
        }
      }
      else
      {
        std::string current_detector = training_detectors[ model_idx ];
        std::cout << "Using detector type: " << current_detector << std::endl;
        current_config->set_value( "detector_trainer:type", current_detector );
      }

      if( opt_continue )
      {
        apply_continue_settings( current_config, "detector_trainer" );
      }

      // Apply command line settings override
      apply_settings( current_config, file_settings );
      apply_command_line_setting( current_config, opt_settings );

      // Reinitialize detector trainer for this model
      detector_trainer.reset();
      kv::set_nested_algo_configuration< kv::algo::train_detector >
        ( "detector_trainer", current_config, detector_trainer );
      kv::get_nested_algo_configuration< kv::algo::train_detector >
        ( "detector_trainer", current_config, detector_trainer );

      if( !kv::check_nested_algo_configuration< kv::algo::train_detector >( "detector_trainer", current_config ) )
      {
        std::cout << "Configuration not valid for model " << ( model_idx + 1 ) << std::endl;
        training_failed = true;
        continue;
      }
    }

    std::cout << "Beginning Training Process" << std::endl;
    std::string error;

    // Get the detector type for validation
    std::string detector_type = current_config->get_value< std::string >(
      "detector_trainer:type", "" );

    try
    {
      detector_trainer->add_data_from_disk( model_labels,
        train_image_fn, train_gt, validation_image_fn, validation_gt );

      std::map< std::string, std::string > trainer_output =
        detector_trainer->update_model();

      process_trainer_output( trainer_output, output_directory,
        pipeline_template, output_pipeline_name, detector_type, true, false,
        train_trackers ? tracker_pipeline_template : "",
        train_trackers ? output_tracker_pipeline_name : "" );
    }
    catch( const std::exception& e )
    {
      error = e.what();
    }
    catch( const std::string& str )
    {
      error = str;
    }
    catch( ... )
    {
      error = "unknown fault";
    }

    if( !error.empty() )
    {
      if( error.find( "interupt_handler" ) != std::string::npos ||
          error.find( "KeyboardInterrupt" ) != std::string::npos )
      {
        std::cout << "Finished spooling down run after interrupt" << std::endl << std::endl;
        training_interrupted = true;
        break; // Exit loop on interrupt
      }
      else
      {
        std::cout << "Received exception: " << error << std::endl;
        std::cout << std::endl;
        training_failed = true;
        if( multi_model_training )
        {
          std::cout << "Continuing to next model..." << std::endl << std::endl;
        }
        else
        {
          std::cout << "Shutting down" << std::endl << std::endl;
        }
      }
    }
    else
    {
      // Windowed trainers wrap the network trainer; name both.
      const std::string inner_type = current_config->get_value< std::string >(
        "detector_trainer:" + detector_type + ":trainer:type", "" );
      trained_detectors.push_back(
        inner_type.empty() ? detector_type : detector_type + " (" + inner_type + ")" );

      if( multi_model_training )
      {
        std::cout << "Model " << ( model_idx + 1 ) << " training completed successfully"
                  << std::endl;
      }
    }
  }

  if( multi_model_training )
  {
    std::cout << std::endl << "========================================" << std::endl;
    std::cout << "Multi-model training complete" << std::endl;
    std::cout << "========================================" << std::endl;
  }

  // Tracker training section (optional, runs after detector training if enabled)
  if( train_trackers )
  {
    std::cout << std::endl << "========================================" << std::endl;
    std::cout << "Beginning Tracker Training" << std::endl;
    std::cout << "========================================" << std::endl;

    // Read track groundtruth directly using track_reader
    // Note: Tracker training uses the same groundtruth files but reads them as tracks
    // (with track IDs preserved) rather than as per-frame detections
    std::vector< kv::object_track_set_sptr > train_tracks;
    std::vector< kv::object_track_set_sptr > validation_tracks;

    std::string sequence_manifest_file;
    std::string validation_manifest_file;

    // The data item each track set was read from, so the frames it goes with
    // can be named. A track set is only pushed when a groundtruth file is
    // found and parses, so these indices are not contiguous.
    std::vector< unsigned > train_track_items;
    std::vector< unsigned > validation_track_items;

    auto train_sequences = partition_sequences(item_frame_paths, train_image_fn);
    auto validation_sequences = partition_sequences(item_frame_paths, validation_image_fn);

    // Configure track reader
    kv::set_nested_algo_configuration< kv::algo::read_object_track_set >
      ( "track_reader", config, track_reader );

    if( !track_reader )
    {
      std::cerr << "Error: no track_reader could be configured, so no tracks "
                << "can be read. Set track_reader:type." << std::endl;
      return EXIT_FAILURE;
    }

    if( track_reader )
    {
      // Re-read groundtruth files as tracks for training data
      std::cout << "Reading track groundtruth for training..." << std::endl;

      for( unsigned i = 0; i < all_data.size(); i++ )
      {
        std::string data_item = all_data[i];
        const bool has_training = train_sequences.count[i] > 0;
        const bool has_validation = validation_sequences.count[i] > 0;

        // Find groundtruth file for this data entry
        std::vector< std::string > gt_files;
        bool is_video = ends_with_extension( data_item, video_exts );

        if( is_video && auto_detect_truth )
        {
          std::string video_truth = find_associated_file( data_item, groundtruth_exts[0] );
          if( !video_truth.empty() )
          {
            gt_files.push_back( video_truth );
          }
        }
        else if( !is_video && auto_detect_truth )
        {
          gt_files = find_truth_files( data_item );
        }
        else if( i < all_truth.size() )
        {
          gt_files.push_back( all_truth[i] );
        }

        // Read tracks from each groundtruth file
        for( const auto& gt_file : gt_files )
        {
          try
          {
            track_reader->open( gt_file );

            kv::object_track_set_sptr tracks;
            if( track_reader->read_set( tracks ) && tracks )
            {
              std::cout << "Read " << tracks->size() << " tracks from "
                        << gt_file << std::endl;

              if( has_validation )
              {
                validation_tracks.push_back( tracks );
                validation_track_items.push_back( i );
              }
              if( has_training )
              {
                train_tracks.push_back( tracks );
                train_track_items.push_back( i );
              }
            }

            track_reader->close();
          }
          catch( const std::exception& e )
          {
            std::cerr << "Warning: Could not read tracks from " << gt_file
                      << ": " << e.what() << std::endl;
          }
        }
      }

      std::cout << "Loaded " << train_tracks.size() << " training track sets, "
                << validation_tracks.size() << " validation track sets" << std::endl;

      // The tracker is fit to the output of the detector it runs behind, and a
      // detector is more confident and better placed on frames it trained on
      // than on anything it will see in use. So when this run trained the
      // detector, fit the tracker on the detector's validation split, which it
      // never trained on: that becomes the tracker's training data, the only
      // data its trainers read detections for. The detector's training clips
      // become the tracker's validation data, still used for statistics that
      // do not involve the detector (motion, gaps, track lengths).
      const std::string tracker_split =
        config->get_value< std::string >( "tracker_training_split", "auto" );

      if( tracker_split != "auto" && tracker_split != "validation" &&
          tracker_split != "train" )
      {
        std::cerr << "Error: tracker_training_split must be auto, validation or "
                  << "train, not " << tracker_split << std::endl;
        return EXIT_FAILURE;
      }

      const bool fit_on_validation =
        ( tracker_split == "validation" ||
          ( tracker_split == "auto" && !trained_detectors.empty() ) );

      if( fit_on_validation && validation_tracks.empty() )
      {
        std::cout << "Warning: no validation tracks to fit the tracker on, so it "
                  << "is fit on the detector's training data, where the "
                  << "detector's output is optimistic" << std::endl;
      }
      else if( fit_on_validation )
      {
        std::swap( train_sequences, validation_sequences );
        std::swap( train_tracks, validation_tracks );
        std::swap( train_track_items, validation_track_items );

        std::cout << "Fitting the tracker on the detector's validation split ("
                  << train_tracks.size() << " track sets); its "
                  << validation_tracks.size() << " training track sets are the "
                  << "tracker's validation data" << std::endl;
      }

      // Every tracker estimator falls back to its compiled-in defaults when it
      // has no data, so an empty read here yields a parameter file that is
      // indistinguishable from an untrained one. Fail instead.
      if( train_tracks.empty() )
      {
        std::cerr << "Error: no tracks were read from the groundtruth. Tracker "
                  << "training needs groundtruth with track ids; check "
                  << "track_reader:type and that the groundtruth files parse."
                  << std::endl;
        return EXIT_FAILURE;
      }

      // Write the frame-to-track-set association out for the trainers. Each
      // line gives a track set, the range of the flat frame list that belongs
      // to it, and the data item it came from. A track set whose item
      // contributed no frames gets a count of zero rather than being dropped,
      // so the line numbers still line up with the track set indices the
      // trainer sees.
      auto write_manifest =
        [&]( const std::string& path,
             const std::vector< unsigned >& track_items,
             const sequence_frames& sequences ) -> bool
      {
        // output_directory need not exist yet -- the trainers create their
        // own -- and an ofstream into a missing directory just fails
        const std::string parent =
          viame::filename_path( path );

        if( !parent.empty() &&
            !viame::file_is_directory( parent ) )
        {
          viame::make_directory( parent );
        }

        std::ofstream manifest( path );

        if( !manifest )
        {
          std::cerr << "Warning: could not write " << path << std::endl;
          return false;
        }

        manifest << "# viame tracker training sequence manifest v1"
                 << std::endl;
        manifest << "# track_set first_frame frame_count source" << std::endl;

        for( size_t set = 0; set < track_items.size(); set++ )
        {
          const unsigned item = track_items[ set ];
          const size_t first = sequences.first[item];
          const size_t count = sequences.count[item];

          manifest << set << " " << first << " " << count << " "
                   << all_data[ item ] << std::endl;
        }

        return true;
      };

      // output_directory defaults to empty, meaning the working directory
      const std::string manifest_dir =
        ( output_directory.empty() ? std::string( "." ) : output_directory );

      sequence_manifest_file =
        append_path( manifest_dir, "train_sequence_manifest.txt" );

      if( !write_manifest( sequence_manifest_file, train_track_items, train_sequences ) )
      {
        sequence_manifest_file.clear();
      }

      if( !validation_track_items.empty() )
      {
        validation_manifest_file =
          append_path( manifest_dir, "validation_sequence_manifest.txt" );

        if( !write_manifest( validation_manifest_file,
                             validation_track_items, validation_sequences ) )
        {
          validation_manifest_file.clear();
        }
      }
    }
    else
    {
      std::cout << "Warning: No track reader configured, tracker training may fail"
                << std::endl;
    }

    // A tracker's parameters describe the detector it runs behind: which of
    // its scores are real objects and how far its boxes land from the truth.
    // The groundtruth cannot answer either, every annotation scores 1.0, and
    // trainers fit from it alone all fall back to the same fixed thresholds.
    // So the trainers always get a detector's output over the training
    // frames: the run's computed_detections when it sets one for a tracker,
    // otherwise this run's trained detector, or tracker_detection_pipeline.
    std::string tracker_detections_dir;
    bool tracker_detections_missing = false;

    for( const auto& tracker : training_trackers )
    {
      if( config->get_value< std::string >(
            "tracker_trainer:" + tracker + ":computed_detections", "" ).empty() )
      {
        tracker_detections_missing = true;
      }
    }

    if( tracker_detections_missing && !training_interrupted )
    {
      std::string detection_pipeline =
        config->get_value< std::string >( "tracker_detection_pipeline", "" );

      if( detection_pipeline.empty() && !trained_detectors.empty() &&
          !opt_emb_pipe && !pipeline_template.empty() )
      {
        detection_pipeline = output_directory.empty()
          ? output_pipeline_name
          : append_path( output_directory, output_pipeline_name );
      }

      int written = -1;

      if( detection_pipeline.empty() || !does_file_exist( detection_pipeline ) )
      {
        std::cerr << "Error: tracker training needs a detector's output over "
                  << "the training frames, and this run has no detector to "
                  << "produce it. Train a detector in the same run, set "
                  << "tracker_detection_pipeline to a detection pipeline, or "
                  << "set tracker_trainer:<type>:computed_detections." << std::endl;
      }
      else
      {
        tracker_detections_dir = config->get_value< std::string >(
          "tracker_detections_directory", "tracker_detections" );

        // The trainers read detections for their training sequences only,
        // through the training manifest
        written = write_tracker_detections( detection_pipeline, all_data,
          { &train_sequences }, tracker_detections_dir, frame_rate );

        if( written == 0 )
        {
          std::cerr << "Error: no training sequence had frames to run the "
                    << "detector over" << std::endl;
        }
      }

      if( written <= 0 )
      {
        // Not a fall back to the groundtruth: that tracker would ship with
        // parameters that say nothing about the detector it runs behind. A
        // detector trained in this run is still delivered without one.
        tracker_detections_dir.clear();
        training_trackers.clear();

        if( trained_detectors.empty() )
        {
          training_failed = true;
        }
        else
        {
          std::cerr << "Not training a tracker; the trained detector is kept"
                    << std::endl;
        }
      }
    }

    // Train each specified tracker
    for( unsigned tracker_idx = 0; tracker_idx < training_trackers.size(); ++tracker_idx )
    {
      std::string current_tracker = training_trackers[ tracker_idx ];
      std::cout << std::endl << "Training tracker: " << current_tracker << std::endl;

      // Merge the run's config so one -c file can carry detector and tracker
      kv::config_block_sptr tracker_config = default_config();

      // Pipeline template for this tracker. The run-level one, unless this
      // tracker's packaged config (used when there is no -c) names its own
      // and the command line did not set one -- with several trackers the
      // run-level value comes from the first tracker's packaged config only.
      std::string current_template = tracker_pipeline_template;
      std::string current_pipeline_name = output_tracker_pipeline_name;

      // With no -c the run has no tracker settings at all, which is the form
      // every tracker example documents. Pull in the packaged config for this
      // tracker so that form works. Merged before the run's config, so an
      // explicit -c still overrides it, and only consulted when there is no -c
      // to override it with.
      if( training_configs.empty() )
      {
        const std::string packaged =
          find_packaged_config( "train_tracker_" + current_tracker + ".conf" );

        if( !packaged.empty() )
        {
          try
          {
            kv::config_block_sptr packaged_config =
              kv::read_config_file( packaged );
            tracker_config->merge_config( packaged_config );
            std::cout << "Using packaged config " << packaged << std::endl;

            const auto set_on_command_line = [&]( const std::string& key )
            {
              for( const auto& setting : opt_settings )
              {
                if( setting.compare( 0, key.size() + 1, key + "=" ) == 0 )
                {
                  return true;
                }
              }
              return false;
            };

            // The first tracker's packaged values are already the run-level
            // ones (merged into the main config above).
            if( tracker_idx > 0 &&
                packaged_config->has_value( "tracker_pipeline_template" ) &&
                !set_on_command_line( "tracker_pipeline_template" ) )
            {
              current_template = packaged_config->get_value< std::string >(
                "tracker_pipeline_template" );
            }

            if( tracker_idx > 0 &&
                packaged_config->has_value( "output_tracker_pipeline_name" ) &&
                !set_on_command_line( "output_tracker_pipeline_name" ) )
            {
              current_pipeline_name = packaged_config->get_value< std::string >(
                "output_tracker_pipeline_name" );
            }
          }
          catch( const std::exception& e )
          {
            std::cerr << "Warning: could not read " << packaged << ": "
                      << e.what() << std::endl;
          }
        }
      }

      tracker_config->merge_config( config );
      tracker_config->set_value( "tracker_trainer:type", current_tracker );

      // Tell the trainer where the frame-to-track-set association is. Set
      // before the command line overrides so a run can still point it
      // elsewhere or switch it off with an empty value.
      if( !sequence_manifest_file.empty() )
      {
        tracker_config->set_value(
          "tracker_trainer:" + current_tracker + ":sequence_manifest",
          sequence_manifest_file );
      }

      if( !validation_manifest_file.empty() )
      {
        tracker_config->set_value(
          "tracker_trainer:" + current_tracker + ":validation_manifest",
          validation_manifest_file );
      }

      // Before the command line overrides, which may still point a tracker
      // at its own detections
      if( !tracker_detections_dir.empty() )
      {
        tracker_config->set_value(
          "tracker_trainer:" + current_tracker + ":computed_detections",
          tracker_detections_dir );
      }

      if( opt_continue )
      {
        apply_continue_settings( tracker_config, "tracker_trainer" );
      }

      // Apply command line settings override
      apply_settings( tracker_config, file_settings );
      apply_command_line_setting( tracker_config, opt_settings );

      kv::set_nested_algo_configuration< kv::algo::train_tracker >
        ( "tracker_trainer", tracker_config, tracker_trainer );
      kv::get_nested_algo_configuration< kv::algo::train_tracker >
        ( "tracker_trainer", tracker_config, tracker_trainer );

      if( !kv::check_nested_algo_configuration< kv::algo::train_tracker >( "tracker_trainer", tracker_config ) )
      {
        std::cout << "Configuration not valid for tracker: " << current_tracker << std::endl;
        training_failed = true;
        continue;
      }

      std::string error;

      try
      {
        tracker_trainer->add_data_from_disk( model_labels,
          train_sequences.images, train_tracks, validation_sequences.images, validation_tracks );

        std::map< std::string, std::string > trainer_output =
          tracker_trainer->update_model();

        process_trainer_output( trainer_output, output_directory,
          current_template, current_pipeline_name,
          current_tracker, false, true );
      }
      catch( const std::exception& e )
      {
        error = e.what();
      }
      catch( const std::string& str )
      {
        error = str;
      }
      catch( ... )
      {
        error = "unknown fault";
      }

      if( !error.empty() )
      {
        if( error.find( "interupt_handler" ) != std::string::npos ||
            error.find( "KeyboardInterrupt" ) != std::string::npos )
        {
          std::cout << "Finished spooling down run after interrupt" << std::endl << std::endl;
          training_interrupted = true;
          break;
        }
        else
        {
          std::cout << "Received exception: " << error << std::endl;
          std::cout << std::endl;
          training_failed = true;
        }
      }
      else
      {
        trained_trackers.push_back( current_tracker );
        std::cout << "Tracker training completed successfully" << std::endl;
      }
    }

    std::cout << std::endl << "========================================" << std::endl;
    std::cout << "Tracker training complete" << std::endl;
    std::cout << "========================================" << std::endl;
  }

  std::string test_results_dir;

  // Validation items are the tail of all_data from the manual pivot; frames
  // auto-split from training data are not held out as whole items.
  std::vector< std::string > validation_data, validation_truth;

  if( validation_sequence_pivot >= 0 )
  {
    for( size_t i = validation_sequence_pivot; i < all_data.size(); ++i )
    {
      validation_data.push_back( all_data[i] );
      validation_truth.push_back( i < all_truth.size() ? all_truth[i] : std::string() );
    }
  }

  // Before evaluation, so the evaluation runs the pipeline as it ships
  if( bundle_dependencies && !training_failed && !training_interrupted )
  {
    bundle_output_pipelines( output_directory );
  }

  if( ( !validation_data.empty() || !test_data.empty() ) &&
      !training_failed && !training_interrupted )
  {
    if( opt_emb_pipe || pipeline_template.empty() )
    {
      std::cout << "Model evaluation needs a runnable pipeline; skipping it" << std::endl;
    }
    else
    {
      split_evaluation_inputs eval;
      eval.pipeline = output_directory.empty()
        ? output_pipeline_name
        : append_path( output_directory, output_pipeline_name );
      eval.output_directory = output_directory.empty() ? std::string( "." ) : output_directory;
      eval.labels_file = label_fn;
      eval.default_frame_rate = frame_rate;
      eval.frame_count = evaluation_frame_count;
      eval.image_exts = image_exts;
      eval.video_exts = video_exts;
      eval.groundtruth_exts = groundtruth_exts;

      if( !validation_data.empty() )
      {
        eval.split = "validation";
        eval.data = validation_data;
        eval.truth = validation_truth;
        evaluate_split( eval );
      }

      if( !test_data.empty() )
      {
        eval.split = "test";
        eval.data = test_data;
        eval.truth = test_truth;
        test_results_dir = evaluate_split( eval );
      }
    }
  }

  if( ( !trained_detectors.empty() || !trained_trackers.empty() ) &&
      !training_interrupted )
  {
    model_card_inputs card;
    card.output_directory = output_directory.empty() ? std::string( "." ) : output_directory;
    card.detector_types = trained_detectors;
    card.tracker_types = trained_trackers;
    card.detector_pipeline = trained_detectors.empty() ? std::string() : output_pipeline_name;
    card.tracker_pipeline = trained_trackers.empty() ? std::string() : output_tracker_pipeline_name;
    card.config_file = opt_config;
    card.init_weights = opt_init_weights;

    // No --init-weights: report the seed the config itself named, if any.
    if( card.init_weights.empty() )
    {
      for( const auto& key : config->available_values() )
      {
        const bool is_seed =
          ( key.size() >= 10 && key.compare( key.size() - 10, 10, "seed_model" ) == 0 ) ||
          ( key.size() >= 12 && key.compare( key.size() - 12, 12, "seed_weights" ) == 0 );
        const std::string value =
          is_seed ? config->get_value< std::string >( key, "" ) : std::string();

        if( !value.empty() && does_file_exist( value ) )
        {
          card.init_weights = value;
          break;
        }
      }
    }
    card.gt_frames_only = opt_gt_only;
    card.labels = model_labels;
    card.items = all_data;
    for( const auto& frames : item_frame_paths )
    {
      card.item_frame_counts.push_back( frames.size() );
    }
    if( validation_sequence_pivot >= 0 )
    {
      for( size_t i = validation_sequence_pivot; i < all_data.size(); ++i )
      {
        card.validation_items.insert( i );
      }
    }
    card.test_items = test_data;
    card.train_frames = train_image_fn;
    card.train_truth = train_gt;
    card.validation_frames = validation_image_fn;
    card.validation_truth = validation_gt;
    card.validation_auto_selected = validation_sequence_pivot < 0 && !validation_image_fn.empty();
    card.validation_percent = percent_validation;
    card.test_results_dir = test_results_dir;

    write_model_card( card );
  }

  if( !output_file.empty() && !training_failed && !training_interrupted &&
      ( !trained_detectors.empty() || !trained_trackers.empty() ) )
  {
    if( create_zip_from_folder( output_file, output_directory ) )
    {
      std::cout << "Created model pack " << output_file << std::endl;
      filesystem::remove_all( output_directory );
    }
    else
    {
      std::cout << "Unable to create " << output_file << "; the trained files remain in "
                << output_directory << std::endl;
      training_failed = true;
    }
  }

  return training_failed ? EXIT_FAILURE : EXIT_SUCCESS;
}

} // namespace tools
} // namespace viame
