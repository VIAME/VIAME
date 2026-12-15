/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#include "utilities_training.h"
#include <viame/utilities/utilities_file.h>

#include <viame/algorithm_framework/util/file_system.h>

#include <viame/pipeline_framework/process_exception.h>
#include <viame/pipeline_framework/adapters/adapter_types.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <cctype>
#include <cstdlib>

#if WIN32 || ( __cplusplus >= 201703L && __has_include(<filesystem>) )
  #include <filesystem>
  namespace filesystem = std::filesystem;
#elif __has_include(<experimental/filesystem>)
  #include <experimental/filesystem>
  namespace filesystem = std::experimental::filesystem;
#endif

namespace viame {

// =============================================================================
// Training sequence utilities
// =============================================================================

sequence_frames partition_sequences(
  const std::vector< std::vector< std::string > >& sources,
  const std::vector< std::string >& selected )
{
  std::map< std::string, std::size_t > owner;
  for( std::size_t i = 0; i < sources.size(); ++i )
  {
    for( const auto& file : sources[i] )
    {
      const auto entry = owner.emplace( file, i );
      if( !entry.second && entry.first->second != i )
      {
        throw std::runtime_error(
          "Frame belongs to multiple training sequences: " + file );
      }
    }
  }
  std::vector< std::vector< std::string > > grouped( sources.size() );
  for( const auto& file : selected )
  {
    auto it = owner.find( file );
    if( it == owner.end() )
    {
      throw std::runtime_error( "Frame has no training sequence: " + file );
    }
    grouped[it->second].push_back( file );
  }
  sequence_frames result;
  for( const auto& group : grouped )
  {
    result.first.push_back( result.images.size() );
    result.count.push_back( group.size() );
    result.images.insert( result.images.end(), group.begin(), group.end() );
  }
  return result;
}

// =============================================================================
// Detection set utilities
// =============================================================================

bool is_detection_set_empty( const std::vector< kv::detected_object_set_sptr >& sets )
{
  for( const auto& set : sets )
  {
    if( set && !set->empty() )
    {
      return false;
    }
  }
  return true;
}

void correct_manual_annotations( kv::detected_object_set_sptr dos )
{
  if( !dos )
  {
    return;
  }

  for( kv::detected_object_sptr do_sptr : *dos )
  {
    if( do_sptr->confidence() < 0.0 )
    {
      do_sptr->set_confidence( 1.0 );
    }

    kv::bounding_box_d do_box = do_sptr->bounding_box();

    if( do_box.min_x() > do_box.max_x() )
    {
      do_box = kv::bounding_box_d(
        do_box.max_x(), do_box.min_y(), do_box.min_x(), do_box.max_y() );
    }
    if( do_box.min_y() > do_box.max_y() )
    {
      do_box = kv::bounding_box_d(
        do_box.min_x(), do_box.max_y(), do_box.max_x(), do_box.min_y() );
    }

    do_sptr->set_bounding_box( do_box );

    if( do_sptr->type() )
    {
      kv::detected_object_type_sptr type_sptr = do_sptr->type();

      std::string top_category;
      double top_score;

      type_sptr->get_most_likely( top_category, top_score );

      if( top_score < 0.0 )
      {
        type_sptr->set_score( top_category, 1.0 );
        do_sptr->set_type( type_sptr );
      }
    }
  }
}

kv::detected_object_set_sptr
adjust_to_full_frame( const kv::detected_object_set_sptr dos,
                      unsigned width, unsigned height )
{
  if( !dos )
  {
    return dos;
  }

  bool adj_required = false;

  for( auto det : *dos )
  {
    if( det &&
        ( det->bounding_box().min_x() != 0 ||
          det->bounding_box().min_y() != 0 ||
          det->bounding_box().width() != width ||
          det->bounding_box().height() != height ) )
    {
      adj_required = true;
    }
  }

  if( !adj_required )
  {
    return dos;
  }

  kv::detected_object_set_sptr output =
    std::make_shared< kv::detected_object_set >();

  kv::bounding_box_d ff_box( 0, 0, width, height );

  std::map< std::string, int > obs_labels;

  for( auto det : *dos )
  {
    std::string label;
    double score;

    if( det->type() )
    {
      det->type()->get_most_likely( label, score );
    }

    obs_labels[ label ]++;

    if( obs_labels[ label ] > 1 )
    {
      continue;
    }

    det->set_bounding_box( ff_box );

    output->add( det );
  }

  return output;
}

// =============================================================================
// Label adjustment utilities
// =============================================================================

bool adjust_labels( kv::detected_object_set_sptr input,
                    kv::category_hierarchy_sptr cats_to_use,
                    const std::unordered_set< std::string >& background,
                    const std::unordered_set< std::string >& also_keep )
{
  if( !input )
  {
    return false;
  }

  if( cats_to_use )
  {
    std::unordered_set< std::string > frame_cats;

    // Remove detections not present in labels and use synonym table to update labels
    input->filter( [&frame_cats, cats_to_use, &also_keep]( kv::detected_object_sptr& det )
    {
      if( !det || !det->type() )
      {
        return true;
      }

      std::string cat, new_cat;
      double score;

      det->type()->get_most_likely( cat, score );

      if( !cats_to_use->has_class_name( cat ) )
      {
        // Keep hard negatives unmodified
        if( also_keep.count( cat ) )
        {
          frame_cats.insert( cat );
          return false;
        }
        return true;
      }

      new_cat = cats_to_use->get_class_name( cat );
      if( new_cat != cat )
      {
        det->set_type(
          std::make_shared< kv::detected_object_type >(
            new_cat, score ) );
      }
      frame_cats.insert( new_cat );
      return false;
    } );

    if( !background.empty() )
    {
      // Are any FG more important categories present on frame
      bool has_fg = false;
      for( auto lbl : frame_cats )
      {
        if( background.count( lbl ) == 0 )
        {
          has_fg = true;
          break;
        }
      }

      // Remove background categories
      if( has_fg )
      {
        input->filter( [background]( kv::detected_object_sptr& det )
        {
          std::string cat;
          det->type()->get_most_likely( cat );
          return background.count( cat );
        } );
      }

      frame_cats.clear();

      // Remove duplicates if present
      input->filter( [&frame_cats]( kv::detected_object_sptr& det )
      {
        std::string cat;
        det->type()->get_most_likely( cat );
        if( frame_cats.count( cat ) )
        {
          return true;
        }
        frame_cats.insert( cat );
        return false;
      } );

      return has_fg;
    }
  }
  return !input->empty();
}

std::vector< bool >
adjust_labels( std::vector< kv::detected_object_set_sptr >& input,
               kv::category_hierarchy_sptr cats_to_use,
               const std::unordered_set< std::string >& background,
               const std::unordered_set< std::string >& also_keep )
{
  std::vector< bool > fg_mask;

  for( auto set : input )
  {
    fg_mask.push_back( adjust_labels( set, cats_to_use, background, also_keep ) );
  }

  return fg_mask;
}

void adjust_labels( std::vector< std::string >& input_files,
                    std::vector< kv::detected_object_set_sptr >& input_dets,
                    const std::vector< bool >& fg_mask,
                    unsigned background_ds_rate,
                    unsigned background_skip_count )
{
  if( !background_ds_rate && !background_skip_count )
  {
    return;
  }

  std::vector< bool > to_remove( fg_mask.size(), false );
  unsigned since_last_fg = 0, bg_counter = 0;

  for( unsigned i = 0; i < input_files.size(); i++ )
  {
    if( fg_mask[i] )
    {
      since_last_fg = 0;
    }
    else if( !input_dets[i] || input_dets[i]->empty() )
    {
      to_remove[i] = true;
    }
    else
    {
      if( ( background_ds_rate && bg_counter % background_ds_rate != 0 ) ||
          ( background_skip_count && since_last_fg < background_skip_count ) )
      {
        to_remove[i] = true;
      }

      bg_counter++;
      since_last_fg++;
    }
  }

  conditional_remove( input_files, to_remove );
  conditional_remove( input_dets, to_remove );
}

// =============================================================================
// Downsampling utilities
// =============================================================================

void downsample_data( std::vector< std::string >& input_files,
                      std::vector< kv::detected_object_set_sptr >& input_dets,
                      double downsample_factor,
                      const std::string& substr )
{
  if( !downsample_factor || downsample_factor == 1.0 || input_files.empty() )
  {
    return;
  }

  if( downsample_factor < 1.0 )
  {
    downsample_factor = 1.0 / downsample_factor;
  }

  double counter = 1.0;

  std::vector< std::string > original_files = input_files;
  std::vector< kv::detected_object_set_sptr > original_dets = input_dets;

  input_files.clear();
  input_dets.clear();

  for( unsigned i = 0; i < original_files.size(); i++ )
  {
    if( !substr.empty() && original_files[i].find( substr ) == std::string::npos )
    {
      input_files.push_back( original_files[i] );
      input_dets.push_back( original_dets[i] );
      continue;
    }

    counter = counter + 1.0;

    if( counter >= downsample_factor )
    {
      counter -= downsample_factor;

      input_files.push_back( original_files[i] );
      input_dets.push_back( original_dets[i] );
    }
  }
}

// =============================================================================
// Embedded pipeline utilities
// =============================================================================

pipeline_t load_embedded_pipeline( const std::string& pipeline_filename )
{
  std::unique_ptr< viame::embedded_pipeline > external_pipeline;

  if( !pipeline_filename.empty() )
  {
    auto dir = filesystem::path( pipeline_filename ).parent_path();

    std::unique_ptr< viame::embedded_pipeline > new_pipeline =
      std::unique_ptr< viame::embedded_pipeline >( new viame::embedded_pipeline() );

    std::ifstream pipe_stream;
    pipe_stream.open( pipeline_filename, std::ifstream::in );

    if( !pipe_stream )
    {
      throw viame::pipeline::invalid_configuration_exception( "viame",
        "Unable to open pipeline file: " + pipeline_filename );
    }

    try
    {
      new_pipeline->build_pipeline( pipe_stream, dir.string() );
      new_pipeline->start();
    }
    catch( const std::exception& e )
    {
      throw viame::pipeline::invalid_configuration_exception( "viame", e.what() );
    }

    external_pipeline = std::move( new_pipeline );
    pipe_stream.close();
  }

  return external_pipeline;
}

bool run_pipeline_on_image( pipeline_t& pipe,
                            const std::string& pipe_file,
                            const std::string& input_name,
                            const std::string& output_name )
{
  viame::adapter::adapter_data_set_t ids =
    viame::adapter::adapter_data_set::create();

  ids->add_value( "input_file_name", input_name );

  ids->add_value( "output_file_name", output_name );

  if( file_contains_string( pipe_file, "output_file_name2" ) )
  {
    ids->add_value( "output_file_name2", add_aux_ext( output_name, 1 ) );
  }

  if( file_contains_string( pipe_file, "output_file_name3" ) )
  {
    ids->add_value( "output_file_name3", add_aux_ext( output_name, 2 ) );
  }

  pipe->send( ids );

  auto const& ods = pipe->receive();

  if( ods->is_end_of_data() )
  {
    throw std::runtime_error( "Pipeline terminated unexpectedly" );
  }

  auto const& success_flag = ods->find( "success_flag" );

  return success_flag->second->get_datum< bool >();
}

// =============================================================================
// Augmentation utilities
// =============================================================================

std::string get_augmented_filename( const std::string& name,
                                    const std::string& subdir,
                                    const std::string& output_dir,
                                    const std::string& ext )
{
  std::string file_name =
    viame::filename_name( name );

  std::size_t last_index = file_name.find_last_of( "." );
  std::string file_name_no_ext = file_name.substr( 0, last_index );

  std::vector< std::string > full_path;

  full_path.push_back( "" );

  if( output_dir.empty() )
  {
    full_path.push_back( filesystem::temp_directory_path().string() );
  }
  else
  {
    full_path.push_back( output_dir );
  }

  if( !subdir.empty() )
  {
    full_path.push_back( subdir );
  }
  full_path.push_back( file_name_no_ext + ext );

  std::string mod_path = viame::join_path( full_path );
  return mod_path;
}

// =============================================================================
// Video frame extraction
// =============================================================================

namespace {

// Whether a .pipe file declares a process of the given name. Used so that
// extractors which carry no track_reader are left untouched by the groundtruth
// wiring below.
bool pipeline_declares_process( const std::string& pipeline_filename,
                                const std::string& process_name )
{
  std::ifstream in( pipeline_filename, std::ifstream::in );

  if( !in )
  {
    return false;
  }

  std::string line;

  while( std::getline( in, line ) )
  {
    if( line.find( process_name ) != std::string::npos )
    {
      return true;
    }
  }

  return false;
}

} // end anonymous namespace

std::vector< std::string >
extract_video_frames( const std::string& video_filename,
                      const std::string& pipeline_filename,
                      double frame_rate,
                      const std::string& output_directory,
                      bool skip_extract_if_exists,
                      unsigned max_frame_count,
                      const std::string& reader_type,
                      const std::string& output_subdir,
                      bool preserve_bit_depth,
                      const std::string& groundtruth_file,
                      const std::string& frame_format,
                      double source_frame_rate )
{
  std::cout << "Extracting frames from " << video_filename
            << " at rate " << frame_rate << std::endl;

  std::vector< std::string > output;

  std::string subdir =
    ( output_subdir.empty() ? get_filename_no_path( video_filename )
                            : output_subdir );
  std::string output_dir = append_path( output_directory, subdir );
  // Bit-depth-preserving extraction has to stay lossless: that path exists to
  // hand percentile normalization the raw 16-bit data, which a JPEG would
  // quantize away.
  std::string frame_ext = frame_format;

  if( frame_ext.empty() || preserve_bit_depth )
  {
    frame_ext = "png";
  }

  if( frame_ext[0] == '.' )
  {
    frame_ext = frame_ext.substr( 1 );
  }

  for( auto& c : frame_ext )
  {
    c = static_cast< char >( std::tolower( static_cast< unsigned char >( c ) ) );
  }

  std::string output_path =
    append_path( output_dir, "frame%06d." + frame_ext );
  // A target of 0 or less keeps every frame: -1 disables the downsampler.
  std::string frame_rate_str = std::to_string( frame_rate > 0.0 ? frame_rate : -1.0 );

  if( !skip_extract_if_exists )
  {
    if( does_folder_exist( output_dir ) )
    {
      filesystem::remove_all( output_dir );
    }

    if( !create_folder( output_dir ) )
    {
      std::cout << "Error: Unable to create folder: " << output_dir << std::endl;
      return output;
    }
  }

  std::string cmd = "viame";

#ifdef WIN32
  cmd = cmd + ".exe";
#endif

  cmd = cmd + " runner " + add_quotes( pipeline_filename ) + " ";
  cmd = cmd + "-s input:video_filename=" + add_quotes( video_filename ) + " ";
  cmd = cmd + "-s input:video_reader:type=" + reader_type + " ";
  cmd = cmd + "-s downsampler:target_frame_rate=" + frame_rate_str + " ";
  cmd = cmd + "-s image_writer:file_name_template=" + add_quotes( output_path ) + " ";

  // An image list has no rate of its own: the reader reports 1 / frame_time,
  // so give it the sequence's real rate for time-based filters downstream.
  if( reader_type == "image_list" && source_frame_rate > 0.0 )
  {
    cmd = cmd + "-s input:frame_time=" + std::to_string( 1.0 / source_frame_rate ) + " ";
  }

  // Write extracted frames with the OpenCV image_io. The vxl writer corrupts
  // the heap over long runs (the same failure that crashes the chip writer),
  // producing malformed frames that later crash the trainer. Skipped when
  // preserving bit depth, which the vxl path handles for >8-bit imagery.
  if( !preserve_bit_depth )
  {
    cmd = cmd + "-s image_writer:image_writer:type=ocv ";
  }

  // filter_default.pipe (the default video_extractor) wires a track_reader into
  // the frame flow with file_name defaulting to the "[INSERT_ME]" placeholder;
  // without a real path it throws "Path does not exist" and no frames are ever
  // written (the video silently drops out of training). Point it at the clip's
  // groundtruth so extraction -- and the downsampled track output -- succeed.
  // Guarded on the pipeline actually declaring a track_reader, so extractors
  // without one are unaffected.
  if( !groundtruth_file.empty() &&
      viame::file_is_regular( groundtruth_file ) &&
      pipeline_declares_process( pipeline_filename, "track_reader" ) )
  {
    cmd = cmd + "-s track_reader:file_name=" + add_quotes( groundtruth_file ) + " ";
  }

  // The default extractor's track_writer defaults to a relative
  // computed_tracks.csv, which lands in the caller's CWD and is clobbered by
  // concurrent extractions. Keep it beside the clip's frame folder instead
  // (not inside it: the frame list below picks up every file in output_dir).
  if( pipeline_declares_process( pipeline_filename, "track_writer" ) )
  {
    cmd = cmd + "-s track_writer:file_name="
              + add_quotes( append_path( output_directory,
                                         subdir + "_tracks.csv" ) ) + " ";
  }

  if( max_frame_count > 0 && reader_type == "vidl_ffmpeg" )
  {
    cmd = cmd + "-s input:video_reader:vidl_ffmpeg:stop_after_frame="
              + std::to_string( max_frame_count );
  }

  // Preserve the source bit depth: disable the image_list reader's force-to-byte
  // so percentile-normalization and other bit-depth-sensitive augmentations see
  // the raw 16-bit/float data.
  if( preserve_bit_depth )
  {
    cmd = cmd + "-s input:video_reader:image_list:image_reader:vxl:"
                "force_byte=false ";
    cmd = cmd + "-s input:video_reader:image_list:image_reader:"
                "add_timestamp_from_filename:image_reader:vxl:force_byte=false ";
  }

  if( !skip_extract_if_exists ||
      ( !does_folder_exist( output_dir ) && create_folder( output_dir ) ) ||
      folder_contains_less_than_n_files( output_dir, 3 ) )
  {
    std::system( cmd.c_str() );
  }

  // Record the frames' rate beside them so trainers can convert time offsets
  // to frame offsets: the target rate, or the source's when every frame is kept.
  const double output_rate = ( frame_rate > 0.0 ? frame_rate : source_frame_rate );

  if( output_rate > 0.0 )
  {
    std::ofstream rate_stream(
      append_path( output_directory, subdir + "_frame_rate.txt" ).c_str() );
    rate_stream << output_rate << std::endl;
  }

  list_files_in_folder( output_dir, output );
  return output;
}

std::vector< std::string >
augment_image_sequence( const std::vector< std::string >& image_files,
                        const std::string& pipeline_filename,
                        const std::string& output_directory,
                        const std::string& output_subdir,
                        bool skip_if_exists,
                        bool preserve_bit_depth,
                        const std::string& frame_format,
                        double frame_rate )
{
  std::vector< std::string > output;

  if( image_files.empty() )
  {
    return output;
  }

  std::string output_dir = append_path( output_directory, output_subdir );

  if( skip_if_exists && does_folder_exist( output_dir ) &&
      !folder_contains_less_than_n_files( output_dir, 3 ) )
  {
    list_files_in_folder( output_dir, output );
    std::sort( output.begin(), output.end() );
    return output;
  }

  // Keep the list file outside output_dir, which extract_video_frames wipes.
  std::string list_file =
    append_path( output_directory, output_subdir + "_input_list.txt" );

  {
    std::ofstream list_stream( list_file.c_str() );

    if( !list_stream )
    {
      std::cout << "Error: Unable to write image list: " << list_file << std::endl;
      return output;
    }

    for( unsigned i = 0; i < image_files.size(); ++i )
    {
      list_stream << image_files[i] << std::endl;
    }
  }

  // No downsampling (target -1): one augmented frame per input, in order.
  output = extract_video_frames( list_file, pipeline_filename, -1.0,
    output_directory, false, 0, "image_list", output_subdir, preserve_bit_depth,
    "", frame_format, frame_rate );

  filesystem::remove( list_file );

  std::sort( output.begin(), output.end() );
  return output;
}

} // end namespace viame
