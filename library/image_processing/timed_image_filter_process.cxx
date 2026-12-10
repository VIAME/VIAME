/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/**
 * \file
 * \brief Image filter whose temporal window is given in seconds
 */

#include "timed_image_filter_process.h"

#include <viame/pipeline_framework/type_traits.h>
#include <viame/pipeline_framework/process_exception.h>

#include <viame/algorithm_framework/algo/image_filter.h>
#include <viame/core_types/image_container.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>


namespace viame
{

namespace core
{

create_algorithm_name_config_trait( filter );

create_config_trait( window_seconds, double, "1.0",
  "Length of the filter's temporal window in seconds" );

create_config_trait( window_key, std::string, "window_size",
  "Filter config entry that receives the window length in frames" );

create_config_trait( frame_rate, double, "5.0",
  "Frame rate assumed when neither the frame_rate port nor "
  "VIAME_PIPELINE_FRAME_RATE gives one" );

//------------------------------------------------------------------------------
// Private implementation class
class timed_image_filter_process::priv
{
public:
  double m_window_seconds = 1.0;
  std::string m_window_key = "window_size";
  double m_frame_rate = 5.0;

  viame::algo::image_filter_sptr m_filter;
};

// =============================================================================

timed_image_filter_process
::timed_image_filter_process( viame::config_block_sptr const& config )
  : process( config ),
    d( new timed_image_filter_process::priv() )
{
  make_ports();
  make_config();
}


timed_image_filter_process
::~timed_image_filter_process()
{
}


// -----------------------------------------------------------------------------
void
timed_image_filter_process
::_configure()
{
  d->m_window_seconds = config_value_using_trait( window_seconds );
  d->m_window_key = config_value_using_trait( window_key );
  d->m_frame_rate = config_value_using_trait( frame_rate );

  if( d->m_window_seconds <= 0.0 )
  {
    VITAL_THROW( viame::pipeline::invalid_configuration_exception, name(),
                 "window_seconds must be positive" );
  }
}


// -----------------------------------------------------------------------------
void
timed_image_filter_process
::_step()
{
  auto input = grab_from_port_using_trait( image );

  if( !d->m_filter )
  {
    // The rate arrives once, on the first frame, followed by a complete datum.
    double rate = -1.0;

    if( has_input_port_edge_using_trait( frame_rate ) )
    {
      auto port_info = peek_at_port_using_trait( frame_rate );

      if( port_info.datum->type() == viame::pipeline::datum::data )
      {
        rate = grab_from_port_using_trait( frame_rate );
      }
    }
    if( !( rate > 0.0 ) )
    {
      // Embedded pipelines have no rate port; viame run exports the rate.
      const char* env_rate = std::getenv( "VIAME_PIPELINE_FRAME_RATE" );
      rate = env_rate ? std::atof( env_rate ) : -1.0;
    }
    if( !( rate > 0.0 ) )
    {
      rate = d->m_frame_rate;
    }

    long frames = std::max( 1L, std::lround( d->m_window_seconds * rate ) );

    viame::config_block_sptr algo_config = get_config();
    std::string type = algo_config->get_value< std::string >( "filter:type" );

    algo_config->set_value(
      "filter:" + type + ":" + d->m_window_key, std::to_string( frames ) );

    set_nested_algo_configuration_using_trait(
      filter, algo_config, d->m_filter );

    if( !d->m_filter )
    {
      VITAL_THROW( viame::pipeline::invalid_configuration_exception, name(),
                   "Unable to create filter" );
    }

    LOG_INFO( logger(), name() << ": " << d->m_window_seconds << " s window is "
              << frames << " frames at " << rate << " fps" );
  }

  push_to_port_using_trait( image, d->m_filter->filter( input ) );
}


// -----------------------------------------------------------------------------
void
timed_image_filter_process
::make_ports()
{
  viame::pipeline::process::port_flags_t required;
  viame::pipeline::process::port_flags_t optional;
  viame::pipeline::process::port_flags_t output;

  required.insert( flag_required );
  output.insert( flag_output_shared );

  // -- input --
  declare_input_port_using_trait( image, required );
  declare_input_port_using_trait( frame_rate, optional );

  // -- output --
  declare_output_port_using_trait( image, output );
}


// -----------------------------------------------------------------------------
void
timed_image_filter_process
::make_config()
{
  declare_config_using_trait( filter );
  declare_config_using_trait( window_seconds );
  declare_config_using_trait( window_key );
  declare_config_using_trait( frame_rate );
}

} // end namespace core

} // end namespace viame
