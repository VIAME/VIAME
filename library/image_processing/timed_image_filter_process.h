/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/**
 * \file
 * \brief Image filter whose temporal window is given in seconds
 */

#ifndef VIAME_IMAGE_PROCESSING_TIMED_IMAGE_FILTER_PROCESS_H
#define VIAME_IMAGE_PROCESSING_TIMED_IMAGE_FILTER_PROCESS_H

#include <viame/pipeline_framework/process.h>

#include "viame_processes_image_processing_export.h"

#include <memory>

namespace viame
{

namespace core
{

// -----------------------------------------------------------------------------
/**
 * @brief Runs an image_filter with its frame window sized from seconds
 *
 * The window length in frames is window_seconds times the stream frame rate,
 * taken from the frame_rate port on the first frame.
 */
class VIAME_PROCESSES_IMAGE_PROCESSING_EXPORT timed_image_filter_process
  : public viame::pipeline::process
{
public:
  // -- CONSTRUCTORS --
  timed_image_filter_process( viame::config_block_sptr const& config );
  virtual ~timed_image_filter_process();

protected:
  virtual void _configure();
  virtual void _step();

private:
  void make_ports();
  void make_config();

  class priv;
  const std::unique_ptr<priv> d;

}; // end class timed_image_filter_process

} // end namespace core
} // end namespace viame

#endif // VIAME_IMAGE_PROCESSING_TIMED_IMAGE_FILTER_PROCESS_H
