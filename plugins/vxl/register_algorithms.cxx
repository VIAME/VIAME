/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/**
 * \file
 * \brief VXL plugin algorithm registration interface impl
 */

#include "viame_vxl_plugin_export.h"
#include <vital/plugin_management/plugin_loader.h>

#include <vital/algo/close_loops.h>
#include <vital/algo/image_filter.h>
#include <vital/algo/image_io.h>

#include <arrows/vxl/algo/average_frames.h>
#include <arrows/vxl/algo/close_loops_homography_guided.h>
#include <arrows/vxl/algo/color_commonality_filter.h>
#include <arrows/vxl/algo/convert_image.h>
#include <arrows/vxl/algo/image_io.h>
#include <arrows/vxl/algo/morphology.h>
#include <arrows/vxl/algo/threshold.h>

#include "enhance_images.h"
#include "perform_white_balancing.h"

namespace viame {

namespace kv = kwiver::vital;

namespace {

// Register `impl` for `interface` a second time, under `alias`.
template < typename interface, typename impl >
void
register_alias( kv::plugin_loader& vpm, std::string const& module_name,
                std::string const& alias, std::string const& original )
{
  using kvpf = kv::plugin_factory;

  auto fact = vpm.add_factory< interface, impl >( alias );
  fact->add_attribute( kvpf::PLUGIN_NAME, alias )
    .add_attribute( kvpf::PLUGIN_MODULE_NAME, module_name )
    .add_attribute( kvpf::PLUGIN_DESCRIPTION,
                    "The same implementation as " + original +
                    ", under the name VIAME's lite branch uses." );
}

} // end anonymous namespace

extern "C"
VIAME_VXL_PLUGIN_EXPORT
void
register_factories( kv::plugin_loader& vpm )
{
  using kvpf = kv::plugin_factory;
  const std::string module_name = "viame.vxl";

  if( vpm.is_module_loaded( module_name ) )
  {
    return;
  }

  auto fact = vpm.add_factory< kv::algo::image_filter, enhance_images >(
    enhance_images::plugin_name() );
  fact->add_attribute( kvpf::PLUGIN_NAME, enhance_images::plugin_name() )
    .add_attribute( kvpf::PLUGIN_MODULE_NAME, module_name );

  fact = vpm.add_factory< kv::algo::image_filter, perform_white_balancing >(
    perform_white_balancing::plugin_name() );
  fact->add_attribute( kvpf::PLUGIN_NAME, perform_white_balancing::plugin_name() )
    .add_attribute( kvpf::PLUGIN_MODULE_NAME, module_name );

  // The names VIAME's lite branch gives these implementations, which it
  // registers beside the arrows/vxl names below so pipelines from either
  // branch run on both. Each is the same class kwiver registers under its
  // vxl_ name; only the name selected in a pipeline differs.
  namespace kav = kwiver::arrows::vxl;

  register_alias< kv::algo::image_filter, kav::convert_image >(
    vpm, module_name, "convert_image", "vxl_convert_image" );
  register_alias< kv::algo::image_filter, kav::average_frames >(
    vpm, module_name, "average_frames", "vxl_average" );
  register_alias< kv::algo::image_filter, kav::color_commonality_filter >(
    vpm, module_name, "color_commonality", "vxl_color_commonality" );
  register_alias< kv::algo::image_filter, kav::morphology >(
    vpm, module_name, "morphology", "vxl_morphology" );
  register_alias< kv::algo::image_filter, kav::threshold >(
    vpm, module_name, "threshold", "vxl_threshold" );
  register_alias< kv::algo::close_loops, kav::close_loops_homography_guided >(
    vpm, module_name, "homography_guided", "vxl_homography_guided" );
  register_alias< kv::algo::image_io, kav::image_io >(
    vpm, module_name, "core", "vxl" );

  vpm.mark_module_as_loaded( module_name );
}

} // end namespace viame
