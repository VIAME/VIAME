/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/// \file
/// \brief Loop closure guided by ground plane homographies

#ifndef VIAME_IMAGE_PROCESSING_CLOSE_LOOPS_HOMOGRAPHY_GUIDED_H
#define VIAME_IMAGE_PROCESSING_CLOSE_LOOPS_HOMOGRAPHY_GUIDED_H

#include "viame_image_processing_export.h"

#include <viame/core_types/feature_track_set.h>
#include <viame/core_types/image_container.h>

#include <viame/algorithm_framework/algo/algorithm.txx>
#include <viame/algorithm_framework/algo/close_loops.h>
#include <viame/algorithm_framework/algo/compute_ref_homography.h>
#include <viame/algorithm_framework/algo/match_features.h>

namespace viame {

/// Attempts to stitch feature tracks over a long period of time.
///
/// This class attempts to make longer-term loop closures by utilizing a
/// variety of techniques, one of which involves using homographies to
/// estimate potential match locations in the past, followed up by additional
/// filtering.
class VIAME_IMAGE_PROCESSING_EXPORT close_loops_homography_guided
  : public viame::algo::close_loops
{
public:
  PLUGGABLE_IMPL_NAMED(
    close_loops_homography_guided,
    "homography_guided",
    "Estimate a sequence of ground plane homographies to identify "
    "frames to match for loop closure.",
    PARAM(
      ref_computer, viame::algo::compute_ref_homography_sptr,
      "Compute frame to reference homographies." ),
    PARAM(
      feature_matcher, viame::algo::match_features_sptr,
      "Match features to a previous checkpoint." ),
    PARAM_DEFAULT(
      enabled, bool,
      "Is long term loop closure enabled?",
      true ),
    PARAM_DEFAULT(
      max_checkpoint_frames, unsigned,
      "Maximum past search distance in terms of number of checkpoints.",
      10000 ),
    PARAM_DEFAULT(
      checkpoint_percent_overlap, double,
      "Term which controls when we make new loop closure checkpoints. "
      "Everytime the percentage of tracked features drops below this "
      "threshold, we generate a new checkpoint.",
      0.70 ),
    PARAM_DEFAULT(
      homography_filename, std::string,
      "Optional output location for a homography text file.",
      "" )
  );

  /// Destructor
  virtual ~close_loops_homography_guided() = default;

  /// Check that the algorithm's currently configuration is valid
  ///
  /// This checks solely within the provided \c viame::config_block and not
  /// against
  /// the current state of the instance. This isn't static for inheritence
  /// reasons.
  ///
  /// \param config  The config block to check configuration of.
  ///
  /// \returns true if the configuration check passed and false if it didn't.
  bool check_configuration( viame::config_block_sptr config ) const override;

  /// Perform loop closure operation.
  ///
  /// \param frame_number the frame number of the current frame
  /// \param input the input feature track set to stitch
  /// \param image image data for the current frame
  /// \param mask Optional mask image where positive values indicate
  ///                  regions to consider in the input image.
  /// \returns an updated set of feature tracks after the stitching operation
  virtual viame::feature_track_set_sptr
  stitch(
    viame::frame_id_t frame_number,
    viame::feature_track_set_sptr input,
    viame::image_container_sptr image,
    viame::image_container_sptr mask = viame::image_container_sptr() ) const;

private:
  void initialize() override;
  /// Class for storing other internal variables
  class priv;

  KWIVER_UNIQUE_PTR( priv, d );
};

} // end namespace viame

#endif
