/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/**
 * \file
 * \brief Shared classification averaging utilities
 *
 * Provides compute_average_classification() used by stereo track pairing,
 * CSV track writing, and any other context where detected_object_type
 * scores need to be averaged across multiple detections.
 */

#ifndef VIAME_UTILITIES_UTILITIES_TARGET_CLFR_H
#define VIAME_UTILITIES_UTILITIES_TARGET_CLFR_H

#include "viame_utilities_export.h"

#include <viame/core_types/detected_object.h>
#include <viame/core_types/detected_object_type.h>

#include <string>
#include <vector>

namespace viame
{

namespace core
{

namespace kv = viame;

/**
 * Compute averaged classification scores from a list of detections.
 *
 * Supports three averaging modes:
 *   - simple_average:  each detection has equal weight (1.0).
 *   - weighted_average: weight = detection confidence.
 *   - weighted_scaled_by_conf: weighted average, then result scaled by
 *     (0.1 + 0.9 * average_confidence) so that low-confidence tracks
 *     produce lower overall scores.
 *
 * The optional ignore_class parameter names a class excluded from the
 * average: its mass is dropped from every distribution, and detections
 * carrying only that class are skipped. The ignored class is emitted
 * only when no detection carries any other class.
 *
 * \param detections  Flat list of detections to average.
 * \param weighted    If true, weight by detection confidence.
 * \param scale_by_conf  If true, apply the confidence scaling factor.
 * \param ignore_class   Class name to handle separately (empty to disable).
 * \param score_power    Class scores are raised to this before summing.
 * \return Averaged detected_object_type, or nullptr if no valid input.
 */
VIAME_UTILITIES_EXPORT kv::detected_object_type_sptr
compute_average_classification(
  const std::vector< kv::detected_object_sptr >& detections,
  bool weighted = false,
  bool scale_by_conf = false,
  const std::string& ignore_class = "",
  double score_power = 1.0 );

/**
 * Class names of a classification, highest score first.
 *
 * \param dot  Classification to list, may be null.
 * \param top_n  Maximum names to return, or 0 for all; top_class_names()
 *               reads 0 as none.
 * \return Ordered class names, empty if \p dot is null.
 */
VIAME_UTILITIES_EXPORT std::vector< std::string >
ranked_class_names( const kv::detected_object_type_sptr& dot,
                    unsigned top_n );

} // end namespace core

} // end namespace viame

#endif // VIAME_UTILITIES_UTILITIES_TARGET_CLFR_H
