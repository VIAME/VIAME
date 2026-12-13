/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

#ifndef VIAME_CORE_MANIPULATE_PIPELINES_H
#define VIAME_CORE_MANIPULATE_PIPELINES_H

#include "viame_core_export.h"

#include <map>
#include <set>
#include <string>
#include <vector>

namespace viame {

/// Detect the leading whitespace indent of the line containing a marker
/// in a template string. Returns the indent string (spaces/tabs).
VIAME_CORE_EXPORT
std::string detect_marker_indent(
    const std::string& template_content,
    const std::string& marker );

/// Format a trainer output map as KWIVER .pipe block syntax for use as
/// an [-DETECTOR-IMPL-] or [-TRACKER-IMPL-] replacement in pipeline templates.
///
/// config_entries: non-file key-value pairs (e.g. "type"="netharn",
///                 "netharn:deployed"="trained_detector.zip")
/// copied_filenames: set of filenames being copied (used to decide
///                   which values need "relativepath" syntax)
/// base_indent: leading whitespace for the first line; subsequent
///              lines in the output include this indent
/// root: config root every key is prefixed with (e.g. "detector",
///       "track_objects")
VIAME_CORE_EXPORT
std::string format_output_as_pipe_blocks(
    const std::map< std::string, std::string >& config_entries,
    const std::set< std::string >& copied_filenames,
    const std::string& base_indent,
    const std::string& root = "detector" );

/// Generate the [-DETECTOR-IMPL-] replacement string from a trainer
/// output map and a pipeline template file.
///
/// Reads the template, separates config entries from file copies,
/// detects the marker indent, and formats the output as .pipe blocks.
/// Returns empty string if the template doesn't exist or doesn't
/// contain [-DETECTOR-IMPL-].
VIAME_CORE_EXPORT
std::string generate_detector_impl_replacement(
    const std::map< std::string, std::string >& output_map,
    const std::string& pipeline_template );

/// Generate the [-TRACKER-IMPL-] replacement string, rooted at the
/// track_objects process config. Same contract as
/// generate_detector_impl_replacement.
VIAME_CORE_EXPORT
std::string generate_tracker_impl_replacement(
    const std::map< std::string, std::string >& output_map,
    const std::string& pipeline_template );

/// Make a generated pipeline independent of the install it was trained on.
///
/// Every include is replaced by the included file's contents, and every file
/// the pipeline reads from the install -- a "$ENV{VIAME_INSTALL}/..." value,
/// or a relativepath value of an included file -- is copied next to
/// pipeline_file and referenced there by a relativepath. A file under
/// install_dir/configs/pipelines keeps its path below that folder (e.g.
/// models/detector.zip), one elsewhere in the install its path below
/// install_dir. relativepath values of pipeline_file itself already name the
/// trained model's own files and are left alone. The pipeline then runs the
/// same way after the install's copies change or go away.
///
/// pipeline_file is rewritten in place. Problems that leave a reference
/// pointing at the install (a missing file, a value form it does not know)
/// are appended to warnings; false is returned only when pipeline_file
/// cannot be read or written.
VIAME_CORE_EXPORT
bool bundle_pipeline_dependencies(
    const std::string& pipeline_file,
    const std::string& install_dir,
    std::vector< std::string >& warnings );

} // end namespace viame

#endif /* VIAME_CORE_MANIPULATE_PIPELINES_H */
