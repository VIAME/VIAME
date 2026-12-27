/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/**
 * \file
 * \brief Implementation of refine detections using SVM
 */

#include "refine_detections_svm.h"

#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <deque>
#include <vector>

#include <filesystem>

#include <viame/algorithm_framework/viame_compiler_config.h>
#include <viame/algorithm_framework/logger/logger.h>
#include <viame/algorithm_framework/exceptions/io.h>

#include <viame/algorithm_framework/util/file_system.h>

#include <svm.h>

namespace viame {

namespace kv = viame;


/// Private implementation class
class refine_detections_svm::priv
{
 public:

  /// Constructor
  priv( refine_detections_svm& )
  {
  }

  /// Destructor
  ~priv()
  {
  }

  /// Vector of models
  std::vector< svm_model* > models;
  std::vector< bool > models_first_is_pos;
  std::vector< std::string > model_labels;

  /// Helpers
  void dealloc_models();
  void load_models( const std::string& model_dir );

  viame::logger_handle_t m_logger;

  std::map<std::string, double> apply_svms( svm_node *x ) const;
};


/// Initialize the priv class
void
refine_detections_svm
::initialize()
{
  KWIVER_INITIALIZE_UNIQUE_PTR( priv, d_ );
  d_->m_logger = this->logger();
}


/// Destructor
refine_detections_svm
::~refine_detections_svm()
{
  d_->dealloc_models();
}


/// Post-configuration setup
void
refine_detections_svm
::set_configuration_internal( kv::config_block_sptr )
{
  d_->m_logger = logger();
  d_->dealloc_models();
  d_->load_models( get_model_dir() );
}


/// Helper function to deallocate model memory
void
refine_detections_svm::priv
::dealloc_models()
{
  for( auto p : models )
  {
    svm_free_and_destroy_model( &p );
  }

  models.clear();
  models_first_is_pos.clear();
  model_labels.clear();
}


/// Helper function to load models from folder
void
refine_detections_svm::priv
::load_models( const std::string& model_dir )
{
  std::filesystem::path p( model_dir );
  std::filesystem::directory_iterator it{ p };

  int *labels = new int[2];

  for (; it != std::filesystem::directory_iterator{}; ++it)
  {
    std::string file_name_with_path = it->path().string().c_str();
    std::string file_name = (it->path()).filename().string();
    std::string file_name_no_ext = (it->path()).stem().string();

    // A project folder holds subdirectories and dotless files alongside the
    // models; extension() is empty for those, where find_last_of would be npos.
    if( !std::filesystem::is_regular_file( it->path() ) ||
        it->path().extension().string() != ".svm" )
    {
      LOG_INFO(m_logger, "Ignoring file without .svm extension: " << file_name);
      continue;
    }

    // A model this refiner cannot score is an error, not a log line: it used
    // to be loaded anyway and every detection then came out unscored.
    svm_model *model = svm_load_model(file_name_with_path.c_str());
    if( !model )
    {
      VITAL_THROW( kv::invalid_data, "Unable to read SVM model: " + file_name_with_path );
    }
    if( !svm_check_probability_model(model) )
    {
      svm_free_and_destroy_model( &model );
      VITAL_THROW( kv::invalid_data, "SVM model has no probability estimates, "
        "which this refiner scores with; retrain it: " + file_name_with_path );
    }
    svm_get_labels(model, labels);
    if( svm_get_nr_class(model) != 2 ||
        !( (labels[0] == 1 && labels[1] == -1) || (labels[0] == -1 && labels[1] == 1) ) )
    {
      svm_free_and_destroy_model( &model );
      VITAL_THROW( kv::invalid_data, "SVM model is not a two-class +1/-1 model: "
        + file_name_with_path );
    }

    models.push_back( model );
    models_first_is_pos.push_back( labels[0] == 1 );
    model_labels.push_back( file_name_no_ext );
  }

  delete[] labels;
}


/// Check that the algorithm's currently configuration is valid
bool
refine_detections_svm
::check_configuration(kv::config_block_sptr config) const
{
  return true;
}


std::map<std::string, double>
refine_detections_svm::priv::apply_svms( svm_node *x ) const
{
  std::map< std::string, double > result;

  for( unsigned i = 0; i < models.size(); ++i )
  {
    double *prob_estimates = new double[2];
    svm_predict_probability( models[i], x, prob_estimates );
    result[ model_labels[i] ] = models_first_is_pos[i] ? prob_estimates[0] : prob_estimates[1];
    delete[] prob_estimates;
  }

  return result;
}


kv::detected_object_set_sptr
refine_detections_svm
::refine( kv::image_container_sptr image_data,
          kv::detected_object_set_sptr detections ) const
{

  if( !detections )
  {
    return detections;
  }

  for( auto det : *detections )
  {
    if( !det->descriptor() )
    {
      continue;
    }

    std::vector<double> descriptor_vector = det->descriptor()->as_double();

    // libsvm node arrays are 1-indexed and MUST be terminated with an
    // index of -1; without the sentinel svm_predict reads past the end of
    // the array. Indexing must also match the 1-based convention used at
    // training time (iqr_session_svm, train_svm_models).
    size_t descriptor_size = descriptor_vector.size();
    svm_node *svm_nodes = new svm_node[descriptor_size + 1];

    for( size_t i = 0; i < descriptor_size; ++i )
    {
      svm_nodes[i].index = static_cast< int >( i + 1 );
      svm_nodes[i].value = descriptor_vector.at(i);
    }
    svm_nodes[descriptor_size].index = -1;
    svm_nodes[descriptor_size].value = 0;

    typedef std::map<std::string, double> result_map;
    result_map res = d_->apply_svms( svm_nodes );

    // Set output detected object type using map
    kv::detected_object_type_sptr new_type;

    if( get_override_original() || !det->type() )
    {
      new_type = std::make_shared< kv::detected_object_type >();
    }
    else
    {
      new_type = det->type();
    }

    double max_score = 0.0;

    for( result_map::iterator it = res.begin(); it != res.end(); ++it )
    {
      new_type->set_score( it->first, it->second );

      max_score = std::max( max_score, it->second );
    }

    det->set_confidence( max_score );
    det->set_type( new_type );

    delete[] svm_nodes;
  }

  return detections;
}

} // end namespace viame
