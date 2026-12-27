/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/**
 * \file
 * \brief Give a freshly trained libsvm model its own support vectors
 */

#ifndef VIAME_SVM_MODEL_OWNERSHIP_H
#define VIAME_SVM_MODEL_OWNERSHIP_H

#include <svm.h>

#include <cstdlib>
#include <new>

namespace viame {

/// svm_train does not copy the support vectors: the model it returns points
/// into the training problem (free_sv == 0), so freeing the problem leaves
/// the model reading freed memory when it is scored or saved. Copy them into
/// one block the model owns, laid out as svm_load_model lays them out, and
/// mark the model as owning it so svm_free_and_destroy_model frees it.
inline void
own_support_vectors( svm_model* model )
{
  if( !model || model->free_sv || model->l <= 0 || !model->SV )
  {
    return;
  }

  size_t total = 0;
  for( int i = 0; i < model->l; ++i )
  {
    const svm_node* node = model->SV[i];
    while( node->index != -1 )
    {
      ++node;
      ++total;
    }
    ++total; // the -1 terminator
  }

  // malloc, not new: libsvm releases the block with free()
  svm_node* block = static_cast< svm_node* >( std::malloc( total * sizeof( svm_node ) ) );
  if( !block )
  {
    throw std::bad_alloc();
  }

  svm_node* out = block;
  for( int i = 0; i < model->l; ++i )
  {
    const svm_node* node = model->SV[i];
    model->SV[i] = out;
    do
    {
      *out++ = *node;
    }
    while( ( node++ )->index != -1 );
  }

  model->free_sv = 1;
}

} // end namespace viame

#endif // VIAME_SVM_MODEL_OWNERSHIP_H
