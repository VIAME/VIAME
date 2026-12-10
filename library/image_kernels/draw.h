/* This file is part of VIAME, and is distributed under an OSI-approved *
 * BSD 3-Clause License. See either the root top-level LICENSE file or  *
 * https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    */

/// \file
/// \brief Drawing on an image
///
/// What `cv::rectangle`, `cv::line`, `cv::circle`, `cv::fillPoly` and
/// `cv::putText` did: `draw_detected_object_set`, `ocv_write`'s chips and
/// the debug overlays.
///
/// Geometry only, no anti-aliasing. `cv::LINE_8` is what every VIAME caller
/// asks for -- the default -- and an anti-aliased overlay would be a change
/// in behaviour rather than an improvement, since the pixels underneath are
/// what a person is trying to see.
///
/// A colour here is one value per plane, so the same call works on a grey
/// mask and a colour frame; a single value is broadcast to every plane.

#ifndef VIAME_IMAGE_KERNELS_DRAW_H
#define VIAME_IMAGE_KERNELS_DRAW_H

#include <image_kernels/contours.h>
#include <image_kernels/font_5x7.h>
#include <image_kernels/pixel.h>

#include <viame/core_types/image.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace viame {
namespace image_kernels {

// ----------------------------------------------------------------------------
/// One value per plane, or one value for all of them.
using colour = std::vector< double >;

namespace detail {

/// The value \p paint gives to \p plane.
inline double
plane_value( colour const& paint, size_t plane )
{
  if( paint.empty() )
  {
    return 0.0;
  }

  return ( plane < paint.size() ) ? paint[ plane ] : paint.back();
}

} // namespace detail

// ----------------------------------------------------------------------------
/// Set one pixel, if it is inside the image.
template < typename T >
void
draw_point( viame::image_of< T >& image, long i, long j,
            colour const& paint )
{
  if( i < 0 || j < 0 || i >= static_cast< long >( image.width() ) ||
      j >= static_cast< long >( image.height() ) )
  {
    return;
  }

  for( size_t plane = 0; plane < image.depth(); ++plane )
  {
    image( static_cast< size_t >( i ), static_cast< size_t >( j ), plane ) =
      saturate_pixel< T >( detail::plane_value( paint, plane ) );
  }
}

// ----------------------------------------------------------------------------
/// A line from (\p i0, \p j0) to (\p i1, \p j1), \p thickness pixels wide.
///
/// Bresenham, which is what `cv::LINE_8` is. Thickness is applied by drawing
/// a filled square of that size at each step -- the same approximation
/// OpenCV makes for a thin line, and the only one that matters at the one to
/// three pixels an overlay uses.
template < typename T >
void
draw_line( viame::image_of< T >& image, long i0, long j0, long i1,
           long j1, colour const& paint, long thickness = 1 )
{
  thickness = std::max( 1L, thickness );
  auto const half = ( thickness - 1 ) / 2;

  auto stamp = [ & ]( long i, long j )
  {
    if( thickness == 1 )
    {
      draw_point( image, i, j, paint );
      return;
    }

    for( long dj = -half; dj < thickness - half; ++dj )
    {
      for( long di = -half; di < thickness - half; ++di )
      {
        draw_point( image, i + di, j + dj, paint );
      }
    }
  };

  auto const di = std::abs( i1 - i0 );
  auto const dj = -std::abs( j1 - j0 );
  auto const step_i = ( i0 < i1 ) ? 1L : -1L;
  auto const step_j = ( j0 < j1 ) ? 1L : -1L;

  auto error = di + dj;

  for( ;; )
  {
    stamp( i0, j0 );

    if( i0 == i1 && j0 == j1 )
    {
      break;
    }

    auto const twice = 2 * error;

    if( twice >= dj )
    {
      error += dj;
      i0 += step_i;
    }

    if( twice <= di )
    {
      error += di;
      j0 += step_j;
    }
  }
}

// ----------------------------------------------------------------------------
/// A rectangle, outlined at \p thickness or filled when \p thickness is
/// negative -- which is `cv::FILLED`, and what OpenCV means by a negative
/// thickness too.
///
/// The rectangle is half open, as `rect` is: \p bounds.right is one past the
/// last column drawn.
template < typename T >
void
draw_rect( viame::image_of< T >& image, rect const& bounds,
           colour const& paint, long thickness = 1 )
{
  if( bounds.empty() )
  {
    return;
  }

  auto const left = bounds.left;
  auto const top = bounds.top;
  auto const right = bounds.right - 1;
  auto const bottom = bounds.bottom - 1;

  if( thickness < 0 )
  {
    for( long j = top; j <= bottom; ++j )
    {
      for( long i = left; i <= right; ++i )
      {
        draw_point( image, i, j, paint );
      }
    }

    return;
  }

  draw_line( image, left, top, right, top, paint, thickness );
  draw_line( image, right, top, right, bottom, paint, thickness );
  draw_line( image, right, bottom, left, bottom, paint, thickness );
  draw_line( image, left, bottom, left, top, paint, thickness );
}

// ----------------------------------------------------------------------------
/// Fill an ellipse, which is `cv::ellipse` with a thickness of -1.
///
/// **Filled only**, and named for it. An outlined ellipse is a different
/// problem -- OpenCV walks a polygonal approximation whose vertex count
/// depends on the axes, and matching where it puts a one pixel outline is
/// work that no caller here needs. A filled one needs no approximation at
/// all: a pixel is inside or it is not, and the test is the ellipse
/// equation.
///
/// It is therefore **not pixel identical to `cv::ellipse`**, and is the more
/// accurate of the two. OpenCV fills the polygon it approximates the ellipse
/// with, and that fill runs a boundary ring fatter: measured over eight
/// shapes, OpenCV covers 4 to 10 per cent more pixels, all of them on the
/// edge. A circle of radius 20 comes out 1257 pixels here, against the exact
/// area of 1256.6, and 1307 in OpenCV.
///
/// That is a difference worth having rather than reproducing, and the one
/// caller -- the ellipse bootstrap that stands in for a missing segmentation
/// mask while training -- is drawing a rough proxy inside a detection box,
/// where a boundary ring is far below the approximation it is already
/// making.
///
/// \p angle turns the ellipse counter-clockwise, in degrees, about its
/// centre, as `cv::ellipse`'s does.
template < typename T >
void
fill_ellipse( viame::image_of< T >& image, long centre_i, long centre_j,
              long radius_i, long radius_j, colour const& paint,
              double angle = 0.0 )
{
  if( radius_i < 0 || radius_j < 0 )
  {
    return;
  }

  if( radius_i == 0 || radius_j == 0 )
  {
    // A degenerate ellipse is a line through the centre, which is what
    // OpenCV draws for it rather than nothing.
    auto const span = std::max( radius_i, radius_j );

    for( long step = -span; step <= span; ++step )
    {
      draw_point( image, centre_i + ( radius_j == 0 ? step : 0 ),
                  centre_j + ( radius_i == 0 ? step : 0 ), paint );
    }

    return;
  }

  auto const radians = angle * 3.14159265358979323846 / 180.0;
  auto const cosine = std::cos( radians );
  auto const sine = std::sin( radians );

  // The bounding box of the turned ellipse, which is what bounds the search.
  auto const half_i = std::sqrt(
    static_cast< double >( radius_i * radius_i ) * cosine * cosine +
    static_cast< double >( radius_j * radius_j ) * sine * sine );
  auto const half_j = std::sqrt(
    static_cast< double >( radius_i * radius_i ) * sine * sine +
    static_cast< double >( radius_j * radius_j ) * cosine * cosine );

  auto const from_i = centre_i - static_cast< long >( std::floor( half_i ) );
  auto const to_i = centre_i + static_cast< long >( std::ceil( half_i ) );
  auto const from_j = centre_j - static_cast< long >( std::floor( half_j ) );
  auto const to_j = centre_j + static_cast< long >( std::ceil( half_j ) );

  for( long j = from_j; j <= to_j; ++j )
  {
    for( long i = from_i; i <= to_i; ++i )
    {
      auto const di = static_cast< double >( i - centre_i );
      auto const dj = static_cast< double >( j - centre_j );

      // Into the ellipse's own frame, then the unit circle test
      auto const u = ( di * cosine + dj * sine ) /
                     static_cast< double >( radius_i );
      auto const v = ( -di * sine + dj * cosine ) /
                     static_cast< double >( radius_j );

      if( u * u + v * v <= 1.0 )
      {
        draw_point( image, i, j, paint );
      }
    }
  }
}

// ----------------------------------------------------------------------------
/// A circle of \p radius about (\p centre_i, \p centre_j).
///
/// OpenCV's own rasterisation, error update included, because the obvious
/// midpoint circle draws a visibly different ring: OpenCV's steps `dy` every
/// iteration and decides `dx` from a running error, which leaves a one pixel
/// gap at each cardinal point where midpoint puts a five pixel flat. Forty
/// of the two hundred pixels of a radius nine ring differ between the two.
template < typename T >
void
draw_circle( viame::image_of< T >& image, long centre_i,
             long centre_j, long radius, colour const& paint,
             long thickness = 1 )
{
  if( radius < 0 )
  {
    return;
  }

  auto stamp = [ & ]( long i, long j )
  {
    if( thickness <= 1 )
    {
      draw_point( image, i, j, paint );
      return;
    }

    auto const half = ( thickness - 1 ) / 2;

    for( long dj = -half; dj < thickness - half; ++dj )
    {
      for( long di = -half; di < thickness - half; ++di )
      {
        draw_point( image, i + di, j + dj, paint );
      }
    }
  };

  auto span = [ & ]( long from, long to, long j )
  {
    for( long i = from; i <= to; ++i )
    {
      draw_point( image, i, j, paint );
    }
  };

  long error = 0;
  long dx = radius;
  long dy = 0;
  long plus = 1;
  long minus = ( radius << 1 ) - 1;

  while( dx >= dy )
  {
    auto const j_near_low = centre_j - dy;
    auto const j_near_high = centre_j + dy;
    auto const j_far_low = centre_j - dx;
    auto const j_far_high = centre_j + dx;

    auto const i_far_low = centre_i - dx;
    auto const i_far_high = centre_i + dx;
    auto const i_near_low = centre_i - dy;
    auto const i_near_high = centre_i + dy;

    if( thickness < 0 )
    {
      span( i_far_low, i_far_high, j_near_low );
      span( i_far_low, i_far_high, j_near_high );
      span( i_near_low, i_near_high, j_far_low );
      span( i_near_low, i_near_high, j_far_high );
    }
    else
    {
      stamp( i_far_low, j_near_low );
      stamp( i_far_high, j_near_low );
      stamp( i_far_low, j_near_high );
      stamp( i_far_high, j_near_high );
      stamp( i_near_low, j_far_low );
      stamp( i_near_high, j_far_low );
      stamp( i_near_low, j_far_high );
      stamp( i_near_high, j_far_high );
    }

    ++dy;
    error += plus;
    plus += 2;

    // The branchless step OpenCV writes: `mask` is 0 when the error is at
    // or below zero and -1 otherwise, so `minus` is taken off only when the
    // error has grown past it
    auto const mask = ( error <= 0 ) ? 0L : -1L;

    error -= minus & mask;
    minus -= mask & 2;
    dx += mask;
  }
}

namespace detail {

// Integer clipping before rasterization determines both the boundary pixels
// and the slope used by the OpenCV 4.9 polygon scan converter.
inline bool
clip_polygon_edge( point& a, point& b, long right, long bottom )
{
  auto region = [&]( point p ) {
    return ( p.i < 0 ) | ( ( p.i > right ) << 1 ) |
           ( ( p.j < 0 ) << 2 ) | ( ( p.j > bottom ) << 3 );
  };
  if( region( a ) & region( b ) )
  {
    return false;
  }
  auto clip_y = [&]( point& p, point other ) {
    long y = std::clamp( p.j, 0L, bottom );
    if( y != p.j )
    {
      p.i += static_cast< long >( static_cast< double >( y - p.j ) *
                                  ( other.i - p.i ) / ( other.j - p.j ) );
      p.j = y;
    }
  };
  clip_y( a, b );
  clip_y( b, a );
  if( region( a ) & region( b ) )
  {
    return false;
  }
  auto clip_x = [&]( point& p, point other ) {
    long x = std::clamp( p.i, 0L, right );
    if( x != p.i )
    {
      p.j += static_cast< long >( static_cast< double >( x - p.i ) *
                                  ( other.j - p.j ) / ( other.i - p.i ) );
      p.i = x;
    }
  };
  clip_x( a, b );
  clip_x( b, a );
  return true;
}

template < typename T >
void
draw_polygon_boundary( viame::image_of< T >& image, point a, point b,
                       colour const& paint )
{
  // LINE_8 walks left to right and keeps the current minor coordinate on
  // ties. Reversing the walk can pick the other pixel on a half-step.
  if( b.i < a.i )
  {
    std::swap( a, b );
  }
  long const dx = b.i - a.i, dy = std::abs( b.j - a.j );
  long const sy = b.j >= a.j ? 1 : -1;
  long const major = std::max( dx, dy ), minor = std::min( dx, dy );
  long error = major;
  for( long step = 0; step <= major; ++step )
  {
    draw_point( image, a.i, a.j, paint );
    error -= 2 * minor;
    bool const diagonal = error < 0;
    if( diagonal )
    {
      error += 2 * major;
    }
    if( dx >= dy || diagonal ) { ++a.i; }
    if( dy > dx || diagonal ) { a.j += sy; }
  }
}

} // namespace detail

// ----------------------------------------------------------------------------
/// Fill one integer polygon with the even-odd scanline rule and an 8-connected
/// boundary, matching the OpenCV 4.9 masks used by the reference build.
template < typename T >
void
fill_polygon( viame::image_of< T >& image,
              std::vector< point > const& points, colour const& paint )
{
  if( points.size() < 3 || image.width() == 0 || image.height() == 0 )
  {
    return;
  }

  using fixed = std::int64_t;
  constexpr fixed unit = 65536;
  struct edge { long top, bottom; fixed x, slope; };
  std::vector< edge > edges;
  long const right = static_cast< long >( image.width() ) - 1;
  long const bottom = static_cast< long >( image.height() ) - 1;
  long first_row = bottom, last_row = 0;
  point previous = points.back();
  for( point next : points )
  {
    point a = previous, b = next;
    previous = next;
    long const top = std::min( a.j, b.j ), end = std::max( a.j, b.j );
    point clipped_a = a, clipped_b = b;
    bool const visible = detail::clip_polygon_edge( clipped_a, clipped_b, right, bottom );
    if( visible )
    {
      detail::draw_polygon_boundary( image, clipped_a, clipped_b, paint );
    }
    if( top == end || end <= 0 || top > bottom )
    {
      continue;
    }
    bool const clipped = !( clipped_a == a && clipped_b == b ) ||
                         !visible;
    fixed const bias = clipped ? 0 : unit / 2;
    if( clipped && clipped_a.j != clipped_b.j )
    {
      a = clipped_a;
      b = clipped_b;
    }
    if( a.j > b.j ) { std::swap( a, b ); }
    fixed const slope = ( static_cast< fixed >( b.i ) - a.i ) * unit / ( b.j - a.j );
    edges.push_back( { top, end, a.i * unit + bias + ( top - a.j ) * slope, slope } );
    first_row = std::min( first_row, std::max( 0L, top ) );
    last_row = std::max( last_row, std::min( bottom, end - 1 ) );
  }
  std::vector< fixed > crossings;
  for( long y = first_row; y <= last_row; ++y )
  {
    crossings.clear();
    for( auto const& e : edges )
    {
      if( y >= e.top && y < e.bottom )
      {
        crossings.push_back( e.x + ( y - e.top ) * e.slope );
      }
    }
    std::sort( crossings.begin(), crossings.end() );
    for( size_t n = 1; n < crossings.size(); n += 2 )
    {
      long const lo = static_cast< long >( std::max< fixed >( 0, crossings[n - 1] >> 16 ) );
      long const hi = static_cast< long >( std::min< fixed >( right, crossings[n] >> 16 ) );
      for( long x = lo; x <= hi; ++x ) { draw_point( image, x, y, paint ); }
    }
  }
}

// ----------------------------------------------------------------------------
/// The pixel size of \p text at \p scale, as `cv::getTextSize` reports it.
inline rect
text_size( std::string const& text, long scale = 1 )
{
  scale = std::max( 1L, scale );

  rect out;
  out.right = static_cast< long >( text.size() ) * font_advance * scale;
  out.bottom = font_height * scale;

  if( !text.empty() )
  {
    // The trailing blank column is not part of the last glyph
    out.right -= scale;
  }

  return out;
}

// ----------------------------------------------------------------------------
/// Draw \p text with its **top left** at (\p i, \p j).
///
/// `cv::putText` places text by its baseline, which is the bottom left for
/// a glyph with no descender. Top left instead, because a bitmap font has no
/// baseline to speak of and every VIAME caller is placing a label against a
/// box edge; `text_size` gives the height to offset by for a caller that
/// wants the other convention.
///
/// The glyphs are `font_5x7.h`'s, not Hershey's, so text drawn here does not
/// look like text drawn by OpenCV. It is legible, which is what a debug
/// overlay needs.
template < typename T >
void
draw_text( viame::image_of< T >& image, std::string const& text,
           long i, long j, colour const& paint, long scale = 1 )
{
  scale = std::max( 1L, scale );

  long pen = i;

  for( auto const ch : text )
  {
    for( int gj = 0; gj < font_height; ++gj )
    {
      for( int gi = 0; gi < font_width; ++gi )
      {
        if( !font_pixel( ch, gi, gj ) )
        {
          continue;
        }

        for( long sj = 0; sj < scale; ++sj )
        {
          for( long si = 0; si < scale; ++si )
          {
            draw_point( image, pen + gi * scale + si, j + gj * scale + sj,
                        paint );
          }
        }
      }
    }

    pen += font_advance * scale;
  }
}

} // namespace image_kernels
} // namespace viame

#endif
