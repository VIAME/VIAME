# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""Closed-loop parameter search for the detection-driven trackers.

The estimators in the tracker trainers fit their parameters from the shape of
the groundtruth: the association gate from the distribution of consecutive
frame IoU, the track buffer from how long the detector loses an animal, the
confidence thresholds from where matched and unmatched detections separate.
Each is a defensible proxy, and none of them measures tracking.

Measured against a sweep on the SEFSC test set, all of them erred the same
way -- conservative -- and the cost was not small:

    fitted by the estimators   HOTA 0.5111   track_pd 0.629
    best found by sweeping     HOTA 0.5256   track_pd 0.784

Two of the three tuned values sat exactly on the estimators' own clamp
floors, which is the signature of a proxy that is centred in the wrong place
rather than one that is merely noisy.

This module closes the loop: it runs the real tracker over the training
clips' own detections and scores the result, so the parameters are chosen by
the quantity they are meant to improve. It is affordable because these
trackers fit scalars rather than a network -- one clip evaluates in about a
second -- and it needs nothing the trainer does not already hold.

IDF1 is the objective rather than HOTA. HOTA needs the C++ scorer, while
IDF1 is available in process from motmetrics (a python dependency), and over 28
configurations measured on SEFSC the two agreed on rank with a Spearman
correlation of 0.992; selecting on IDF1 picked a configuration 0.0009 HOTA
from the true optimum. That is well inside the spread of the top group.

The search starts from the estimated values and only replaces them when a
candidate scores better on held-out data, so enabling it cannot do worse
than the estimators alone except by chance on the validation clips.
"""

import itertools
import os

import numpy as np

# motmetrics 1.4.0, the latest release, calls np.asfarray in its IoU matrix;
# NumPy 2 removed it, so without this every search fails and the trainers
# silently keep their estimated parameters.
if not hasattr( np, "asfarray" ):
    np.asfarray = lambda a, dtype=np.float64: np.asarray( a, dtype=dtype )

from viame.core.training_data import (
    build_sequence_maps,
    load_computed_detections,
    read_sequence_manifest,
)


# Candidates are searched one parameter at a time, in this order. The first
# entry of each list is a placeholder replaced by the estimated value, so a
# tie always resolves in favour of what the estimators produced.
DEFAULT_GRID = (
    ( 'high_thresh', ( 0.20, 0.30, 0.45, 0.60 ) ),
    ( 'low_thresh', ( 0.05, 0.10, 0.20 ) ),
    ( 'match_thresh', ( 0.80, 0.90, 0.95, 0.98 ) ),
    ( 'track_buffer', ( 10, 21, 35 ) ),
)

# match_thresh drives all three association gates. Sweeping them apart was
# measured and bought 0.0007 HOTA, which is noise, so they move together.
MATCH_KEYS = ( 'match_thresh', 'second_match_thresh', 'unconfirmed_match_thresh' )


def _groundtruth_by_frame( track_set ):
    """frame id -> list of ( x1, y1, x2, y2, track id )."""
    out = {}

    for track in track_set.tracks():
        for state in track:
            det = state.detection()

            if det is None:
                continue

            box = det.bounding_box
            out.setdefault( state.frame_id, [] ).append(
                ( box.min_x(), box.min_y(), box.max_x(), box.max_y(),
                  track.id ) )

    return out


def _groundtruth_labels( track_set ):
    """track id -> the class its states name most often."""
    out = {}

    for track in track_set.tracks():
        votes = {}

        for state in track:
            det = state.detection()

            if det is None or det.type is None:
                continue

            name = det.type.get_most_likely_class()
            votes[ name ] = votes.get( name, 0 ) + 1

        if votes:
            out[ track.id ] = max( votes, key=votes.get )

    return out


def _maxn( truth, hypothesis, labels=None, confidence_threshold=0.0,
           tolerance=0.2, margin=5, distance_cap=50, classes=None,
           ignore=() ):
    """MaxN terms of one clip: ( count error, groundtruth count, relative
    error, class pairs, pairs passed, frame hits, groundtruth classes, frame
    recall, frame distance ), each summed over the classes.

    MaxN is the most objects of a class on any one frame. A computed track
    takes the class with the highest confidence-weighted mean score over its
    states, as the average_tot track refiner labels it, and counts on every
    frame from its first to its last, as an annotator interpolating its gaps
    would show it. Without labels everything is one class.

    A class's relative error is its count error over the groundtruth count,
    at most 1. It passes when the computed MaxN is within tolerance (a
    fraction of the groundtruth count, rounded down) and that count is also
    reached within margin frames of a frame holding the groundtruth MaxN.

    The frame terms judge where a reviewer would be sent: the centre of the
    longest run of frames at the computed MaxN. It hits within margin frames
    of a groundtruth MaxN frame; its recall is the share of the groundtruth
    MaxN in view within the margin; its distance to the nearest groundtruth
    MaxN frame is a fraction of distance_cap, at most 1.

    classes limits the count to those class names and ignore leaves names
    out, on both sides; an ignored name also has no say in a track's class
    while any other does.
    """
    def per_frame( frames_of ):
        counts = {}

        for name, frames in frames_of:
            frame_counts = counts.setdefault( name, {} )

            for frame_id in frames:
                frame_counts[ frame_id ] = frame_counts.get( frame_id, 0 ) + 1

        return counts

    want = per_frame(
        ( labels.get( g[ 4 ], "" ) if labels else "", ( frame_id, ) )
        for frame_id, rows in truth.items() for g in rows )

    tracks = {}

    for frame_id, rows in hypothesis.items():
        for h in rows:
            if h[ 4 ] >= confidence_threshold:
                tracks.setdefault( h[ 5 ], [] ).append(
                    ( frame_id, h[ 4 ], h[ 6 ] if labels and len( h ) > 6
                      else { "": 1.0 } ) )

    spans = []

    for states in tracks.values():
        votes, ignored = {}, {}

        for _frame_id, confidence, scores in states:
            for name, score in scores.items():
                side = ignored if name in ignore else votes
                side[ name ] = side.get( name, 0.0 ) + score * confidence

        votes = votes or ignored or { "": 0.0 }

        frames = [ s[ 0 ] for s in states ]
        spans.append( ( max( votes, key=votes.get ),
                        range( min( frames ), max( frames ) + 1 ) ) )

    got = per_frame( spans )

    for counts in ( want, got ):
        for name in list( counts ):
            if name in ignore or ( classes and name not in classes ):
                del counts[ name ]

    error = total = pairs = passed = hits = classes = 0
    relative = recall = distance = 0.0

    for name in set( want ) | set( got ):
        truth_counts = want.get( name, {} )
        computed_counts = got.get( name, {} )
        peak = max( truth_counts.values(), default=0 )
        computed = max( computed_counts.values(), default=0 )
        allowed = int( tolerance * peak )

        error += abs( peak - computed )
        total += peak
        pairs += 1
        relative += min( 1.0, abs( peak - computed ) / float( max( peak, 1 ) ) )

        if peak and abs( peak - computed ) <= allowed:
            at_peak = [ f for f, n in truth_counts.items() if n == peak ]
            passed += any(
                abs( n - peak ) <= allowed and
                any( abs( f - g ) <= margin for g in at_peak )
                for f, n in computed_counts.items() )

        if not peak:
            continue

        classes += 1

        if not computed:
            distance += 1.0
            continue

        # Longest run of frames at the computed MaxN, earliest on a tie
        best = run = None

        for f in sorted( f for f, n in computed_counts.items()
                         if n == computed ):
            run = [ run[ 0 ], f ] if run and f == run[ 1 ] + 1 else [ f, f ]

            if best is None or run[ 1 ] - run[ 0 ] > best[ 1 ] - best[ 0 ]:
                best = list( run )

        proposed = ( best[ 0 ] + best[ 1 ] ) // 2
        gap = min( abs( proposed - f )
                   for f, n in truth_counts.items() if n == peak )
        hits += gap <= margin
        distance += min( gap, distance_cap ) / float( distance_cap )
        recall += max( ( n for f, n in truth_counts.items()
                         if abs( f - proposed ) <= margin ),
                       default=0 ) / float( peak )

    return ( error, total, relative, pairs, passed, hits, classes, recall,
             distance )


# Search metric name -> ( numerator, denominator ) columns of the _maxn terms
# and whether the ratio is an error to take from 1
MAXN_METRICS = {
    'maxn': ( 0, 1, True ),
    'maxn_rel': ( 2, 3, True ),
    'maxn_pass': ( 4, 3, False ),
    'maxn_frame': ( 5, 6, False ),
    'maxn_frame_recall': ( 7, 6, False ),
    'maxn_frame_dist': ( 8, 6, True ),
    'maxn_weighted': None,
}

# Share of maxn_weighted given to the frame hit rate, the rest to maxn_rel
MAXN_FRAME_WEIGHT = 2.0 / 3.0


def _maxn_score( terms, pooled, metric='maxn' ):
    """A MaxN metric over the clips: 1 minus the count error as a fraction of
    the groundtruth count (maxn), 1 minus the mean relative error per class
    (maxn_rel), or the fraction of classes that pass (maxn_pass). The frame
    metrics score the frame a reviewer is sent to: how often it is at the
    groundtruth MaxN (maxn_frame), how much of that MaxN is in view there
    (maxn_frame_recall), and 1 minus its capped distance (maxn_frame_dist).
    maxn_weighted is two thirds maxn_frame and one third maxn_rel."""
    if metric == 'maxn_weighted':
        return ( MAXN_FRAME_WEIGHT * _maxn_score( terms, pooled, 'maxn_frame' )
                 + ( 1.0 - MAXN_FRAME_WEIGHT )
                 * _maxn_score( terms, pooled, 'maxn_rel' ) )

    top, bottom, is_error = MAXN_METRICS[ metric ]

    if pooled:
        terms = [ [ sum( column ) for column in zip( *terms ) ] ]

    values = [ t[ top ] / float( t[ bottom ] ) for t in terms if t[ bottom ] ]
    values = [ 1.0 - v if is_error else v for v in values ]

    return float( np.mean( values ) ) if values else 0.0


def collect_sequences( track_sets, image_files, directory,
                       sequence_manifest="", max_sequences=0,
                       min_boxes=20 ):
    """Pair each clip's detections with its groundtruth.

    Clips are sampled evenly across the range of detection counts rather
    than taken in order, so a search on a subset is not decided by whichever
    clips happen to sort first.
    """
    if not directory:
        return []

    maps = names = None

    if sequence_manifest:
        maps, names = read_sequence_manifest(
            sequence_manifest, image_files, len( track_sets ) )

    if names is None:
        maps, names = build_sequence_maps( image_files, len( track_sets ),
                                           "parameter search" )

    found = []

    for seq_idx, track_set in enumerate( track_sets ):
        if track_set is None:
            continue

        name = names[ seq_idx ] if names else None

        if name is None:
            continue

        computed = load_computed_detections( directory, name )

        if not computed:
            continue

        truth = _groundtruth_by_frame( track_set )
        boxes = sum( len( v ) for v in truth.values() )

        if boxes < min_boxes:
            continue

        found.append( ( sum( len( v ) for v in computed.values() ),
                        computed, truth ) )

    found.sort( key=lambda entry: entry[ 0 ] )

    if max_sequences and len( found ) > max_sequences:
        step = len( found ) / float( max_sequences )
        found = [ found[ int( i * step ) ] for i in range( max_sequences ) ]

    return [ ( c, t ) for _n, c, t in found ]


def _run_tracker( implementation, params, detections, frame_rate ):
    """Drive the tracker over one clip's detections, without imagery.

    Returns frame id -> list of ( x1, y1, x2, y2, confidence, track id,
    class scores ). A detection may carry its { class name: score } as a
    sixth value.
    """
    from kwiver.vital.algo import TrackObjects
    from kwiver.vital.types import (
        BoundingBoxD, DetectedObject, DetectedObjectSet, DetectedObjectType,
        Timestamp,
    )

    algorithm = TrackObjects.create( implementation )
    config = algorithm.get_configuration()

    for key, value in params.items():
        config.set_value( key, str( value ) )

    algorithm.set_configuration( config )

    period = 1.0 / frame_rate if frame_rate else 0.2
    # A tracker reports the tracks it updated on each frame, so the clip's
    # tracks have to be gathered as it runs: the last frame alone holds only
    # those still alive at the end.
    tracks = {}
    seen = set()

    def record( track, state ):
        det = state.detection() if state is not None else None

        if det is None:
            return

        box = det.bounding_box
        scores = ( { n: det.type.score( n ) for n in det.type.class_names() }
                   if det.type else {} )
        tracks.setdefault( state.frame_id, [] ).append(
            ( box.min_x(), box.min_y(), box.max_x(), box.max_y(),
              det.confidence, track.id, scores ) )

    for frame_id in sorted( detections ):
        detected = DetectedObjectSet()

        for row in detections[ frame_id ]:
            x1, y1, x2, y2, confidence = row[ :5 ]
            scores = row[ 5 ] if len( row ) > 5 and row[ 5 ] else None
            kind = DetectedObjectType( "object", confidence )

            if scores:
                kind = DetectedObjectType()

                for name, score in scores.items():
                    kind.set_score( name, score )

            detected.add( DetectedObject(
                BoundingBoxD( x1, y1, x2, y2 ), confidence, kind ) )

        stamp = Timestamp()
        stamp.set_frame( frame_id )
        stamp.set_time_seconds( frame_id * period )

        result = algorithm.track( stamp, None, detected )

        if result is None:
            continue

        for track in result.tracks():
            # A track first appears once confirmed, with its earlier states
            if track.id not in seen:
                seen.add( track.id )

                for state in track:
                    record( track, state )
            else:
                record( track, track.find_state( frame_id ) )

    return tracks


def _accumulate( truth, hypothesis, confidence_threshold, iou_threshold=0.5 ):
    """One clip's matches, over boxes at or above the confidence threshold."""
    import motmetrics as mm

    accumulator = mm.MOTAccumulator( auto_id=False )

    for frame_id in sorted( set( truth ) | set( hypothesis ) ):
        gt = truth.get( frame_id, [] )
        hyp = [ h for h in hypothesis.get( frame_id, [] )
                if h[ 4 ] >= confidence_threshold ]

        if gt and hyp:
            gt_boxes = np.array(
                [ [ g[0], g[1], g[2] - g[0], g[3] - g[1] ] for g in gt ] )
            hyp_boxes = np.array(
                [ [ h[0], h[1], h[2] - h[0], h[3] - h[1] ] for h in hyp ] )
            distance = mm.distances.iou_matrix( gt_boxes, hyp_boxes,
                                                max_iou=iou_threshold )
        else:
            distance = np.empty( ( len( gt ), len( hyp ) ) )

        accumulator.update( [ g[ 4 ] for g in gt ], [ h[ 5 ] for h in hyp ],
                            distance, frameid=frame_id )

    return accumulator


def _score( accumulators, metrics, pooled ):
    """Mean of the named metrics, pooled over the clips or averaged per clip."""
    import motmetrics as mm

    summary = mm.metrics.create().compute_many(
        accumulators, metrics=list( metrics ),
        names=list( range( len( accumulators ) ) ), generate_overall=pooled )

    if pooled:
        summary = summary.loc[ [ 'OVERALL' ] ]

    values = summary[ list( metrics ) ].to_numpy( dtype=float )

    # A clip with nothing to match scores nan, and -inf MOTA with no truth
    values = np.nan_to_num( values, nan=0.0, neginf=0.0 )

    return float( values.mean() )


def _idf1( truth, hypothesis, confidence_threshold, iou_threshold=0.5 ):
    """IDF1 of one clip, over boxes at or above the confidence threshold."""
    return _score(
        [ _accumulate( truth, hypothesis, confidence_threshold,
                       iou_threshold ) ], ( 'idf1', ), False )


_FORKED_CALL = None


def _call_forked( job ):
    return _FORKED_CALL( job )


def _map_forked( function, jobs, workers, log=print ):
    """function over jobs, in forked processes when workers is above 1.

    The children inherit function and whatever it closes over, so only the
    jobs and results are pickled. Any failure falls back to running serially.
    """
    global _FORKED_CALL

    if workers > 1 and len( jobs ) > 1:
        try:
            import multiprocessing

            _FORKED_CALL = function
            context = multiprocessing.get_context( 'fork' )

            with context.Pool( min( workers, len( jobs ) ) ) as pool:
                return pool.map( _call_forked, jobs, chunksize=1 )
        except Exception as error:
            log( "  parallel tracking failed ({}), running serially".format(
                error ) )
        finally:
            _FORKED_CALL = None

    return [ function( job ) for job in jobs ]


def search_parameters( implementation, seed_params, sequences,
                       confidence_threshold=0.0, frame_rate=5,
                       grid=DEFAULT_GRID, log=print,
                       metrics=( 'idf1', ), pooled=False, min_gain=0.0,
                       workers=1, maxn_classes=None, maxn_ignore=() ):
    """Coordinate descent from the estimated parameters.

    seed_params is replaced key by key, keeping a change only when it scores
    better than what is already held. Returns ( params, report ) where the
    report records every candidate so a run can be inspected afterwards.

    The objective is the mean of metrics (motmetrics names), by default IDF1
    averaged over the clips. pooled scores all clips as one, so a clip weighs
    by its size; min_gain is how much better a candidate must be to be kept.
    The names in MAXN_METRICS add the MaxN count and frame scores (see
    _maxn_score), for trackers whose tracks are counted rather than followed.

    A sequence may carry a third element, parameters that hold for that clip
    alone, such as a model fitted without it, and a fourth, the class of each
    groundtruth track id, which makes maxn count per class; maxn_classes
    and maxn_ignore then pick the classes counted. workers above 1 tracks
    clips in forked processes.
    """
    metrics = [ m.lower() for m in metrics ]
    maxn_metrics = [ m for m in metrics if m in MAXN_METRICS ]
    mot_metrics = [ m for m in metrics if m not in MAXN_METRICS ]
    # Counts are matched within a second of the groundtruth's busiest frame
    maxn_margin = int( round( frame_rate or 5 ) )

    try:
        if mot_metrics:
            import motmetrics  # noqa: F401
    except ImportError:
        log( "  motmetrics is unavailable, keeping the estimated parameters" )
        return dict( seed_params ), []

    if not sequences:
        log( "  no clip had both detections and groundtruth, keeping the "
             "estimated parameters" )
        return dict( seed_params ), []

    current = dict( seed_params )
    report = []

    label = "+".join( metrics ).upper() + ( " pooled" if pooled else "" )

    def track_clip( job ):
        params, index = job
        sequence = sequences[ index ]
        clip_params = dict( params )

        if len( sequence ) > 2 and sequence[ 2 ]:
            clip_params.update( sequence[ 2 ] )

        tracks = _run_tracker( implementation, clip_params, sequence[ 0 ],
                               frame_rate )
        labels = sequence[ 3 ] if len( sequence ) > 3 else None
        return (
            _accumulate( sequence[ 1 ], tracks, confidence_threshold )
            if mot_metrics else None,
            _maxn( sequence[ 1 ], tracks, labels, confidence_threshold,
                   margin=maxn_margin, distance_cap=10 * maxn_margin,
                   classes=maxn_classes, ignore=maxn_ignore )
            if maxn_metrics else None )

    def evaluate( params ):
        jobs = [ ( params, i ) for i in range( len( sequences ) ) ]
        results = _map_forked( track_clip, jobs, workers, log )
        total = 0.0

        if mot_metrics:
            total += len( mot_metrics ) * _score(
                [ r[ 0 ] for r in results ], mot_metrics, pooled )

        for metric in maxn_metrics:
            total += _maxn_score( [ r[ 1 ] for r in results ], pooled,
                                  metric )

        return total / len( metrics )

    best = evaluate( current )
    report.append( ( 'seed', None, best ) )
    log( "  seed (estimated parameters): {} {:.4f} over {} clips".format(
        label, best, len( sequences ) ) )

    for key, values in grid:
        if key not in current and key != 'match_thresh':
            continue

        for value in values:
            candidate = dict( current )

            if key == 'match_thresh':
                for match_key in MATCH_KEYS:
                    candidate[ match_key ] = value
            else:
                candidate[ key ] = value

            # low_thresh has to stay under high_thresh or the second
            # association stage is handed an empty band.
            if candidate.get( 'low_thresh', 0 ) >= candidate.get(
                    'high_thresh', 1 ):
                continue

            if candidate == current:
                continue

            score = evaluate( candidate )
            report.append( ( key, value, score ) )
            log( "    {} = {}: {} {:.4f}".format( key, value, label, score ) )

            if score > best + min_gain:
                best = score
                current = candidate

        held = ( current[ MATCH_KEYS[ 0 ] ] if key == 'match_thresh'
                 else current.get( key ) )
        log( "  -> {} = {}".format( key, held ) )

    log( "  search finished: {} {:.4f}".format( label, best ) )

    return current, report
