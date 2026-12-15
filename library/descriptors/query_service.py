#!/usr/bin/env python
# This file is part of VIAME, and is distributed under an OSI-approved
# BSD 3-Clause License. See either the root top-level LICENSE file or
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.

"""
Video Query / IQR Service

Hosts VIAME's video search and iterative query refinement (IQR) engine as a
persistent service for GUI frontends (DIVE desktop). Wraps the
``query_retrieval_and_iqr.pipe`` KWIVER pipeline in embedded pipelines,
mirroring the protocol the VIQUI (vivia) KIP query session speaks:

  input adapter ports : descriptor_request, database_query, iqr_feedback,
                        iqr_model  (exactly one populated per step; the rest
                        carry typed null sptrs)
  output adapter ports: track_descriptor_set, query_result, feedback_request,
                        iqr_model

An "index" is a directory containing the ``database/`` folder produced by
``viame index add``: per-video bundles in ``database/`` (``<name>.index``,
``<name>_descriptors.csv/.npy``, ``<name>_uids.txt``, ``<name>_hashes.npy``,
``<name>_tracks.csv``) plus the shared ITQ model in ``database/ITQ``. There
is no server process for file-backed indexes. Existing PostgreSQL indexes
keep their cluster under ``database/SQL``.

FEDERATED SEARCH: multiple indexes may be opened at once. The first becomes
the primary session (full pipeline, including the exemplar descriptor path);
the rest are secondary sessions running a reduced query-only pipeline. A
query formulates exemplar descriptors once on the primary and fans
the similarity query out to every session; results are merged by relevancy.
Refinement feedback routes to the session that owns each result; sessions
without any accumulated feedback are re-scored with the canonical model (the
model from the most-adjudicated session), keeping scores comparable.

Protocol: newline-delimited JSON requests on stdin, JSON responses on stdout,
each response echoing the request ``id``. Commands:

  open_index      {index_dir | index_dirs: [dir, ...], backend?: files|postgres}
  close_index     {}
  remove_streams  {index_dir, streams: [video_name, ...], backend?}
      Removes every stored descriptor and track of the given streams (e.g.
      when a video is removed from the index) by deleting its bundle files.
  status          {}
  formulate_query {image_path, boxes?: [[x1,y1,x2,y2],...],
                   exemplars?: [{image_path, boxes}, ...]}
      exemplars (e.g. several frames of one track) replace image_path/boxes;
      each exemplar's descriptors join the query as separate positives
  process_query   {threshold?, iqr_model_b64?}
  refine          {positive_ids: [ref], negative_ids: [ref]}
      refs are "<session>:<instance_id>" strings (bare ints refer to
      session 0 for single-index compatibility)
  export_model    {output_path?}
  layout_results  {refs: [ref, ...]}
      Places the given results of the current query in a 3D space around
      the exemplar: the query sits at the origin and each result's
      position is its descriptor's offset from the query, projected onto
      the three principal axes of the set (so distances between points
      roughly follow descriptor distances). Results without a stored
      descriptor vector are reported under ``missing``.
  shutdown        {}

Result entries are serialized as
  {ref, session, index_dir, instance_id, stream_id, relevancy_score,
   start_frame, end_frame, tracks: [{id, states: [{frame, bbox}]}]}
Layout entries are serialized as
  {ref, position: [x, y, z], distance}

Usage:
    python -m viame.descriptors.query_service [--pipeline-file <query pipe>]
"""

import argparse
import base64
import faulthandler
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

# Native pipeline code runs in-process; make hard crashes debuggable.
faulthandler.enable(file=sys.stderr)

MERGED_RESULT_LIMIT = 1000


def _log(message: str) -> None:
    """Log to stderr (stdout is reserved for JSON responses)."""
    print(f"[QueryService] {message}", file=sys.stderr, flush=True)


def _is_windows() -> bool:
    return os.name == "nt"


def _exe(cmd: str) -> str:
    return cmd + ".exe" if _is_windows() else cmd


# --------------------------------------------------------------------------
# Index storage backends
# --------------------------------------------------------------------------
BACKEND_FILES = "files"
BACKEND_POSTGRES = "postgres"


def normalize_backend(value: Optional[str], index_dir: str) -> str:
    if not value:
        from viame.descriptors.index_descriptors import list_index_bundles
        database = Path(index_dir) / "database"
        if (database / "SQL" / "PG_VERSION").is_file() and not list_index_bundles(database):
            return BACKEND_POSTGRES
        return BACKEND_FILES
    value = str(value).lower()
    if value not in (BACKEND_FILES, BACKEND_POSTGRES):
        raise ValueError(f"Unknown index backend: {value}")
    return value


class PostgresInstance:
    """Connect to the index's cluster, starting it locally when necessary."""

    def __init__(self, index_dir: str):
        self.data = Path(index_dir) / "database" / "SQL"
        self.started = False
        self.host = "127.0.0.1"
        self.port = None

    def _ctl(self, *args):
        return subprocess.run([_exe("pg_ctl"), "-D", str(self.data), *args],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def open(self):
        from viame.modules import load_known_modules
        from viame.algo import ReadTrackDescriptorSet
        load_known_modules()
        if not ReadTrackDescriptorSet.has_algorithm_impl_name("db"):
            raise ValueError("Opening a PostgreSQL index requires VIAME_ENABLE_POSTGRESQL")
        if not (self.data / "PG_VERSION").is_file():
            raise ValueError(f"No PostgreSQL cluster found in {self.data}")
        if self._ctl("status").returncode:
            # Reserve an available loopback port long enough to choose it.
            # pg_ctl verifies that the server actually starts on that port.
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            result = self._ctl("-w", "-t", "30", "-l", str(self.data.parent / "SQL_Log_File"),
                               "-o", f"-h 127.0.0.1 -p {port} -c unix_socket_directories=''", "start")
            if result.returncode and self._ctl("status").returncode:
                raise RuntimeError(f"Unable to start PostgreSQL for {self.data}: {result.stdout}")
            self.started = result.returncode == 0
        lines = (self.data / "postmaster.pid").read_text().splitlines()
        self.port = int(lines[3])
        # Use its own socket directory on Unix, including socket-only servers.
        if os.name != "nt" and lines[4].startswith("/"):
            self.host = lines[4]
        return self.port

    def close(self):
        if self.started:
            result = self._ctl("-w", "-m", "fast", "stop")
            if result.returncode:
                raise RuntimeError(f"Unable to stop PostgreSQL for {self.data}: {result.stdout}")
            self.started = False


def remove_stream_files(index_dir: str, streams: List[str]) -> List[str]:
    """Delete the bundle files of the given streams. Returns removed paths."""
    from viame.descriptors import index_descriptors
    database = os.path.join(index_dir, "database")
    removed: List[str] = []
    for stream in streams:
        removed.extend(index_descriptors.remove_index_bundle(database, stream))
    return removed


# --------------------------------------------------------------------------
# Pipe templating for secondary sessions
# --------------------------------------------------------------------------

SECONDARY_OUTER_PIPE = """# Generated by viame.descriptors.query_service -- do not edit.
# Reduced query pipeline for a secondary (federated) index session: no
# exemplar descriptor path (formulation happens on the primary session).

config _pipeline:_edge
  :capacity                                    10

process in_adapt
 :: input_adapter

process out_adapt
 :: output_adapter

process database_query_handler
  :: perform_query
  :external_handler                             true
  :external_pipeline_file                       {inner_pipe}
  :database_folder                              {database_folder}
  :max_result_count                             1000
  :use_tracks_for_history                       true
  :merge_duplicate_results                      true
  :unused_descriptors_as_negative               false
{descriptor_query}

connect from in_adapt.database_query
        to   database_query_handler.database_query
connect from in_adapt.iqr_feedback
        to   database_query_handler.iqr_feedback
connect from in_adapt.iqr_model
        to   database_query_handler.iqr_model

connect from database_query_handler.query_result
        to   out_adapt.query_result
connect from database_query_handler.feedback_request
        to   out_adapt.feedback_request
connect from database_query_handler.iqr_model
        to   out_adapt.iqr_model
"""


def _descriptor_query_lines(database_folder: str, connection: Optional[str]) -> str:
    """perform_query's descriptor_query configuration."""
    if connection:
        return ("  :descriptor_query:type                        db\n"
                "  :descriptor_query:db:conn_str                 " + connection)
    return ("  :descriptor_query:type                        csv\n"
            "  :descriptor_query:csv:database_folder         " + database_folder)


def _select_result_store(pipe_text: str, database_folder: str, connection: Optional[str]) -> str:
    """Rewrite perform_query's descriptor_query lines in the installed
    outer pipe for the session's backend."""
    lines = []
    for line in pipe_text.splitlines():
        stripped = line.strip()
        if stripped.startswith(":descriptor_query:") or \
                stripped.startswith("#:descriptor_query:"):
            continue
        lines.append(line)
        if stripped.startswith(":unused_descriptors_as_negative"):
            lines.append(_descriptor_query_lines(database_folder, connection))
    return "\n".join(lines) + "\n"


def _session_hash_model(pipe_text: str, database: Path, backend: str) -> str:
    """Select the hash model used to write this index's codes."""
    from viame.descriptors.index_descriptors import list_index_bundles, read_bundle_manifest
    itq = database / "ITQ"
    models = set()
    if backend == BACKEND_FILES:
        for name in list_index_bundles(database):
            manifest = read_bundle_manifest(database, name) or {}
            if manifest.get("itq_model"):
                models.add(manifest["itq_model"])
    elif not (itq / "lsh_hash_codes.npy").is_file():
        return re.sub(r"(:use_lsh_index\s+)true", r"\g<1>false", pipe_text)
    if not models:
        models = {p.name[len("itq.model."):-len(".rotation.npy")]
                  for p in itq.glob("itq.model.*.rotation.npy")}
    if len(models) == 1:
        suffix = models.pop()
        match = re.fullmatch(r"b(\d+)_i\d+_r-?\d+", suffix)
        if match and all((itq / f"itq.model.{suffix}.{part}.npy").is_file()
                         for part in ("rotation", "mean_vec")):
            pipe_text = pipe_text.replace("itq.model.b256_i100_r0.", f"itq.model.{suffix}.")
            return re.sub(r"(:lsh_bit_length\s+)\d+", r"\g<1>" + match[1], pipe_text)
    # Codes produced by different rotations cannot share an LSH index.
    return re.sub(r"(:use_lsh_index\s+)true", r"\g<1>false", pipe_text)


def _write_session_pipes(index_dir: str, port: Optional[int],
                         installed_pipe: str, primary: bool,
                         backend: str = BACKEND_FILES, host: str = "127.0.0.1") -> str:
    """Generate CWD-independent pipeline files for a session: an outer pipe
    plus a copy of the inner query_and_iqr.pipe, all with absolute index
    paths. The primary session gets the full installed pipeline (including
    the exemplar descriptor path); secondaries get a reduced query-only
    pipeline so heavy formulation models load once. Returns the outer pipe
    path."""
    session_dir = os.path.join(index_dir, ".session")
    os.makedirs(session_dir, exist_ok=True)

    installed_dir = os.path.dirname(installed_pipe)
    database_folder = os.path.join(index_dir, "database")

    connection = None
    if backend == BACKEND_POSTGRES:
        quoted_host = host.replace("'", "''")
        connection = f"postgresql:host='{quoted_host}';port={int(port)};dbname=postgres;user=postgres"

    # Inner pipe: absolute database folder
    inner_src = os.path.join(installed_dir, "query_and_iqr.pipe")
    with open(inner_src) as f:
        inner = f.read()
    inner = inner.replace(
        ":database_folder                             database",
        f":database_folder                             {database_folder}")
    if connection:
        inner = inner.replace("  :descriptor_index_dir                        $CONFIG{global:database_folder}",
                              "  :conn_str                                    " + connection)
    inner = _session_hash_model(inner, Path(database_folder), backend)
    inner_path = os.path.join(session_dir, "query_and_iqr.pipe")
    with open(inner_path, "w") as f:
        f.write(inner)

    outer_path = os.path.join(session_dir, "query_retrieval.pipe")
    if primary:
        # Full installed pipeline, rewritten to be CWD/port independent
        with open(installed_pipe) as f:
            outer = f.read()
        outer = _select_result_store(outer, database_folder, connection)
        outer = outer.replace(
            ":database_folder                             database",
            f":database_folder                             {database_folder}")
        outer = outer.replace(
            ":query_folder                                database/Queries",
            f":query_folder                                {database_folder}/Queries")
        outer = outer.replace(
            "relativepath image_pipeline_file =           "
            "query_image_exemplar.pipe",
            ":image_pipeline_file                         "
            f"{os.path.join(installed_dir, 'query_image_exemplar.pipe')}")
        outer = outer.replace(
            "relativepath external_pipeline_file =         query_and_iqr.pipe",
            f":external_pipeline_file                       {inner_path}")
        with open(outer_path, "w") as f:
            f.write(outer)
    else:
        with open(outer_path, "w") as f:
            f.write(SECONDARY_OUTER_PIPE.format(
                inner_pipe=inner_path,
                database_folder=database_folder,
                descriptor_query=_descriptor_query_lines(database_folder, connection),
            ))
    return outer_path


_plugins_loaded = False


def _load_plugins() -> None:
    """Register every plugin, Python ones included, once per process.

    With Python as the host, the plugin manager's Python discovery only sees
    implementation classes already imported, so the Python plugin modules
    (SPROKIT_PYTHON_MODULES) are imported first. Without this, rf_detr, the
    query pipeline's generic detector, is not found and the pipeline fails
    its configuration check."""
    global _plugins_loaded
    if not _plugins_loaded:
        from viame.modules import modules as vital_modules
        from viame.modules import module_loader
        module_loader.load_python_modules()
        vital_modules.load_known_modules()
        _plugins_loaded = True


# --------------------------------------------------------------------------
# Query session: one open index + embedded pipeline + evolving IQR model
# --------------------------------------------------------------------------
class QuerySession:
    """Wraps one index directory's embedded query pipeline."""

    def __init__(self, index_dir: str, primary: bool,
                 pipeline_file: str,
                 backend: str = BACKEND_FILES):
        # Import lazily so --help etc. work without a full VIAME environment.
        from viame.adapters import adapter_data_set, embedded_pipeline
        from viame import types as kvt

        _load_plugins()

        self._ads = adapter_data_set
        self._kvt = kvt

        self.index_dir = os.path.abspath(index_dir)
        self.primary = primary
        self.backend = backend
        self.computed_model: Optional[Any] = None  # backend-owned VectorUChar
        self.query_id: str = ""
        # Cumulative feedback (refs resolved to plain instance ids)
        self.cumulative_positive: List[int] = []
        self.cumulative_negative: List[int] = []
        # Raw results of the latest response, by instance id
        self.last_results: Dict[int, Any] = {}
        self._bundle_vectors: Dict[str, Optional[Tuple[Dict[str, int], Any]]] = {}

        if backend == BACKEND_FILES and not os.path.isdir(
                os.path.join(self.index_dir, "database", "ITQ")):
            raise ValueError(
                f"{index_dir} does not contain a built search index "
                "(missing database/ITQ)")

        self._postgres = PostgresInstance(self.index_dir) if backend == BACKEND_POSTGRES else None
        self.port = None
        try:
            if self._postgres:
                self.port = self._postgres.open()
            pipe_path = _write_session_pipes(
                self.index_dir, self.port, pipeline_file, primary, backend,
                self._postgres.host if self._postgres else "127.0.0.1")
            pipe_dir = os.path.dirname(pipe_path)

            _log(f"Building query pipeline for {self.index_dir} "
                 f"({'primary' if primary else 'secondary'})")
            self._pipeline = embedded_pipeline.EmbeddedPipeline()
            # def_dir anchors `relativepath` config entries (e.g. the inner
            # query_and_iqr.pipe) to the pipe file rather than the CWD.
            self._pipeline.build_pipeline(pipe_path, pipe_dir)
            self._pipeline.start()
            self._input_ports = set(self._pipeline.input_port_names())
            _log(f"Index opened: {self.index_dir}")

        except Exception:
            if self._postgres:
                self._postgres.close()
            raise

    # -------------------------------------------------------------- helpers
    def _send(self, **populated: Any) -> None:
        """Send one adapter data set populating the given ports and typed
        nulls on every other input port the pipeline exposes."""
        ids = self._ads.AdapterDataSet.create()
        for port in self._input_ports:
            if port in populated and populated[port] is not None:
                ids[port] = populated[port]
            else:
                type_name = ("uchar_vector" if port == "iqr_model" else port)
                ids.add_nullptr(port, type_name)  # port names match type names
        self._pipeline.send(ids)

    def _receive(self) -> Dict[str, Any]:
        """Receive one adapter data set; return {port: value}."""
        ods = self._pipeline.receive()
        if ods.is_end_of_data():
            raise RuntimeError("Query pipeline terminated unexpectedly")
        out = {}
        for port, _datum in ods:
            try:
                out[port] = ods[port]
            except TypeError:
                _log(f"Ignoring unconvertible output port: {port}")
        return out

    def capture_outputs(self, out: Dict[str, Any]) -> Dict[str, Any]:
        """Store the computed model and return raw result lists."""
        response: Dict[str, Any] = {}
        if out.get("iqr_model") is not None and len(out["iqr_model"]):
            self.computed_model = out["iqr_model"]
            response["model_available"] = True
        if out.get("query_result") is not None:
            response["results"] = list(out["query_result"])
            self.last_results = {
                qr.instance_id: qr for qr in response["results"]}
            if response["results"] and not self.query_id:
                # Auto-query fast path: adopt the backend-assigned query id
                self.query_id = _uid_str(response["results"][0].query_id)
        if out.get("feedback_request"):
            response["feedback_requests"] = list(out["feedback_request"])
        return response

    def make_query(self, descriptors: List[Any], threshold: float) -> Any:
        kvt = self._kvt
        if not self.query_id:
            self.query_id = f"DIVE-QUERY-{os.path.basename(self.index_dir)}"
        query = kvt.DatabaseQuery()
        query.id = kvt.UID(self.query_id)
        query.type = kvt.query_type.SIMILARITY
        query.threshold = threshold
        query.descriptors = descriptors
        return query

    # ------------------------------------------------------------- commands
    def formulate(self, image_path: str,
                  boxes: Optional[List[List[float]]]) -> Dict[str, Any]:
        """Primary-session only: compute exemplar descriptors (and, when
        boxes are given, the pipeline auto-runs the first query)."""
        kvt = self._kvt
        request = kvt.DescriptorRequest()
        request.id = kvt.UID("DIVE-QF")
        request.data_location = os.path.abspath(image_path)
        if boxes:
            request.spatial_regions = [
                kvt.BoundingBoxI(int(b[0]), int(b[1]), int(b[2]), int(b[3]))
                for b in boxes]
        self._send(descriptor_request=request)
        out = self._receive()
        response = self.capture_outputs(out)
        response["descriptors"] = list(out.get("track_descriptor_set") or [])
        return response

    def process_query(self, descriptors: List[Any], threshold: float,
                      model: Optional[Any]) -> Dict[str, Any]:
        query = self.make_query(descriptors, threshold)
        self._send(database_query=query, iqr_model=model)
        return self.capture_outputs(self._receive())

    def refine(self, positive_ids: List[int],
               negative_ids: List[int]) -> Dict[str, Any]:
        kvt = self._kvt
        feedback = kvt.IQRFeedback()
        feedback.query_id = kvt.UID(self.query_id)
        feedback.positive_ids = [int(i) for i in positive_ids]
        feedback.negative_ids = [int(i) for i in negative_ids]
        self._send(iqr_feedback=feedback, iqr_model=self.computed_model)
        return self.capture_outputs(self._receive())

    @property
    def feedback_count(self) -> int:
        return len(self.cumulative_positive) + len(self.cumulative_negative)

    def reset_query_state(self) -> None:
        self.computed_model = None
        self.query_id = ""
        self.cumulative_positive = []
        self.cumulative_negative = []
        self.last_results = {}

    def _bundle(self, stream: str) -> Optional[Tuple[Dict[str, int], Any]]:
        """uid -> row map and descriptor matrix of a file-backed stream."""
        if stream not in self._bundle_vectors:
            import numpy as np
            database = os.path.join(self.index_dir, "database")
            uids_path = os.path.join(database, stream + "_uids.txt")
            npy_path = os.path.join(database, stream + "_descriptors.npy")
            loaded = None
            if os.path.exists(uids_path) and os.path.exists(npy_path):
                try:
                    with open(uids_path) as f:
                        rows = {line.strip(): i for i, line in enumerate(f)
                                if line.strip()}
                    loaded = (rows, np.load(npy_path, mmap_mode="r"))
                except Exception as e:
                    _log(f"Unable to read descriptor bundle {stream}: {e}")
            self._bundle_vectors[stream] = loaded
        return self._bundle_vectors[stream]

    def result_vector(self, qr: Any) -> Optional[Any]:
        """The descriptor vector behind a result: the one it carries, or
        the stored row of its stream's bundle (the file-backed query
        engine hands results only uids and history)."""
        descriptors = qr.descriptors
        if not descriptors:
            return None
        td = descriptors[0]
        vector = _descriptor_vector(td)
        if vector is not None:
            return vector
        if self._postgres:
            from viame.descriptors.index_descriptors import PostgresDescriptorSource
            source = PostgresDescriptorSource(host=self._postgres.host, port=self.port)
            _, vectors = source.get_descriptors(uids=[_uid_str(td.uid)])
            return vectors[0] if len(vectors) else None
        bundle = self._bundle(qr.stream_id)
        if bundle is None:
            return None
        rows, matrix = bundle
        row = rows.get(_uid_str(td.uid))
        if row is None or row >= len(matrix):
            return None
        import numpy as np
        return np.asarray(matrix[row], dtype=np.float64)

    def close(self) -> None:
        try:
            self._pipeline.send_end_of_input()
            while not self._pipeline.at_end():
                ods = self._pipeline.receive()
                if ods.is_end_of_data():
                    break
        except Exception as e:
            _log(f"Error winding down pipeline: {e}")
        try:
            self._pipeline.stop()
        except Exception:
            pass
        if self._postgres:
            self._postgres.close()
        _log(f"Index closed: {self.index_dir}")


def _uid_str(uid: Any) -> str:
    try:
        return uid.value()
    except Exception:
        return str(uid)


def _descriptor_vector(td: Any) -> Optional[Any]:
    """A track descriptor's values as an array, or None when it has none."""
    import numpy as np
    try:
        if not td.has_descriptor():
            return None
        size = td.descriptor_size()
    except Exception:
        return None
    if size <= 0:
        return None
    return np.fromiter((td[i] for i in range(size)), dtype=np.float64,
                       count=size)


def embed_around(center: Any, vectors: Any) -> Tuple[List[List[float]],
                                                     List[float]]:
    """Project descriptor vectors into 3D around a center vector.

    Offsets from the center are projected onto their own three principal
    axes (an uncentered PCA, so the center maps to the origin and the
    projected radius of each point approximates its distance from the
    center). Component signs are fixed so the layout is stable between
    calls. Returns the positions and the full-dimensional distances.
    """
    import numpy as np
    offsets = np.asarray(vectors, dtype=np.float64).reshape(-1, len(center))
    offsets = offsets - np.asarray(center, dtype=np.float64)
    if offsets.shape[0] == 0:
        return [], []
    distances = np.linalg.norm(offsets, axis=1)
    _u, _s, vt = np.linalg.svd(offsets, full_matrices=False)
    axes = vt[:3]
    for i in range(axes.shape[0]):
        peak = np.argmax(np.abs(axes[i]))
        if axes[i][peak] < 0:
            axes[i] = -axes[i]
    positions = np.zeros((offsets.shape[0], 3))
    positions[:, :axes.shape[0]] = offsets @ axes.T
    return positions.tolist(), distances.tolist()


def _serialize_result(qr: Any, session: int, index_dir: str,
                      relevancy: Optional[float] = None) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "ref": f"{session}:{qr.instance_id}",
        "session": session,
        "index_dir": index_dir,
        "instance_id": qr.instance_id,
        "query_id": _uid_str(qr.query_id),
        "stream_id": qr.stream_id,
        "relevancy_score": (relevancy if relevancy is not None
                            else qr.relevancy_score),
        "start_frame": None,
        "end_frame": None,
        "tracks": [],
    }
    for key, ts in (("start_frame", qr.start_time()),
                    ("end_frame", qr.end_time())):
        try:
            if ts is not None and ts.has_valid_frame():
                result[key] = ts.get_frame()
        except Exception:
            pass
    track_set = qr.tracks
    if track_set is not None:
        for track in track_set.tracks():
            states = []
            for state in track:
                entry = {"frame": state.frame_id}
                detection = getattr(state, "detection", None)
                detection = detection() if callable(detection) else None
                if detection is not None:
                    box = detection.bounding_box
                    entry["bbox"] = [box.min_x(), box.min_y(),
                                     box.max_x(), box.max_y()]
                states.append(entry)
            result["tracks"].append({"id": track.id, "states": states})
    return result


def _parse_ref(ref: Any) -> Tuple[int, int]:
    """Parse a result reference: "<session>:<instance_id>" or a bare
    instance id (session 0, single-index compatibility)."""
    if isinstance(ref, str) and ":" in ref:
        session, instance = ref.split(":", 1)
        return int(session), int(instance)
    return 0, int(ref)


# --------------------------------------------------------------------------
# Service loop
# --------------------------------------------------------------------------
class QueryService:
    def __init__(self, pipeline_file: Optional[str],
                 protocol_out: Optional[Any] = None):
        self._pipeline_file = pipeline_file
        self._sessions: List[QuerySession] = []
        self._descriptors: List[Any] = []
        self._protocol_out = protocol_out if protocol_out is not None else sys.stdout

    def _resolve_pipeline_file(self, override: Optional[str]) -> str:
        candidates = [override, self._pipeline_file]
        install = os.environ.get("VIAME_INSTALL")
        if install:
            candidates.append(os.path.join(
                install, "configs", "pipelines",
                "query_retrieval_and_iqr.pipe"))
        for candidate in candidates:
            if candidate and os.path.exists(candidate):
                return os.path.abspath(candidate)
        raise ValueError(
            "Unable to locate query_retrieval_and_iqr.pipe; pass "
            "--pipeline-file or set VIAME_INSTALL")

    # ----------------------------------------------------------- federation
    def _close_all(self) -> None:
        for session in reversed(self._sessions):
            try:
                session.close()
            except Exception as e:
                _log(f"Error closing {session.index_dir}: {e}")
        self._sessions = []
        self._descriptors = []

    def _open(self, index_dirs: List[str],
              pipeline_override: Optional[str],
              backend: Optional[str] = None) -> Dict[str, Any]:
        self._close_all()
        pipeline_file = self._resolve_pipeline_file(pipeline_override)
        opened: List[str] = []
        backends: List[str] = []
        try:
            for i, index_dir in enumerate(index_dirs):
                session_backend = normalize_backend(backend, index_dir)
                self._sessions.append(QuerySession(
                    index_dir, primary=(i == 0),
                    pipeline_file=pipeline_file,
                    backend=session_backend))
                opened.append(os.path.abspath(index_dir))
                backends.append(session_backend)
        except Exception:
            self._close_all()
            raise
        return {"success": True, "index_dirs": opened, "backends": backends}

    def _merge(self, per_session: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge per-session raw outputs into one ranked response."""
        results: List[Dict[str, Any]] = []
        feedback: List[Dict[str, Any]] = []
        model_available = False
        for i, response in enumerate(per_session):
            if response is None:
                continue
            index_dir = self._sessions[i].index_dir
            for qr in response.get("results", []):
                results.append(_serialize_result(qr, i, index_dir))
            for qr in response.get("feedback_requests", []):
                feedback.append(_serialize_result(qr, i, index_dir))
            if response.get("model_available"):
                model_available = True
        results.sort(key=lambda r: -r["relevancy_score"])
        merged: Dict[str, Any] = {
            "success": True,
            "results": results[:MERGED_RESULT_LIMIT],
        }
        if feedback:
            merged["feedback_requests"] = feedback
        if model_available:
            merged["model_available"] = True
        return merged

    def _canonical_session(self) -> Optional[QuerySession]:
        """The session whose model is broadcast to feedback-less sessions:
        the one with the most accumulated adjudications and a model."""
        best = None
        for session in self._sessions:
            if session.computed_model is None:
                continue
            if best is None or session.feedback_count > best.feedback_count:
                best = session
        return best

    # ------------------------------------------------------------- commands
    def _formulate_query(self, exemplars: List[Dict[str, Any]]) -> Dict[str, Any]:
        for exemplar in exemplars:
            if not os.path.exists(exemplar["image_path"]):
                raise ValueError(f"Exemplar image not found: {exemplar['image_path']}")

        for session in self._sessions:
            session.reset_query_state()

        primary = self._sessions[0]
        self._descriptors = []
        for exemplar in exemplars:
            primary_out = primary.formulate(exemplar["image_path"], exemplar.get("boxes"))
            self._descriptors.extend(primary_out.pop("descriptors"))

        per_session: List[Optional[Dict[str, Any]]] = [primary_out]
        # The primary auto-ran a query per exemplar that had boxes, each over
        # that exemplar alone; without boxes it emits an empty result list.
        # Either way a multi-exemplar query, or one without results, is run
        # explicitly over all descriptors.
        if len(exemplars) > 1 or not primary_out.get("results"):
            per_session[0] = primary.process_query(self._descriptors, 0.0, None)
        for session in self._sessions[1:]:
            per_session.append(
                session.process_query(self._descriptors, 0.0, None))

        merged = self._merge(per_session)
        merged["descriptor_count"] = len(self._descriptors)
        return merged

    def _process_query(self, threshold: float,
                       iqr_model_b64: Optional[str]) -> Dict[str, Any]:
        if not self._descriptors:
            raise ValueError(
                "No query descriptors available; run formulate_query first")
        model = None
        if iqr_model_b64:
            model = self._model_from_b64(iqr_model_b64)
        per_session = [
            session.process_query(self._descriptors, threshold, model)
            for session in self._sessions]
        return self._merge(per_session)

    def _refine(self, positive_refs: List[Any],
                negative_refs: List[Any]) -> Dict[str, Any]:
        if not positive_refs and not negative_refs:
            raise ValueError("No feedback provided")

        positives: Dict[int, List[int]] = {}
        negatives: Dict[int, List[int]] = {}
        for ref in positive_refs:
            session, instance = _parse_ref(ref)
            positives.setdefault(session, []).append(instance)
        for ref in negative_refs:
            session, instance = _parse_ref(ref)
            negatives.setdefault(session, []).append(instance)

        for idx in list(positives) + list(negatives):
            if idx < 0 or idx >= len(self._sessions):
                raise ValueError(f"Unknown session in feedback ref: {idx}")

        per_session: List[Optional[Dict[str, Any]]] = [None] * len(self._sessions)

        # Sessions receiving feedback (new this round, or resent cumulative
        # so re-ranking stays consistent) refine with their own model.
        for i, session in enumerate(self._sessions):
            new_pos = positives.get(i, [])
            new_neg = negatives.get(i, [])
            session.cumulative_positive.extend(
                p for p in new_pos if p not in session.cumulative_positive)
            session.cumulative_negative.extend(
                n for n in new_neg if n not in session.cumulative_negative)
            if session.feedback_count > 0:
                per_session[i] = session.refine(
                    session.cumulative_positive, session.cumulative_negative)

        # Sessions with no feedback at all are re-scored with the canonical
        # model so their results stay comparable with adjudicated sessions.
        canonical = self._canonical_session()
        for i, session in enumerate(self._sessions):
            if per_session[i] is None:
                model = canonical.computed_model if canonical else None
                per_session[i] = session.process_query(
                    self._descriptors, 0.0, model)

        return self._merge(per_session)

    def _layout_results(self, refs: List[Any]) -> Dict[str, Any]:
        import numpy as np
        exemplars = [v for v in (_descriptor_vector(td)
                                 for td in self._descriptors)
                     if v is not None]
        if not exemplars:
            raise ValueError(
                "No query descriptors available; run formulate_query first")
        center = np.mean(np.stack(exemplars), axis=0)
        kept: List[str] = []
        missing: List[str] = []
        vectors: List[Any] = []
        for ref in refs:
            session_idx, instance = _parse_ref(ref)
            if session_idx < 0 or session_idx >= len(self._sessions):
                raise ValueError(f"Unknown session in result ref: {ref}")
            qr = self._sessions[session_idx].last_results.get(instance)
            vector = (self._sessions[session_idx].result_vector(qr)
                      if qr is not None else None)
            if vector is None or len(vector) != len(center):
                missing.append(str(ref))
                continue
            kept.append(str(ref))
            vectors.append(vector)
        positions, distances = embed_around(center, vectors)
        return {
            "success": True,
            "dimensions": int(len(center)),
            "points": [
                {"ref": ref, "position": position, "distance": distance}
                for ref, position, distance
                in zip(kept, positions, distances)],
            "missing": missing,
        }

    def _export_model(self, output_path: Optional[str]) -> Dict[str, Any]:
        canonical = self._canonical_session()
        if canonical is None or canonical.computed_model is None:
            raise ValueError(
                "No trained IQR model available; refine a query first")
        model_bytes = bytes(bytearray(canonical.computed_model))
        if output_path:
            with open(output_path, "wb") as f:
                f.write(model_bytes)
            _log(f"Exported IQR model to {output_path}")
        return {"success": True,
                "model_b64": base64.b64encode(model_bytes).decode("ascii"),
                "output_path": output_path}

    def _model_from_b64(self, model_b64: str) -> Any:
        from viame.adapters import adapter_data_set
        return adapter_data_set.VectorUChar(
            list(base64.b64decode(model_b64.encode("ascii"))))

    def _remove_streams(self, index_dir: str, streams: List[str],
                        backend: Optional[str] = None) -> Dict[str, Any]:
        """Remove the given streams from an index: their bundle files are
        deleted. An open session on the index is closed, since its in-memory
        descriptor index still holds the removed vectors."""
        index_dir = os.path.abspath(index_dir)
        if not streams:
            return {"success": True, "closed_session": False}

        open_session = next(
            (s for s in self._sessions if s.index_dir == index_dir), None)
        selected = normalize_backend(
            backend or (open_session.backend if open_session else None), index_dir)
        if selected == BACKEND_POSTGRES:
            raise ValueError("Existing PostgreSQL indexes are opened for reading")

        removed = remove_stream_files(index_dir, streams)
        closed = False
        if open_session is not None:
            self._close_all()
            closed = True
        _log(f"Removed streams {streams} from {index_dir} "
             f"({len(removed)} files)")
        return {"success": True, "closed_session": closed,
                "removed_files": removed}

    def _status(self) -> Dict[str, Any]:
        return {
            "success": True,
            "index_open": bool(self._sessions),
            "index_dirs": [s.index_dir for s in self._sessions],
            "backends": [s.backend for s in self._sessions],
            "descriptor_count": len(self._descriptors),
            "model_available": any(
                s.computed_model is not None for s in self._sessions),
        }

    def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        command = request.get("command")

        if command == "open_index":
            dirs = request.get("index_dirs")
            if not dirs:
                dirs = [request["index_dir"]]
            return self._open(dirs, request.get("pipeline_file"),
                              request.get("backend"))

        if command == "close_index":
            self._close_all()
            return {"success": True}

        if command == "remove_streams":
            return self._remove_streams(
                request["index_dir"], request["streams"],
                request.get("backend"))

        if command == "status":
            return self._status()

        if not self._sessions:
            raise ValueError(f"No index open (required for '{command}')")

        if command == "formulate_query":
            exemplars = request.get("exemplars") or [
                {"image_path": request["image_path"], "boxes": request.get("boxes")}]
            return self._formulate_query(exemplars)
        if command == "process_query":
            return self._process_query(
                threshold=request.get("threshold", 0.0),
                iqr_model_b64=request.get("iqr_model_b64"))
        if command == "refine":
            return self._refine(
                request.get("positive_ids", []),
                request.get("negative_ids", []))
        if command == "export_model":
            return self._export_model(request.get("output_path"))
        if command == "layout_results":
            return self._layout_results(request.get("refs", []))

        raise ValueError(f"Unknown command: {command}")

    def run(self) -> None:
        _log("Service started, waiting for requests...")

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue

            request_id = None
            try:
                request = json.loads(line)
                request_id = request.get("id")

                if request.get("command") == "shutdown":
                    _log("Shutdown requested")
                    self._close_all()
                    self._respond({"id": request_id, "success": True,
                                   "message": "Shutting down"})
                    break

                response = self.handle_request(request)
                response["id"] = request_id
                self._respond(response)

            except json.JSONDecodeError as e:
                self._respond({"id": request_id, "success": False,
                               "error": f"Invalid JSON: {e}"})
            except Exception as e:
                _log(f"Error processing request: {e}")
                import traceback
                traceback.print_exc(file=sys.stderr)
                self._respond({"id": request_id, "success": False,
                               "error": str(e)})

        # Always release the pipelines on exit (including stdin
        # EOF when the parent process dies without sending shutdown).
        try:
            self._close_all()
        except Exception:
            pass
        _log("Service shutting down")

    def _respond(self, response: Dict[str, Any]) -> None:
        self._protocol_out.write(json.dumps(response) + "\n")
        self._protocol_out.flush()


def main():
    parser = argparse.ArgumentParser(
        description="VIAME video query / IQR service",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--pipeline-file",
        default=None,
        help="Query pipeline to run (defaults to "
             "$VIAME_INSTALL/configs/pipelines/query_retrieval_and_iqr.pipe)",
    )
    parser.add_argument(
        "--viame-path",
        default=None,
        help="Path to VIAME install directory (sets VIAME_INSTALL env var)",
    )
    args = parser.parse_args()

    if args.viame_path:
        os.environ["VIAME_INSTALL"] = args.viame_path

    # Reserve the real stdout for the NDJSON protocol and route every other
    # stdout writer -- including C/C++ pipeline code and plugin loaders that
    # print below the Python layer -- to stderr, so stray output can never
    # corrupt the protocol stream.
    protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    service = QueryService(args.pipeline_file, protocol_out)
    try:
        service.run()
    except KeyboardInterrupt:
        _log("Interrupted")
    except Exception as e:
        _log(f"Fatal error: {e}")
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
