"""Exercise the optional readers against an isolated database with main's schema."""
import csv
import json
import pickle
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest


def _check_fetch(directory, connection):
    from viame.adapters.adapter_data_set import AdapterDataSet
    from viame.adapters.embedded_pipeline import EmbeddedPipeline
    from viame.pipeline import datum

    pipe = directory / "fetch.pipe"
    pipe.write_text(
        "config _scheduler\n  :type pythread_per_process\n"
        "process input :: input_adapter\nprocess output :: output_adapter\n"
        f"process fetch :: fetch_descriptors_db\n  :conn_str {connection}\n"
        "connect from input.ids to fetch.string_vector\n"
        "connect from fetch.descriptor_set to output.vectors\n")
    pipeline = EmbeddedPipeline()
    pipeline.build_pipeline(str(pipe))
    pipeline.start()
    packet = AdapterDataSet.create()
    packet.add_datum("ids", datum.new_string_vector(datum.VectorString(["b", "missing", "a"])))
    pipeline.send(packet)
    pipeline.send_end_of_input()
    vectors = pipeline.receive().get_port_data("vectors")
    assert [list(v[:]) for v in vectors] == [[-2.0, -2.0], [2.0, 2.0]]
    assert pipeline.receive().is_end_of_data()
    pipeline.wait()


def _check_iqr(directory, connection, algorithm):
    from viame.adapters.adapter_data_set import AdapterDataSet
    from viame.adapters.embedded_pipeline import EmbeddedPipeline
    from viame.pipeline import datum

    pipe = directory / f"{algorithm}.pipe"
    pipe.write_text(
        "config _scheduler\n  :type pythread_per_process\n"
        "process input :: input_adapter\nprocess output :: output_adapter\n"
        f"process fetch :: fetch_descriptors_db\n  :conn_str {connection}\n"
        f"process rank :: {algorithm}\n  :conn_str {connection}\n  :use_lsh_index false\n"
        "connect from input.ids to fetch.string_vector\n"
        "connect from input.ids to rank.positive_exemplar_uids\n"
        "connect from input.negative to rank.iqr_negative_uids\n"
        "connect from fetch.descriptor_set to rank.positive_descriptor_set\n"
        "connect from rank.result_uids to output.ids\n"
        "connect from rank.result_scores to output.scores\n"
        "connect from rank.result_model to output.model\n")
    pipeline = EmbeddedPipeline()
    pipeline.build_pipeline(str(pipe))
    pipeline.start()
    packet = AdapterDataSet.create()
    packet.add_datum("ids", datum.new_string_vector(datum.VectorString(["a"])))
    packet.add_datum("negative", datum.new_string_vector(datum.VectorString(["b"])))
    pipeline.send(packet)
    pipeline.send_end_of_input()
    result = pipeline.receive()
    ids = list(result.get_port_data("ids"))
    scores = list(result.get_port_data("scores"))
    assert set(ids) == {"a", "b"}
    ranked = dict(zip(ids, scores))
    assert ranked["a"] > ranked["b"]
    assert len(result.get_port_data("model")) > 0
    assert pipeline.receive().is_end_of_data()
    pipeline.wait()


def _check_desktop_search(index):
    from viame import types
    from viame.types import descriptor
    from viame.descriptors.query_service import QueryService

    service = QueryService(None)
    opened = service.handle_request({"command": "open_index", "index_dir": index})
    assert opened["backends"] == ["postgres"]
    try:
        # Start at the same descriptor boundary as an image exemplar. The
        # two-value vector matches the test index and needs no detector model.
        exemplar = types.TrackDescriptor.create("example")
        exemplar.uid = types.UID("probe")
        vector = descriptor.new_descriptor(2, "d")
        vector[:] = 2.0
        exemplar.set_descriptor(vector)
        service._descriptors = [exemplar]
        result = service.handle_request({"command": "process_query", "threshold": 0})
        rows = result["results"]
        assert len(rows) == 2
        assert {r["stream_id"] for r in rows} == {"fish"}
        assert {t["id"] for r in rows for t in r["tracks"]} == {1, 2}
        refs = [r["ref"] for r in rows]
        layout = service.handle_request({"command": "layout_results", "refs": refs})
        assert not layout["missing"] and len(layout["points"]) == 2
        assert sorted(p["distance"] for p in layout["points"]) == pytest.approx([0, 32**0.5])
        refined = service.handle_request({"command": "refine", "positive_ids": refs[:1],
                                          "negative_ids": refs[1:]})
        assert refined["model_available"]
    finally:
        service.handle_request({"command": "close_index"})


def test_postgresql_index(tmp_path):
    tools = {name: shutil.which(name) for name in ("initdb", "pg_ctl", "psql")}
    if not all(tools.values()) or (hasattr(os, "geteuid") and os.geteuid() == 0):
        pytest.skip("A non-root user and PostgreSQL server tools are required to create a test cluster")
    install = Path(os.environ["VIAME_INSTALL"])
    configs = Path(__file__).resolve().parents[3] / "configs/pipelines"
    # The Unix socket path has a system length limit. The private socket directory
    # also isolates this cluster from any PostgreSQL instance on the workstation.
    with tempfile.TemporaryDirectory(prefix="viamepg-") as directory:
        index_dir = Path(directory) / "index"
        data = index_dir / "database" / "SQL"
        data.parent.mkdir(parents=True)
        subprocess.run([tools["initdb"], "-D", data, "-U", "postgres", "--no-locale", "-N", "-A", "trust"], check=True)
        subprocess.run([tools["pg_ctl"], "-D", data, "-l", str(data / "server.log"),
                        "-o", f"-c listen_addresses='' -k {directory}", "-w", "start"], check=True)
        try:
            psql = [tools["psql"], "-X", "-v", "ON_ERROR_STOP=1", "-h", directory,
                    "-U", "postgres", "-d", "postgres"]
            subprocess.run(psql + ["-f", configs / "sql_init_table.sql"], check=True)
            subprocess.run(psql, text=True, input="""
                INSERT INTO object_track VALUES
                    (2,0,'fish',1750000000000000,100,100,140,160,1),
                    (1,0,'fish',1750000000000000,10,20,40,60,1);
                INSERT INTO track_descriptor VALUES ('a','example','fish'),('b','example','fish');
                INSERT INTO track_descriptor_track VALUES ('a',1),('b',2);
                INSERT INTO track_descriptor_history VALUES
                    ('a',0,1750000000000003,10,20,40,60,NULL,NULL,NULL,NULL),
                    ('b',0,1750000000000003,100,100,140,160,1,2,3,4);
                INSERT INTO descriptor VALUES
                    ('a','fish',ARRAY[2.0,2.0],2),('b','fish',ARRAY[-2.0,-2.0],2);
            """, check=True)
            models = tmp_path / "category_models"
            models.mkdir()
            (models / "fish.svm").write_text(
                "svm_type c_svc\nkernel_type linear\nnr_class 2\ntotal_sv 2\nrho 0\n"
                "label 1 -1\nprobA -1\nprobB 0\nnr_sv 1 1\nSV\n1 1:1\n-1 1:-1\n")
            connection = f"postgresql:host={directory};dbname=postgres;user=postgres"
            pipe = install / "configs/pipelines/database_apply_svm_models.pipe"
            subprocess.run(["viame", "runner", pipe,
                            "-s", "reader:reader:db:conn_str=" + connection, "-s", "reader:reader:db:video_name=fish",
                            "-s", "descriptors:conn_str=" + connection, "-s", "descriptors:video_name=fish"],
                           cwd=tmp_path, check=True, timeout=40)
            with (tmp_path / "svm_detections.csv").open() as output:
                rows = list(csv.reader(line for line in output if not line.startswith("#")))
            assert sorted(float(r[-1]) for r in rows) == pytest.approx([0.0179817, 0.981714], abs=1e-5)
            assert all(r[-2] == "fish" for r in rows)
            if os.environ.get("VIAME_TEST_POSTGRES_LOOKUP"):
                subprocess.run([os.environ["VIAME_TEST_POSTGRES_LOOKUP"], connection], check=True)
            _check_fetch(tmp_path, connection)
            for algorithm in ("process_query", "process_query_adaboost"):
                _check_iqr(tmp_path, connection, algorithm)
            # The optional SQL tools read both schemas used by main.
            pytest.importorskip("psycopg2")
            import numpy as np
            pg_env = dict(os.environ, PGHOST=directory, PGUSER="postgres", PGDATABASE="postgres")
            def index(*args):
                return subprocess.check_output(["viame", "index", *args], cwd=tmp_path, env=pg_env, text=True)
            assert "fish" in index("list", "--backend", "postgres")
            assert json.loads(index("status", "--backend", "postgres", "fish"))["count"] == 2
            hashes = tmp_path / "hashes"
            index("hash", "--db-host", directory, "--bit-length", "1", "--output-dir", str(hashes))
            assert set((hashes / "lsh_hash_uids.txt").read_text().splitlines()) == {"a", "b"}
            insert = "INSERT INTO descriptor_index VALUES (%s, %s)"
            import psycopg2
            from contextlib import closing
            with closing(psycopg2.connect(host=directory, dbname="postgres", user="postgres")) as conn:
                with conn, conn.cursor() as cursor:
                    for uid, values in (("a", [2, 2]), ("b", [-2, -2])):
                        cursor.execute(insert, (uid, pickle.dumps(np.array(values), protocol=4)))
            config = {"descriptor_index": {"type": "PostgresDescriptorIndex",
                      "PostgresDescriptorIndex": {"db_host": directory, "table_name": "descriptor_index",
                                                  "element_col": "element"}}}
            config_path = tmp_path / "hash.json"
            config_path.write_text(json.dumps(config))
            legacy = tmp_path / "legacy"
            index("hash", "-c", str(config_path), "--bit-length", "1", "--output-dir", str(legacy))
            assert set((legacy / "lsh_hash_uids.txt").read_text().splitlines()) == {"a", "b"}
            if (install / "configs/pipelines/query_image_exemplar.pipe").is_file():
                subprocess.run([sys.executable, __file__, str(index_dir)], check=True, timeout=110)
            assert subprocess.run([tools["pg_ctl"], "-D", data, "status"]).returncode == 0
        finally:
            subprocess.run([tools["pg_ctl"], "-D", data, "-w", "-m", "fast", "stop"], check=True)

        # A stopped embedded cluster is also usable. Only a server started by
        # the service belongs to it on close.
        from viame.descriptors.query_service import PostgresInstance
        instance = PostgresInstance(index_dir)
        try:
            port = instance.open()
            answer = subprocess.check_output([tools["psql"], "-XAt", "-h", instance.host,
                                              "-p", str(port), "-U", "postgres",
                                              "-c", "SELECT count(*) FROM descriptor"], text=True)
            assert answer.strip() == "2"
        finally:
            instance.close()
        assert subprocess.run([tools["pg_ctl"], "-D", data, "status"]).returncode == 3


if __name__ == "__main__":
    _check_desktop_search(sys.argv[1])
