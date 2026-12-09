import numpy as np
import pytest
import zarr
from fastapi.testclient import TestClient

import server


@pytest.fixture(params=["memory", "local"])
def client(request, tmp_path):
    url = "memory://" if request.param == "memory" else str(tmp_path / "store")
    server.app.state.store = server.make_store(url, {})
    return TestClient(server.app)


def get_region(client, path, region):
    r = client.get(path, params={"region": region})
    assert r.status_code == 200, r.text
    shape = [int(n) for n in r.headers["X-Shape"].split(",")]
    return np.frombuffer(r.content, dtype=r.headers["X-Dtype"]).reshape(shape)


def test_roundtrip(client):
    spec = {"name": "cells", "shape": [2, 3, 100, 120], "axes": "czyx", "chunks": [1, 1, 32, 32], "levels": 3}
    r = client.post("/images", json=spec)
    assert r.status_code == 201, r.text
    assert [lv["shape"] for lv in r.json()["levels"]] == [[2, 3, 100, 120], [2, 3, 50, 60], [2, 3, 25, 30]]
    assert client.post("/images", json=spec).status_code == 409
    assert client.get("/images").json() == ["cells"]

    data = np.arange(2 * 3 * 40 * 50, dtype="uint16").reshape(2, 3, 40, 50)
    r = client.put("/images/cells/levels/0/data", params={"region": ":,:,10:50,20:70"}, content=data.tobytes())
    assert r.status_code == 204, r.text
    assert np.array_equal(get_region(client, "/images/cells/levels/0/data", ":,:,10:50,20:70"), data)

    # the pyramid follows level-0 writes: level-2 pixel j is level-0 pixel 4j
    full = get_region(client, "/images/cells/levels/0/data", "")
    assert np.array_equal(get_region(client, "/images/cells/levels/2/data", ""), full[..., ::4, ::4])

    # wrong body size and out-of-range regions are rejected
    bad = client.put("/images/cells/levels/0/data", params={"region": "0,0,0:2,0:2"}, content=b"\0" * 3)
    assert bad.status_code == 400
    assert client.get("/images/cells/levels/0/data", params={"region": "0,0,0:999"}).status_code == 400

    # structure can change: add a third channel
    r = client.patch("/images/cells", json={"shape": [3, 3, 100, 120]})
    assert r.json()["levels"][1]["shape"] == [3, 3, 50, 60]

    assert client.delete("/images/cells").status_code == 204
    assert client.get("/images/cells").status_code == 404


def test_output_is_ngff_05(client):
    client.post("/images", json={"name": "img", "shape": [64, 64], "axes": "yx", "levels": 2})
    group = zarr.open_group(server.app.state.store, path="img", mode="r")
    assert group.metadata.zarr_format == 3
    ome = group.attrs["ome"]
    assert ome["version"] == "0.5"
    assert [d["path"] for d in ome["multiscales"][0]["datasets"]] == ["0", "1"]
