import numpy as np
import pytest
import zarr
from fastapi.testclient import TestClient
from zarr.storage import FsspecStore

from ome_zarr_api import server


@pytest.fixture(params=["memory", "local", "fsspec"])
def client(request, tmp_path):
    """memory and local use zarr's own stores; fsspec runs the FsspecStore path that s3:// uses."""
    url = {"memory": "memory://", "local": str(tmp_path / "store"), "fsspec": f"file://{tmp_path}/store"}[request.param]
    if request.param == "fsspec":
        server.app.state.store = FsspecStore.from_url(url, storage_options={"auto_mkdir": True})
    else:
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


def test_slabs_are_bounded_and_c_ordered(monkeypatch):
    monkeypatch.setattr(server, "SLAB_BYTES", 4096)
    full = np.arange(3 * 8 * 100 * 90, dtype="uint16").reshape(3, 8, 100, 90)
    sel = server.parse_region("1,2:7,5:95,3:80", full.shape)
    pieces = list(server.slabs(sel, (1, 4, 32, 32), 2))
    assert all(server.nbytes(p, 2) <= 4096 for p in pieces)
    joined = np.concatenate([full[p].ravel() for p in pieces])
    assert np.array_equal(joined, full[sel].ravel())


def test_foreign_pyramid_is_left_alone(client):
    # A pyramid that also halves z (like many public datasets) must not get y/x-only updates.
    store = server.app.state.store
    attrs = {"ome": {"version": "0.5", "multiscales": [{"axes": [{"name": a} for a in "zyx"], "datasets": [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]},
        {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [2, 2, 2]}]}]}]}}
    group = zarr.open_group(store, path="em", mode="w", attributes=attrs)
    group.create_array("0", shape=(8, 16, 16), dtype="uint8", fill_value=0)
    group.create_array("1", shape=(4, 8, 8), dtype="uint8", fill_value=0)

    r = client.put("/images/em/levels/0/data", params={"region": "0"}, content=b"\x07" * 256)
    assert r.status_code == 204
    assert not get_region(client, "/images/em/levels/1/data", "").any()
    assert client.patch("/images/em", json={"shape": [9, 16, 16]}).status_code == 409


def test_client_sdk(client):
    from ome_zarr_api import ApiError, Client, ImageSpec

    oz = Client(http=client)
    assert oz.info().read_only is False
    image = oz.create(ImageSpec(name="cells", axes="czyx", shape=[2, 4, 64, 80], chunks=[1, 1, 32, 32], levels=2))
    assert image.dims == "czyx" and image.sizes == {"c": 2, "z": 4, "y": 64, "x": 80}
    assert image.dtype == np.dtype("uint16") and "cells" in oz

    plane = np.arange(64 * 80, dtype="uint16").reshape(64, 80)
    image[1, 2] = plane                                   # int axes dropped, like numpy
    assert np.array_equal(image[1, 2], plane)
    assert np.array_equal(image.read(c=1, z=2), plane)    # same thing by axis name
    assert image[1, 2, 10:20, -5:].shape == (10, 5)
    assert np.array_equal(image.levels[1][1, 2], plane[::2, ::2])

    image.write(7, c=0, z=slice(0, 2))                    # scalar fill
    assert (image[0, :2] == 7).all() and image[0, 2:].sum() == 0

    image = image.resize(c=3)
    assert image.shape == (3, 4, 64, 80) and image.levels[1].shape == [3, 4, 32, 40]

    with pytest.raises(ValueError):                       # pydantic catches it before any request
        ImageSpec(name="bad", axes="xy", shape=[1, 1])
    with pytest.raises(ApiError) as e:
        oz.create(name="cells", shape=[8, 8], axes="yx")
    assert e.value.status == 409
    with pytest.raises(KeyError):
        image.read(q=0)

    image.delete()
    with pytest.raises(ApiError):
        oz.get("cells")


@pytest.fixture
def live_http():
    """A real uvicorn server on a thread: one event loop, real concurrent requests (dask uses threads)."""
    import socket
    import threading
    import time

    import httpx
    import uvicorn

    server.app.state.store = server.make_store("memory://", {})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(server.app, port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    while not srv.started:
        time.sleep(0.01)
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as http:
        yield http
    srv.should_exit = True
    thread.join()


def test_client_streaming_and_lazy(live_http, tmp_path):
    import dask.array as da

    from ome_zarr_api import Client

    client = live_http
    oz = Client(http=client)
    image = oz.create(name="big", axes="czyx", shape=[2, 6, 70, 90], chunks=[1, 2, 32, 32])
    full = np.random.default_rng(0).integers(0, 1000, size=image.shape, dtype="uint16")
    image[...] = full

    # iter_blocks: chunk-aligned pieces that tile the region exactly
    out = np.zeros_like(full[1, :, 5:])
    for where, block in image.iter_blocks(c=1, y=slice(5, None)):
        assert all(s.stop - s.start <= n for s, n in zip(where, image.levels[0].chunks))
        local = (slice(0, 1), *(slice(s.start - o, s.stop - o) for s, o in zip(where[1:], (0, 5, 0))))
        out[None][local] = block
    assert np.array_equal(out, full[1, :, 5:])

    # download: streamed .npy that numpy can memory-map
    assert image.download(tmp_path / "c0.npy", c=0) == (1, 6, 70, 90)
    assert np.array_equal(np.load(tmp_path / "c0.npy", mmap_mode="r")[0], full[0])

    # to_dask: no requests until compute; results can be stored back through the API
    requests = []
    client.event_hooks = {"request": [requests.append], "response": []}
    mip = image.to_dask(c=0).max(axis=0)
    assert requests == [] and mip.shape == (70, 90)
    assert np.array_equal(mip.compute(), full[0].max(axis=0))
    assert len(requests) > 1

    target = oz.create(name="mip", axes="yx", shape=[70, 90], chunks=[32, 32])
    da.store(mip.rechunk((32, 32)), target.levels[0], lock=False)  # concurrent PUTs
    assert np.array_equal(target[...], full[0].max(axis=0))



def test_zarr_view_keys(client, monkeypatch):
    client.post("/images", json={"name": "img", "shape": [64, 64], "axes": "yx"})
    monkeypatch.setattr(server, "ZARR_VIEW", False)
    assert client.get("/zarr/img/zarr.json").status_code == 404
    monkeypatch.setattr(server, "ZARR_VIEW", True)

    meta = client.get("/zarr/img/zarr.json")
    assert meta.headers["content-type"] == "application/json" and meta.json()["zarr_format"] == 3
    assert client.get("/zarr/img/0/c/0/0").status_code == 404  # never written: zarr uses the fill value
    for missing in ("img/nope", "img", "img/0"):  # directories are not keys
        assert client.get(f"/zarr/{missing}").status_code == 404, missing
    # percent-encoded so the HTTP client doesn't normalise the path before sending
    for bad in ("img/%2E%2E/img/zarr.json", "img/%2E/zarr.json", "img//zarr.json"):
        assert client.get(f"/zarr/{bad}").status_code == 400, bad

    for header, expected in (("bytes=0-9", meta.content[:10]), ("bytes=10-", meta.content[10:]),
                             ("bytes=-16", meta.content[-16:])):
        r = client.get("/zarr/img/zarr.json", headers={"range": header})
        assert (r.status_code, r.content) == (206, expected), header


def test_zarr_view_over_http(live_http, monkeypatch):
    from ome_zarr_api import Client

    monkeypatch.setattr(server, "ZARR_VIEW", True)
    client = live_http
    base = f"{str(client.base_url).rstrip('/')}/zarr"
    image = Client(http=client).create(name="grad", axes="yx", shape=[512, 512], chunks=[256, 256], levels=2)
    full = (np.add.outer(np.arange(512), np.arange(512)) // 4).astype("uint16")  # smooth, compresses well
    image[...] = full

    group = zarr.open_group(f"{base}/grad", mode="r")
    assert np.array_equal(group["0"][:], full)
    assert np.array_equal(group["1"][:], full[::2, ::2])

    # sharded arrays read inner chunks with Range requests
    sharded = zarr.open_group(server.app.state.store, path="sh", mode="w")
    sharded.create_array("0", shape=(128, 128), chunks=(32, 32), shards=(128, 128), dtype="uint16")[:] = full[:128, :128]
    assert np.array_equal(zarr.open_group(f"{base}/sh", mode="r")["0"][40:50, 70:90], full[40:50, 70:90])

    # bandwidth for the whole of level 0: compressed chunk keys vs the slice API's raw bytes
    chunks = [client.get(f"/zarr/grad/0/c/{i}/{j}") for i in range(2) for j in range(2)]
    assert all(r.status_code == 200 for r in chunks)
    chunk_bytes = sum(len(r.content) for r in chunks)
    raw_bytes = len(client.get("/images/grad/levels/0/data").content)
    print(f"\nzarr view {chunk_bytes} B vs slice API {raw_bytes} B ({raw_bytes / chunk_bytes:.0f}x)")
    assert chunk_bytes < raw_bytes / 10
