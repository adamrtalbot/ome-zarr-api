import numpy as np
import pytest
import zarr
from fastapi.testclient import TestClient
from zarr.storage import FsspecStore

from ome_zarr_api import server


STORES = ["memory", "local", "fsspec"]


def use_store(kind, tmp_path):
    """memory and local use zarr's own stores; fsspec runs the FsspecStore path that s3:// uses."""
    url = {"memory": "memory://", "local": str(tmp_path / "store"), "fsspec": f"file://{tmp_path}/store"}[kind]
    if kind == "fsspec":
        server.app.state.store = FsspecStore.from_url(url, storage_options={"auto_mkdir": True})
    else:
        server.app.state.store = server.make_store(url, {})
    server._locks.clear()  # asyncio locks bind to one event loop; each live server has its own


@pytest.fixture(params=STORES)
def client(request, tmp_path):
    use_store(request.param, tmp_path)
    return TestClient(server.app)


def stored(name, level, sel=()):
    """Read straight from the server's store, to check what writes left there."""
    return zarr.open_array(server.app.state.store, path=f"{name}/{level}", mode="r")[sel]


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
    assert np.array_equal(stored("cells", 0, np.s_[:, :, 10:50, 20:70]), data)

    # the pyramid follows level-0 writes: level-2 pixel j is level-0 pixel 4j
    assert np.array_equal(stored("cells", 2), stored("cells", 0)[..., ::4, ::4])

    # wrong body size and out-of-range regions are rejected
    bad = client.put("/images/cells/levels/0/data", params={"region": "0,0,0:2,0:2"}, content=b"\0" * 3)
    assert bad.status_code == 400
    assert client.put("/images/cells/levels/0/data", params={"region": "0,0,0:999"}, content=b"").status_code == 400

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


def test_region_read(client, monkeypatch):
    client.post("/images", json={"name": "img", "axes": "zyx", "shape": [3, 100, 90], "chunks": [1, 32, 32]})
    full = np.arange(3 * 100 * 90, dtype="uint16").reshape(3, 100, 90)
    assert client.put("/images/img/levels/0/data", content=full.tobytes()).status_code == 204

    raw = {"accept-encoding": "identity"}
    r = client.get("/images/img/levels/0/data", params={"region": "1,5:95,3:80"}, headers=raw)
    assert r.status_code == 200 and "content-encoding" not in r.headers
    assert (r.headers["x-shape"], r.headers["x-dtype"], r.headers["x-region"]) == ("1,90,77", "<u2", "1:2,5:95,3:80")
    assert r.headers["content-length"] == str(1 * 90 * 77 * 2)
    assert np.array_equal(np.frombuffer(r.content, "<u2").reshape(1, 90, 77), full[1:2, 5:95, 3:80])

    # memory-bounded: tiny slabs still stream the region in C order
    monkeypatch.setattr(server, "SLAB_BYTES", 4096)
    r = client.get("/images/img/levels/0/data", params={"region": ":,5:95"}, headers=raw)
    assert np.array_equal(np.frombuffer(r.content, "<u2").reshape(3, 90, 90), full[:, 5:95])

    for bad in ("0,0:999", "3", "0,5:5", "0,0,0,0", "x"):
        assert client.get("/images/img/levels/0/data", params={"region": bad}).status_code == 400, bad
    assert client.get("/images/img/levels/1/data").status_code == 404
    assert client.get("/images/nope/levels/0/data").status_code == 404


def test_region_read_gzip(client):
    client.post("/images", json={"name": "img", "axes": "yx", "shape": [512, 512], "chunks": [256, 256]})
    full = (np.add.outer(np.arange(512), np.arange(512)) // 4).astype("uint16")
    client.put("/images/img/levels/0/data", content=full.tobytes())

    with client.stream("GET", "/images/img/levels/0/data", headers={"accept-encoding": "gzip"}) as r:
        wire = b"".join(r.iter_raw())
        assert r.headers["content-encoding"] == "gzip" and "content-length" not in r.headers
        assert r.headers["x-shape"] == "512,512"
    import gzip
    assert gzip.decompress(wire) == full.tobytes() and len(wire) < full.nbytes / 10

    # /zarr/ keys are never gzipped: whole chunks pass through and byte ranges stay 206 on the raw bytes
    chunk = client.get("/zarr/img/0/c/0/0", headers={"accept-encoding": "identity"}).content
    assert len(chunk) > 500
    whole = client.get("/zarr/img/0/c/0/0", headers={"accept-encoding": "gzip"})
    assert "content-encoding" not in whole.headers and whole.content == chunk
    part = client.get("/zarr/img/0/c/0/0", headers={"accept-encoding": "gzip", "range": "bytes=0-99"})
    assert (part.status_code, part.content) == (206, chunk[:100]) and "content-encoding" not in part.headers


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
    assert not stored("em", 1).any()
    assert client.patch("/images/em", json={"shape": [9, 16, 16]}).status_code == 409


def test_client_sdk(live_http):
    from ome_zarr_api import ApiError, Client, ImageSpec

    oz = Client(http=live_http)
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


@pytest.fixture(params=STORES)
def live_http(request, tmp_path):
    """A real uvicorn server on a thread. The client reads through zarr over HTTP, so it needs a real socket."""
    import socket
    import threading
    import time

    import httpx
    import uvicorn

    use_store(request.param, tmp_path)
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

    # download: a .npy written block by block that numpy can memory-map
    assert image.download(tmp_path / "c0.npy", c=0) == (1, 6, 70, 90)
    assert np.array_equal(np.load(tmp_path / "c0.npy", mmap_mode="r")[0], full[0])

    # to_dask: lazy (sees a write made after it was built), pickles, and stores back through the API
    import pickle

    mip = image.to_dask(c=0).max(axis=0)
    assert mip.shape == (70, 90)
    full[0, 0, 0, 0] = 999
    image[0, 0, 0, 0] = 999
    assert np.array_equal(pickle.loads(pickle.dumps(mip)).compute(), full[0].max(axis=0))

    target = oz.create(name="mip", axes="yx", shape=[70, 90], chunks=[32, 32])
    da.store(mip.rechunk((32, 32)), target.levels[0], lock=False)  # concurrent PUTs
    assert np.array_equal(target[...], full[0].max(axis=0))


def test_zarr_view_keys(client):
    client.post("/images", json={"name": "img", "shape": [64, 64], "axes": "yx"})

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


def test_zarr_view_over_http(live_http):
    from ome_zarr_api import Client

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

    # bandwidth for the whole of level 0: compressed chunk keys vs the raw pixels a region read used to send
    chunks = [client.get(f"/zarr/grad/0/c/{i}/{j}") for i in range(2) for j in range(2)]
    assert all(r.status_code == 200 for r in chunks)
    chunk_bytes = sum(len(r.content) for r in chunks)
    print(f"\nzarr chunks {chunk_bytes} B vs raw pixels {full.nbytes} B ({full.nbytes / chunk_bytes:.0f}x)")
    assert chunk_bytes < full.nbytes / 10


def test_client_xarray(live_http):
    from ome_zarr_api import Client

    oz = Client(http=live_http)
    image = oz.create(name="xr", axes="czyx", shape=[2, 4, 40, 60], chunks=[1, 1, 16, 16],
                      scale=[1, 2.0, 0.5, 0.25], levels=2)
    full = np.random.default_rng(1).integers(0, 1000, size=image.shape, dtype="uint16")

    cells = image.to_xarray()  # built before any data exists: proves it reads lazily
    image[...] = full
    assert cells.dims == ("c", "z", "y", "x") and cells.shape == image.shape
    assert list(cells.c.values) == [0, 1]
    assert cells.z.values.tolist() == [0.0, 2.0, 4.0, 6.0] and cells.z.attrs["units"] == "micrometer"

    # select in physical units
    sub = cells.sel(c=1, z=4.1, method="nearest").sel(y=slice(5.0, 9.75))
    assert np.array_equal(sub.values, full[1, 2, 10:20])

    # level 1: same physical extent, coarser spacing
    coarse = image.levels[1].to_xarray()
    assert coarse.y.values[1] == 1.0 and coarse.shape == (2, 4, 20, 30)
    assert np.array_equal(coarse.sel(c=0, z=0).values, full[0, 0, ::2, ::2])


def test_zarr_v3_only(client):
    store = server.app.state.store
    zarr.open_group(store, path="old", mode="w", zarr_format=2, attributes={"multiscales": [{}]})
    assert client.get("/images/old").status_code == 422
    assert client.get("/zarr/old/.zgroup").status_code == 404  # 404 so v3 readers' probes fall through

    # a future zarr_format this zarr-python can't parse is a clear 422, not a 500
    import json

    from zarr.core.buffer import cpu
    zarr.core.sync.sync(store.set("future/zarr.json", cpu.Buffer.from_bytes(
        json.dumps({"zarr_format": 4, "node_type": "group"}).encode())))
    r = client.get("/images/future")
    assert r.status_code == 422 and "zarr_format" in r.json()["detail"]


def test_cors(client):
    client.post("/images", json={"name": "img", "shape": [64, 64], "axes": "yx"})
    r = client.get("/zarr/img/zarr.json", headers={"origin": "https://neuroglancer-demo.appspot.com"})
    assert r.headers["access-control-allow-origin"] == "*"
    pre = client.options("/zarr/img/0/c/0/0", headers={
        "origin": "https://example.org", "access-control-request-method": "GET",
        "access-control-request-headers": "range"})
    assert pre.status_code == 200 and "range" in pre.headers["access-control-allow-headers"].lower()
    # browser fetch can only read the region headers if they are exposed
    r = client.get("/images/img/levels/0/data", headers={"origin": "https://example.org"})
    exposed = r.headers["access-control-expose-headers"].lower()
    assert all(h in exposed for h in ("x-shape", "x-dtype", "x-region"))


def test_independent_reader_tensorstore(live_http):
    """TensorStore (C++, no shared code with zarr-python) reads what this server writes, over plain HTTP."""
    import tensorstore as ts

    from ome_zarr_api import Client

    base = str(live_http.base_url).rstrip("/")
    image = Client(http=live_http).create(name="ts", axes="czyx", shape=[2, 3, 70, 90], chunks=[1, 1, 32, 32], levels=2)
    full = np.random.default_rng(2).integers(0, 1000, size=image.shape, dtype="uint16")
    image[...] = full

    level0 = ts.open({"driver": "zarr3", "kvstore": f"{base}/zarr/ts/0/"}, read=True).result()
    assert level0.shape == image.shape and level0.dtype.numpy_dtype == np.dtype("uint16")
    assert np.array_equal(level0[1, 2, 10:50, 5:80].read().result(), full[1, 2, 10:50, 5:80])
    level1 = ts.open({"driver": "zarr3", "kvstore": f"{base}/zarr/ts/1/"}, read=True).result()
    assert np.array_equal(level1.read().result(), full[..., ::2, ::2])
