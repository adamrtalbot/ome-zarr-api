# ome-zarr-api

An HTTP server in front of OME-Zarr images, plus a Python SDK. The server holds the storage location and credentials; readers open an image from one URL with any Zarr v3 client, or fetch raw pixel regions with plain HTTP.

> [!WARNING]
> **This is a vibe-coded proof of concept, not a real system.** It exists to test whether the idea has merit. There is no authentication, no production hardening, and nothing is tested beyond what this README says. Don't put data you care about behind it.

## Why

OME-Zarr is fast because clients read chunks straight from POSIX or object storage. The cost is that every client has to know the storage layer: the bucket path, an S3 or GCS driver, credentials, and how chunk keys map to pixels. Writers carry the structure too. Nothing stops a writer from leaving lower pyramid levels stale, writing the wrong dtype, or resizing one level and not the others.

This server moves those concerns to one place:

| Concern | Direct chunk access | This server |
|---|---|---|
| Client needs | zarr + store driver + credentials | any Zarr v3 client and a URL, or just HTTP |
| Storage location | baked into every client | server config (`OZ_STORE`) |
| Reads | chunk keys from storage | the same compressed chunks at `/zarr/...`, or pixel regions |
| Writes | chunk keys | pixel regions (`region=0,10,0:512,0:512`) |
| Validation | none | shape, dtype, bounds and body size checked per write |
| Pyramid | writer updates each level | level-0 writes update lower levels |
| Resize | each level by hand | one `PATCH` resizes every level |

Reading straight from S3:

```python
zarr.open_group("s3://lab-bucket/projects/2026/cells.ome.zarr", storage_options={"key": "...", "secret": "..."})
```

Through the server, the data can sit on S3, GCS or a laptop, and every reader opens one URL:

```python
url = "http://localhost:8000/zarr/cells"

# zarr-python
import zarr
tile = zarr.open_group(url, mode="r")["0"][0, 10, :256, :256]

# TensorStore
import tensorstore as ts
level0 = ts.open({"driver": "zarr3", "kvstore": f"{url}/0/"}).result()
tile = level0[0, 10, :256, :256].read().result()

# This package's SDK, which also writes
from ome_zarr_api import Client
tile = Client("http://localhost:8000")["cells"][0, 10, :256, :256]
```

All three get the same pixels. To move the data, change `OZ_STORE` on the server; readers keep the same URL. Responses carry CORS headers, so browser viewers can fetch chunks from another origin.

Chunks travel compressed. A smooth 512x512 uint16 test image sends 3,727 bytes instead of 524,288 (about 140x less). With Gaussian noise (sigma 20) it is about 1.9x less, and uniform random pixels save nothing. The saving depends on how well your data compresses.

## Thin clients

For clients with no zarr library (curl, a browser, a language without zarr), `GET /images/{name}/levels/{level}/data?region=...` returns the region as raw C-order bytes. `X-Shape`, `X-Dtype` and `X-Region` describe the layout. Send `Accept-Encoding: gzip` and the server gzips the body.

```bash
curl --compressed -D - -o tile.bin 'localhost:8000/images/cells/levels/0/data?region=0,10,0:256,0:256'
```

```js
const r = await fetch("http://localhost:8000/images/cells/levels/0/data?region=0,10,0:256,0:256");
const shape = r.headers.get("X-Shape").split(",").map(Number);    // [1, 1, 256, 256]
const types = { "|u1": Uint8Array, "<u2": Uint16Array, "<i2": Int16Array, "<f4": Float32Array };
const pixels = new types[r.headers.get("X-Dtype")](await r.arrayBuffer());  // little-endian hosts
```

Bytes on the wire for one 512x512 uint16 level: a plain region read, a gzipped one, and the four zarr chunks.

| Image | Raw | gzip | zarr chunks |
|---|---|---|---|
| Smooth gradient | 524,288 | 3,860 | 3,727 |
| Gradient + Gaussian noise (sigma 20) | 524,288 | 297,958 | 274,291 |
| Uniform random | 524,288 | 524,478 | 524,336 |

Tradeoffs: the server decompresses every chunk and gzips it again, gzip lands a few percent above the zarr codec, and the client gets no lazy reads or chunk caching.

## Quick start

```bash
uv sync
OZ_STORE=./data uv run uvicorn ome_zarr_api.server:app --port 8000
```

Swagger UI is at http://localhost:8000/docs; the spec is in [`openapi.json`](openapi.json).

## Configuration

| Variable | Meaning |
|---|---|
| `OZ_STORE` | Store root: a path, `file://`, `memory://`, or an fsspec URL with an async driver (`s3://` ships by default). Each image is a top-level group. |
| `OZ_STORAGE_OPTIONS` | JSON passed to the fsspec filesystem, e.g. `{"anon": true}`. |
| `OZ_READ_ONLY` | `1` rejects every write with `403`. |

Public OME-Zarr 0.5 data from OME-Zarr Open SciVis, read-only (try the image `aneurism.ome.zarr`):

```bash
OZ_STORE=s3://ome-zarr-scivis/v0.5/96x2 \
OZ_STORAGE_OPTIONS='{"anon":true}' OZ_READ_ONLY=1 \
uv run uvicorn ome_zarr_api.server:app
```

## API

| Method | Path | Does |
|---|---|---|
| `GET` | `/images` | List images |
| `POST` | `/images` | Create an empty image with an optional pyramid |
| `GET` | `/images/{name}` | Axes, levels, shapes, chunks, dtype, scale |
| `PATCH` | `/images/{name}` | Resize all levels |
| `DELETE` | `/images/{name}` | Delete an image |
| `GET` | `/images/{name}/levels/{level}/data?region=…` | Read a region as raw C-order bytes |
| `PUT` | `/images/{name}/levels/{level}/data?region=…` | Write a region from raw C-order bytes |
| `GET` | `/zarr/{key}` | Read a store key: metadata JSON or a compressed chunk |

`region` has one entry per axis: `i` (one index, axis kept), `a:b` (half-open) or `:`. Omitted trailing axes mean the whole axis. Reads and writes report the layout in `X-Shape`, `X-Dtype` and `X-Region` headers. The server streams region bodies in pieces of about 32 MiB, so a large read or write never sits whole in memory.

```bash
curl -X POST localhost:8000/images -H 'content-type: application/json' -d '{
  "name": "cells", "axes": "czyx", "shape": [2, 64, 1024, 1024],
  "dtype": "uint16", "scale": [1, 0.5, 0.1, 0.1], "levels": 3
}'
curl localhost:8000/images/cells

head -c $((256*256*2)) /dev/urandom > tile.bin
curl -X PUT 'localhost:8000/images/cells/levels/0/data?region=0,10,0:256,0:256' \
  -H 'content-type: application/octet-stream' --data-binary @tile.bin

curl -o tile.bin 'localhost:8000/images/cells/levels/0/data?region=0,10,0:256,0:256'
curl localhost:8000/zarr/cells/0/zarr.json

curl -X PATCH localhost:8000/images/cells -H 'content-type: application/json' \
  -d '{"shape": [3, 64, 1024, 1024]}'

curl -X DELETE localhost:8000/images/cells
```

## Python SDK

```bash
uv add git+https://github.com/adamrtalbot/ome-zarr-api
```

The client shares the server's pydantic models, so it validates specs before sending them. Images and levels index like numpy arrays. Reads use zarr over HTTP; writes use the region `PUT`.

```python
import numpy as np
from ome_zarr_api import Client, ImageSpec

oz = Client("http://localhost:8000")

image = oz.create(ImageSpec(name="cells", axes="czyx", shape=[2, 64, 1024, 1024],
                            dtype="uint16", scale=[1, 0.5, 0.1, 0.1], levels=3))
image.sizes                               # {'c': 2, 'z': 64, 'y': 1024, 'x': 1024}
image.levels[1].scale                     # [1.0, 0.5, 0.2, 0.2]

plane = (np.random.rand(1024, 1024) * 65535).astype("uint16")
image[0, 10] = plane
tile = image[0, 10, :256, -256:]          # shape (256, 256)

stack = image.read(c=0, z=slice(8, 12))   # shape (4, 1024, 1024)
image.write(0, c=1)                       # fill channel 1 with zeros

thumb = image.levels[2][0, 10]            # lower levels follow level-0 writes
assert np.array_equal(thumb, plane[::4, ::4])

image = image.resize(c=3)                 # add a channel to every level
oz.list()                                 # ['cells']
```

Failed requests raise `ApiError` with the HTTP `status` and the server's `detail`, e.g. `404 image 'missing' not found`.

For data bigger than memory, iterate in chunk-sized blocks, stream to a `.npy` file, or go lazy with dask:

```python
for where, block in image.iter_blocks(c=0):   # `where` is the block's position in level coordinates
    process(where, block)

image.download("c0.npy", c=0)
c0 = np.load("c0.npy", mmap_mode="r")

import dask.array as da
mip = image.to_dask()[0].max(axis=0)          # lazy until compute or store
projection = oz.create(name="cells-mip", axes="yx", shape=[1024, 1024])
da.store(mip.rechunk(projection.levels[0].chunks), projection.levels[0], lock=False)
```

`da.store` writes each block back through the API, so neither image sits whole in memory. Any level works too: `image.levels[2].to_dask()`.

`to_xarray()` labels dimensions with axis names and coordinates from the OME `scale` and `translation`, so you select in physical units. Channels keep integer coordinates.

```python
cells = image.to_xarray()
cells.z.attrs["units"]                    # 'micrometer'
roi = cells.sel(c=0, z=5.0, method="nearest").sel(y=slice(20.0, 40.0), x=slice(20.0, 40.0))
roi.mean().compute()                      # fetches only the chunks it needs
coarse = image.levels[2].to_xarray()      # same extent, 4x the spacing in y and x

image.delete()
projection.delete()
```

## Development

```bash
uv run pytest                      # memory://, a local folder, and the fsspec store path s3:// uses
uv run python -c "import json; from ome_zarr_api.server import app; print(json.dumps(app.openapi(), indent=2))" > openapi.json
```

## Limits

- Zarr v3 with OME-Zarr 0.5 metadata only. `/images/` answers `422` for a Zarr v2 image and `/zarr/` can't serve one.
- Lazy and chunked readers need a Zarr v3 client. A bare HTTP client reads whole regions, or fetches `/zarr/` keys and decodes chunks itself. The SDK pulls in zarr-python, fsspec and aiohttp.
- `/zarr/` is read-only, skips validation and exposes every key under `OZ_STORE` to anyone who can reach the server. It has no directory listing, so readers open a known image URL. It answers single byte ranges (used by sharded arrays); multi-range requests get the whole key.
- Pyramids must halve `y` and `x` per level. Other layouts (many public datasets also halve `z`) still read and write, but level-0 writes leave lower levels alone and `PATCH` returns `409`. Writes to a lower level touch only that level.
- Writes take a per-image lock that only works within one process; several workers would need an external lock.
- Writes in pieces thinner than a chunk rewrite that chunk once per piece, so large writes across thick chunks repeat work.
- Storage I/O is async, so a slow S3 read does not block other requests. There is no job queue.
- No auth, no rate limits, no maximum region size.
- Real S3 is untested. The tests run the same fsspec store code against local files; reads of a public S3 dataset work.
- Readers are tested only with zarr-python and TensorStore. napari, ome-zarr-py and Neuroglancer are untested.
- `to_dask()` and `to_xarray()` arrays pickle; tested with dask's process scheduler, not a distributed cluster.

## Prior art

In a short search I found none that combine region writes and pyramid upkeep with zarr reads over HTTP, though I may have missed one.

- [zarr-http-server](https://zarr.readthedocs.io/projects/zarr-http-server/en/latest/) and [simple-zarr-server](https://pypi.org/project/simple-zarr-server/0.0.1) expose a store's keys over HTTP, like the read path here.
- [Tiled](https://pypi.org/project/tiled/0.1.0a62) (Bluesky) is the closest: a general array and table server with slice reads and block writes ([tiled#693](https://www.github.com/bluesky/tiled/issues/693), [tiled#802](https://github.com/bluesky/tiled/pull/802)), with no sign of OME-NGFF pyramid support.
- [omero-ms-zarr](https://www.github.com/ome/omero-ms-zarr) converts OMERO images to OME-Zarr on the fly.
- [webKnossos](https://medium.com/webknossos/zarr-streaming-from-webknossos-1ed1c3c9e9a1) and [BossDB](https://n5.labs.bossdb.org/) expose datasets as OME-Zarr for streaming viewers.
