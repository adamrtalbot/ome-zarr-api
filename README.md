# ome-zarr-api

A small HTTP API for OME-Zarr images, plus a Python client. Create images, inspect them, change their shape, and read or write regions with plain `GET`, `POST`, `PUT`, `PATCH` and `DELETE` requests. The same server runs on top of a local folder, S3 (or anything S3-compatible) or memory, chosen with one environment variable.

> Experimental scratch project. No authentication.

## Why

OME-Zarr is fast because clients read and write chunks directly from POSIX or object storage. That speed comes with costs:

- **Every client must know the layout.** To read a 2D tile, a client needs zarr, an OME-NGFF reader, the right store driver and credentials, and it has to map chunk keys to pixel coordinates.
- **Structure lives with the client.** Nothing stops a writer from writing level 0 and leaving the lower pyramid levels stale, picking the wrong dtype, or writing past the edge of the array.
- **Changing structure is manual.** Adding a time point or a channel means resizing every pyramid level consistently by hand.

This API moves those concerns to the server:

| Concern | Direct chunk access | This API |
|---|---|---|
| Unit of access | chunk keys | pixel regions (`region=0,10,0:512,0:512`) |
| Client needs | zarr + NGFF reader + store SDK + credentials | any HTTP client |
| Validation | none | shape, dtype, bounds and body size checked per request |
| Pyramid | writer must update each level | level-0 writes update lower levels |
| Resize | each level by hand | one `PATCH` resizes all levels |
| Storage backend | baked into every client | server config (`OZ_STORE`) |

The server writes standard OME-Zarr (NGFF 0.5, Zarr v3) metadata, so direct readers can open the same images alongside the API. I have only checked this with zarr-python, not with napari, ome-zarr-py or Neuroglancer.

## Quick start

```bash
uv sync
OZ_STORE=./data uv run uvicorn ome_zarr_api.server:app --port 8000
```

Open http://localhost:8000/docs for Swagger UI, or read [`openapi.json`](openapi.json).

## Configuration

| Variable | Meaning | Example |
|---|---|---|
| `OZ_STORE` | Root of the store. A path, `file://`, `memory://`, or any fsspec URL with an async driver installed (`s3://` ships by default). | `s3://my-bucket/images` |
| `OZ_STORAGE_OPTIONS` | JSON passed to the fsspec filesystem. | `{"anon": true}` |
| `OZ_READ_ONLY` | `1` rejects every write with `403`. | `1` |

Each image is a top-level group under `OZ_STORE`.

```bash
# Local folder
OZ_STORE=./data uv run uvicorn ome_zarr_api.server:app

# S3-compatible endpoint with keys
OZ_STORE=s3://images \
OZ_STORAGE_OPTIONS='{"key":"...","secret":"...","client_kwargs":{"endpoint_url":"http://localhost:9000"}}' \
uv run uvicorn ome_zarr_api.server:app

# Public OME-Zarr on AWS (Janelia COSEM, NGFF 0.4 / Zarr v2), read-only
OZ_STORE=s3://janelia-cosem-datasets/jrc_hela-2/jrc_hela-2.zarr/recon-1/em \
OZ_STORAGE_OPTIONS='{"anon":true}' OZ_READ_ONLY=1 \
uv run uvicorn ome_zarr_api.server:app
```

## API

| Method | Path | Does |
|---|---|---|
| `GET` | `/images` | List images |
| `POST` | `/images` | Create an empty image with an optional pyramid |
| `GET` | `/images/{name}` | Axes, levels, shapes, chunks, dtype, scale |
| `PATCH` | `/images/{name}` | Resize all levels, e.g. append a channel or time point |
| `DELETE` | `/images/{name}` | Delete an image |
| `GET` | `/images/{name}/levels/{level}/data?region=…` | Stream a region as raw bytes |
| `PUT` | `/images/{name}/levels/{level}/data?region=…` | Write a region from raw bytes |

`region` has one entry per axis, comma-separated: `i` (one index, axis kept), `a:b` (half-open range) or `:` (whole axis). Omitted trailing axes mean the whole axis, so an empty region is the whole level.

Region bodies are raw C-order bytes, not JSON. Responses carry the layout in headers:

```
X-Shape: 1,1,256,256
X-Dtype: <u2
X-Region: 0:1,10:11,0:256,0:256
```

Reads stream the region in pieces of about 32 MiB, cut at chunk boundaries, and writes consume the request body in the same pieces. A 128 MiB read never holds more than one piece in memory.

## Examples

### curl

```bash
# Create a 2-channel, 64-slice, 1024x1024 uint16 image with a 3-level pyramid
curl -X POST localhost:8000/images -H 'content-type: application/json' -d '{
  "name": "cells", "axes": "czyx", "shape": [2, 64, 1024, 1024],
  "dtype": "uint16", "scale": [1, 0.5, 0.1, 0.1], "levels": 3
}'

# Inspect it
curl localhost:8000/images/cells

# Write a 256x256 tile into channel 0, slice 10
head -c $((256*256*2)) /dev/urandom > tile.bin
curl -X PUT 'localhost:8000/images/cells/levels/0/data?region=0,10,0:256,0:256' \
  -H 'content-type: application/octet-stream' --data-binary @tile.bin

# Read it back
curl -o out.bin 'localhost:8000/images/cells/levels/0/data?region=0,10,0:256,0:256'
cmp tile.bin out.bin && echo identical

# Add a third channel
curl -X PATCH localhost:8000/images/cells -H 'content-type: application/json' \
  -d '{"shape": [3, 64, 1024, 1024]}'
```

### Python SDK

The package ships a client, `ome_zarr_api.Client`. It uses the same pydantic models as the server, so you work with objects instead of URLs, query strings, headers and bytes. Images and pyramid levels index like numpy arrays and return numpy arrays.

```bash
uv add git+https://github.com/adamrtalbot/ome-zarr-api
```

```python
import numpy as np
from ome_zarr_api import Client, ImageSpec

oz = Client("http://localhost:8000")

# Create: the spec is validated locally before anything is sent
image = oz.create(ImageSpec(name="cells", axes="czyx", shape=[2, 64, 1024, 1024],
                            dtype="uint16", scale=[1, 0.5, 0.1, 0.1], levels=3))
image.sizes                  # {'c': 2, 'z': 64, 'y': 1024, 'x': 1024}
image.levels[1].scale        # [1.0, 0.5, 0.2, 0.2]

# Write and read with numpy indexing. Integer axes drop out, as in numpy.
plane = (np.random.rand(1024, 1024) * 65535).astype("uint16")
image[0, 10] = plane
assert np.array_equal(image[0, 10], plane)
tile = image[0, 10, :256, -256:]          # shape (256, 256)

# Or select by axis name; omitted axes come back whole
stack = image.read(c=0, z=slice(8, 12))   # shape (4, 1024, 1024)
image.write(0, c=1)                       # fill channel 1 with zeros

# Lower levels follow level-0 writes
thumb = image.levels[2][0, 10]            # shape (256, 256)
assert np.array_equal(thumb, plane[::4, ::4])

# Change structure: add a channel to every level
image = image.resize(c=3)
oz.list()                                 # ['cells']
```

Errors come back as `ApiError` with the HTTP `status` and the server's `detail`:

```python
from ome_zarr_api import ApiError

try:
    oz.get("missing")
except ApiError as e:
    print(e.status, e.detail)   # 404 image 'missing' not found or not OME-Zarr
```

#### Large data: blocks, streaming and lazy arrays

Indexing returns one numpy array, which suits tiles and planes. For regions bigger than memory, pick one of three:

```python
# 1. Iterate in chunk-sized blocks. One request per block, memory stays at one block.
#    `where` is the block's position in level coordinates; `block` keeps every axis.
for where, block in image.iter_blocks(c=0):
    process(where, block)

# 2. Stream a region straight to a .npy file, then memory-map it.
image.download("c0.npy", c=0)
c0 = np.load("c0.npy", mmap_mode="r")

# 3. Work lazily with dask. Nothing downloads until compute();
#    each dask chunk is one HTTP request, fetched in parallel threads.
import dask.array as da

lazy = image.to_dask()                    # shape (3, 64, 1024, 1024), chunks follow zarr
mip = lazy[0].max(axis=0)                 # max-intensity projection, still lazy
projection = oz.create(name="cells-mip", axes="yx", shape=[1024, 1024])
da.store(mip.rechunk(projection.levels[0].chunks), projection.levels[0], lock=False)

```

`da.store` writes each block back through the API, so a dask pipeline can read from one image and write to another without either one ever sitting whole in memory. The same works for any pyramid level: `image.levels[2].to_dask()`.

#### Physical coordinates with xarray

`to_xarray()` wraps the lazy dask array in a labelled `xarray.DataArray`. Dimensions are the axis names, and coordinates come from the OME `scale` and `translation`, so you select in micrometres instead of pixel indices:

```python
cells = image.to_xarray()                 # dims ('c', 'z', 'y', 'x'), nothing downloaded
cells.z.values[:3]                        # [0.0, 0.5, 1.0] micrometres
cells.z.attrs["units"]                    # 'micrometer'

plane = cells.sel(c=0, z=5.0, method="nearest")      # nearest slice to z = 5 µm
roi = plane.sel(y=slice(20.0, 40.0), x=slice(20.0, 40.0))
roi.mean().compute()                                 # fetches only the chunks it needs

coarse = image.levels[2].to_xarray()      # same physical extent, 4x the spacing in y and x

image.delete()
projection.delete()
```

Channels keep integer coordinates. Every xarray operation (`groupby`, `coarsen`, `plot`, `to_netcdf`) runs on top, lazily where xarray supports it.

Compared with direct access, the client needs no zarr, no OME-NGFF reader, no S3 SDK and no storage credentials. Paths, chunk keys and pyramid upkeep stay on the server.

## Development

```bash
uv run pytest                      # memory://, a local folder, and the fsspec store path s3:// uses
uv run python -c "import json; from ome_zarr_api.server import app; print(json.dumps(app.openapi(), indent=2))" > openapi.json
```

## Design notes and limits

- Python with FastAPI and zarr-python 3. zarr 3's API is async end to end, so a slow S3 read does not block other requests, and FastAPI generates the OpenAPI spec and Swagger UI from the code.
- Creates NGFF 0.5 (Zarr v3) images. Reads NGFF 0.4 and 0.5.
- Pyramid levels halve `y` and `x`. Level-0 writes update lower levels with nearest-neighbour subsampling. Writes to lower levels touch only that level.
- Images whose levels don't follow that layout (many public datasets also halve `z`) still read and write, but level-0 writes leave lower levels untouched and `PATCH` returns `409`.
- Writes take a per-image lock, because writes that cover part of a chunk read, modify and rewrite it. The lock only works within one process; several workers would need an external lock or chunk-aligned writes.
- When a 32 MiB piece is thinner than a chunk (e.g. one z-plane of 128³ chunks), the server reads each chunk once per piece. Large reads across thick chunks repeat work.
- "Asynchronous" here means async I/O: every storage call is awaited, and many requests share one process. There is no job queue.
- No auth, no rate limits, no maximum region size.
- `to_dask()` and `to_xarray()` arrays hold an HTTP client and don't pickle, so they run on dask's threaded scheduler, not on a distributed cluster.

## Prior art

Other projects serve Zarr over HTTP. In a short search I found none that combine slice-level reads and writes with OME-NGFF structure, though I may have missed one:

- [zarr-http-server](https://zarr.readthedocs.io/projects/zarr-http-server/en/latest/) (zarr-python, experimental) and [simple-zarr-server](https://pypi.org/project/simple-zarr-server/0.0.1) expose a store's keys over HTTP. Clients still speak zarr and fetch chunks.
- [Tiled](https://pypi.org/project/tiled/0.1.0a62) (Bluesky) is the closest. It serves arrays with `slice=` reads in many formats, and its client can write blocks and patch slices ([tiled#693](https://www.github.com/bluesky/tiled/issues/693), [tiled#802](https://github.com/bluesky/tiled/pull/802)). It is a general array and table server; I found no evidence that it handles OME-NGFF pyramids or metadata.
- [omero-ms-zarr](https://www.github.com/ome/omero-ms-zarr) converts OMERO images to OME-Zarr on the fly and serves them over HTTP.
- [webKnossos](https://medium.com/webknossos/zarr-streaming-from-webknossos-1ed1c3c9e9a1) and [BossDB](https://n5.labs.bossdb.org/) expose their datasets as OME-Zarr for streaming viewers.
