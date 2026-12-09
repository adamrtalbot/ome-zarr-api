# ome-zarr-api

A small HTTP API for OME-Zarr images, plus a Python client. Create images, inspect them, change their shape and write regions with plain `POST`, `PUT`, `PATCH` and `DELETE` requests. Reads are zarr over HTTP: the server hands out its store's metadata and compressed chunks, and any zarr client, including the bundled one, opens an image from a URL. The same server runs on top of a local folder, S3 (or anything S3-compatible) or memory, chosen with one environment variable.

> Experimental scratch project. No authentication.

## Why

OME-Zarr is fast because clients read and write chunks directly from POSIX or object storage. That speed comes with costs:

- **Every client must know the layout.** To read a 2D tile, a client needs zarr, an OME-NGFF reader, the right store driver and credentials, and it has to map chunk keys to pixel coordinates.
- **Structure lives with the client.** Nothing stops a writer from writing level 0 and leaving the lower pyramid levels stale, picking the wrong dtype, or writing past the edge of the array.
- **Changing structure is manual.** Adding a time point or a channel means resizing every pyramid level consistently by hand.

This API moves those concerns to the server:

| Concern | Direct chunk access | This API |
|---|---|---|
| Writes | chunk keys | pixel regions (`region=0,10,0:512,0:512`) |
| Reads | chunk keys from storage | the same compressed chunks, served at `/zarr/…` |
| Client needs | zarr + NGFF reader + store SDK + credentials | the Python client, or any zarr client with HTTP support; no store SDK or credentials |
| Validation | none | shape, dtype, bounds and body size checked per write |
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
| `PUT` | `/images/{name}/levels/{level}/data?region=…` | Write a region from raw bytes |
| `GET` | `/zarr/{key}` | Read a raw store key: metadata JSON or a compressed chunk |

`region` has one entry per axis, comma-separated: `i` (one index, axis kept), `a:b` (half-open range) or `:` (whole axis). Omitted trailing axes mean the whole axis, so an empty region is the whole level.

Write bodies are raw C-order bytes, not JSON. The response echoes the layout in headers:

```
X-Shape: 1,1,256,256
X-Dtype: <u2
X-Region: 0:1,10:11,0:256,0:256
```

The server consumes write bodies in pieces of about 32 MiB, cut at chunk boundaries, so a 128 MiB write never holds more than one piece in memory.

### Reads: zarr over HTTP

`GET /zarr/{key}` returns a store key as stored, so `http://host:8000/zarr/<image>` is a read-only zarr group. The Python client reads this way, and so does zarr-python directly:

```python
import zarr

image = zarr.open_group("http://localhost:8000/zarr/cells", mode="r")
tile = image["0"][0, 10, :256, :256]
```

Chunks cross the wire compressed. On the test image (512x512 uint16 smooth gradient, four 256x256 chunks, zarr's default zstd), level 0 is 3,727 bytes of chunks against 524,288 bytes of raw pixels, about 140x less. The same shape with Gaussian noise (sigma 20) gave 274,291 bytes, about 1.9x less, and uniform random pixels gave 524,336 bytes, no saving. The saving depends on how well your data compresses.

Tradeoffs:

- Readers need zarr-python plus fsspec and aiohttp. The Python client depends on all three; a bare HTTP client can fetch keys but has to decode chunks itself.
- Reads skip the server's validation and see the stored bytes.
- Anyone who can reach the server can read every key under `OZ_STORE`, not only OME-Zarr images.
- The route answers single byte ranges, which sharded arrays use. Multi-range requests get the whole key.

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

# Read the zarr metadata for level 0. Pixel reads go through the Python client or any zarr client.
curl localhost:8000/zarr/cells/0/zarr.json

# Add a third channel
curl -X PATCH localhost:8000/images/cells -H 'content-type: application/json' \
  -d '{"shape": [3, 64, 1024, 1024]}'
```

### Python SDK

The package ships a client, `ome_zarr_api.Client`. It uses the same pydantic models as the server, so you work with objects instead of URLs, query strings, headers and bytes. Images and pyramid levels index like numpy arrays and return numpy arrays. The client reads each level with zarr over HTTP and caches the opened array; writes go through the region `PUT`.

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
# 1. Iterate in chunk-sized blocks. One read per block, memory stays at one block.
#    `where` is the block's position in level coordinates; `block` keeps every axis.
for where, block in image.iter_blocks(c=0):
    process(where, block)

# 2. Write a region to a .npy file block by block, then memory-map it.
image.download("c0.npy", c=0)
c0 = np.load("c0.npy", mmap_mode="r")

# 3. Work lazily with dask. Nothing downloads until compute();
#    dask reads the zarr chunks over HTTP.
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

Compared with direct access, you need no OME-NGFF reader, no S3 SDK and no storage credentials, and you never handle zarr yourself. The client uses zarr internally for reads. Storage paths and pyramid upkeep stay on the server.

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
- Reads go straight to stored chunks, so the server does no decompression or region assembly for them.
- When a 32 MiB write piece is thinner than a chunk (e.g. one z-plane of 128³ chunks), the server rewrites each chunk once per piece. Large writes across thick chunks repeat work.
- "Asynchronous" here means async I/O: every storage call is awaited, and many requests share one process. There is no job queue.
- No auth, no rate limits, no maximum region size.
- `to_dask()` and `to_xarray()` arrays wrap a zarr array over HTTP and pickle. I checked dask's process scheduler, not a distributed cluster.

## Prior art

Other projects serve Zarr over HTTP. In a short search I found none that combine slice-level writes and pyramid upkeep with zarr reads over HTTP, though I may have missed one:

- [zarr-http-server](https://zarr.readthedocs.io/projects/zarr-http-server/en/latest/) (zarr-python, experimental) and [simple-zarr-server](https://pypi.org/project/simple-zarr-server/0.0.1) expose a store's keys over HTTP, as this API's read path does.
- [Tiled](https://pypi.org/project/tiled/0.1.0a62) (Bluesky) is the closest. It serves arrays with `slice=` reads in many formats, and its client can write blocks and patch slices ([tiled#693](https://www.github.com/bluesky/tiled/issues/693), [tiled#802](https://github.com/bluesky/tiled/pull/802)). It is a general array and table server; I found no evidence that it handles OME-NGFF pyramids or metadata.
- [omero-ms-zarr](https://www.github.com/ome/omero-ms-zarr) converts OMERO images to OME-Zarr on the fly and serves them over HTTP.
- [webKnossos](https://medium.com/webknossos/zarr-streaming-from-webknossos-1ed1c3c9e9a1) and [BossDB](https://n5.labs.bossdb.org/) expose their datasets as OME-Zarr for streaming viewers.
