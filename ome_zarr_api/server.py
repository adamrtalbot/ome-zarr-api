"""A slice-level HTTP API over OME-Zarr images, backed by any zarr store (local, S3, memory)."""

import asyncio
import json
import math
import os
import re
from collections import defaultdict
from typing import Literal

import numpy as np
import zarr.api.asynchronous as za
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse
from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.core.buffer import default_buffer_prototype
from zarr.storage import FsspecStore, LocalStore, MemoryStore

from .models import NAME_RE, Axis, Image, ImageSpec, Level, Resize, ServerInfo

STORE_URL = os.environ.get("OZ_STORE", "./data")
STORAGE_OPTIONS = json.loads(os.environ.get("OZ_STORAGE_OPTIONS", "{}"))
READ_ONLY = os.environ.get("OZ_READ_ONLY", "").lower() in ("1", "true", "yes")

AXIS_TYPES = {"t": "time", "c": "channel", "z": "space", "y": "space", "x": "space"}
META_KEYS = {"zarr.json", ".zgroup", ".zattrs", ".zarray", ".zmetadata"}
SLAB_BYTES = 32 * 2**20  # target memory per streamed read or write step
BINARY = {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}


def make_store(url: str, options: dict):
    if url == "memory://":
        return MemoryStore()
    if "://" in url and not url.startswith("file://"):
        return FsspecStore.from_url(url, storage_options=options, read_only=READ_ONLY)
    return LocalStore(url.removeprefix("file://"), read_only=READ_ONLY)


app = FastAPI(
    title="OME-Zarr HTTP API",
    version="0.1.0",
    description="Create, inspect, read and write regions of OME-Zarr images over plain HTTP, and read them as "
    "zarr over HTTP at `/zarr/{key}`. Region bodies are raw C-order bytes.",
)


class RegionGZip(GZipMiddleware):
    """gzip only region reads. `/zarr/` chunks are already compressed by the codec, so gzip there costs CPU for little gain."""

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "GET" and scope["path"].startswith("/images/"):
            await super().__call__(scope, receive, send)
        else:
            await self.app(scope, receive, send)


app.add_middleware(RegionGZip)
# Browser viewers (Neuroglancer, Viv, zarrita.js) fetch chunks cross-origin and send Range headers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Length", "Content-Range", "Accept-Ranges", "X-Shape", "X-Dtype", "X-Region"],
)
app.state.store = make_store(STORE_URL, STORAGE_OPTIONS)
# ponytail: per-image lock in one process; partial-chunk writes are read-modify-write.
# Running several workers needs an external lock or chunk-aligned writes.
_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


# ---------- helpers ----------


def check_name(name: str) -> None:
    if not NAME_RE.match(name) or name in META_KEYS:
        raise HTTPException(400, "invalid image name")


def check_writable() -> None:
    if READ_ONLY:
        raise HTTPException(403, "server is read-only (OZ_READ_ONLY)")


def level_shape(shape: list[int], axes: str, level: int) -> list[int]:
    f = 2**level
    return [math.ceil(n / f) if a in "yx" else n for n, a in zip(shape, axes)]


def multiscales(attrs: dict) -> tuple[str, dict]:
    """Return (version, first multiscale) from NGFF 0.5+ metadata, which lives under attrs['ome']."""
    if "ome" not in attrs:
        raise KeyError("no OME-Zarr 0.5+ multiscales metadata")
    return attrs["ome"].get("version", "?"), attrs["ome"]["multiscales"][0]


V3_ONLY = "this server needs Zarr v3 (OME-Zarr 0.5) images"


async def open_image(name: str, mode: Literal["r", "r+"] = "r"):
    check_name(name)
    try:
        group = await za.open_group(app.state.store, path=name, mode=mode)
    except FileNotFoundError as e:
        raise HTTPException(404, f"image '{name}' not found") from e
    except ValueError as e:  # e.g. a zarr_format this zarr-python release can't parse yet
        raise HTTPException(422, f"image '{name}': unsupported zarr metadata ({e}); {V3_ONLY}") from e
    if group.metadata.zarr_format < 3:
        raise HTTPException(422, f"image '{name}' is Zarr v{group.metadata.zarr_format}; {V3_ONLY}")
    try:
        version, ms = multiscales(group.attrs)
    except KeyError as e:
        raise HTTPException(404, f"image '{name}' is not OME-Zarr 0.5+") from e
    return group, version, ms


async def describe(name: str) -> Image:
    group, version, ms = await open_image(name)
    arrays = await asyncio.gather(*(group.getitem(ds["path"]) for ds in ms["datasets"]))
    levels = []
    for ds, arr in zip(ms["datasets"], arrays):
        transforms = {t["type"]: t for t in ds.get("coordinateTransformations", [])}
        scale = transforms.get("scale", {}).get("scale", [1.0] * arr.ndim)
        translation = transforms.get("translation", {}).get("translation", [0.0] * arr.ndim)
        levels.append(
            Level(
                path=ds["path"],
                shape=list(arr.shape),
                chunks=list(arr.chunks),
                dtype=np.dtype(arr.dtype).str,
                scale=scale,
                translation=translation,
            )
        )
    axes = [Axis.model_validate(a) if isinstance(a, dict) else Axis(name=a) for a in ms["axes"]]
    return Image(name=name, ome_version=version, axes=axes, levels=levels)


async def open_level(name: str, level: int, mode: Literal["r", "r+"] = "r"):
    group, _, ms = await open_image(name, mode)
    if not 0 <= level < len(ms["datasets"]):
        raise HTTPException(404, f"level {level} not found")
    return group, ms, await group.getitem(ms["datasets"][level]["path"])


def parse_region(region: str | None, shape: tuple[int, ...]) -> tuple[slice, ...]:
    """Parse '0,10:20,:' into bounds-checked slices. Missing trailing axes mean 'all'.
    Integers select a length-1 range so the returned array keeps every axis."""
    parts = region.split(",") if region else []
    if len(parts) > len(shape):
        raise HTTPException(400, f"region has {len(parts)} axes, image has {len(shape)}")
    out = []
    for i, n in enumerate(shape):
        p = parts[i].strip() if i < len(parts) else ":"
        try:
            if ":" in p:
                a, _, b = p.partition(":")
                start, stop = int(a) if a else 0, int(b) if b else n
            else:
                start = int(p)
                stop = start + 1
        except ValueError:
            raise HTTPException(400, f"bad region entry '{p}' (use i, a:b or :)") from None
        if not 0 <= start < stop <= n:
            raise HTTPException(400, f"axis {i}: [{start}, {stop}) outside [0, {n})")
        out.append(slice(start, stop))
    return tuple(out)


def nbytes(sel: tuple[slice, ...], itemsize: int) -> int:
    return math.prod(s.stop - s.start for s in sel) * itemsize


def slabs(sel: tuple[slice, ...], chunks: tuple[int, ...], itemsize: int, axis: int = 0):
    """Yield sub-selections whose bytes, concatenated, are the region in C order.
    Splits along `axis` at chunk boundaries; a piece over SLAB_BYTES is cut to single indices
    on that axis and split again on the next axis. Recursing only through length-1 pieces keeps C order."""
    s = sel[axis]
    start = s.start
    while start < s.stop:
        stop = min((start // chunks[axis] + 1) * chunks[axis], s.stop)
        piece = (*sel[:axis], slice(start, stop), *sel[axis + 1 :])
        if nbytes(piece, itemsize) <= SLAB_BYTES or axis == len(sel) - 1:
            yield piece
        else:
            # ponytail: chunks spanning several indices on this axis get re-read once per index.
            for i in range(start, stop):
                one = (*sel[:axis], slice(i, i + 1), *sel[axis + 1 :])
                if nbytes(one, itemsize) <= SLAB_BYTES:
                    yield one
                else:
                    yield from slabs(one, chunks, itemsize, axis + 1)
        start = stop


def region_headers(sel: tuple[slice, ...], dtype: np.dtype) -> dict:
    return {
        "X-Shape": ",".join(str(s.stop - s.start) for s in sel),
        "X-Dtype": dtype.str,
        "X-Region": ",".join(f"{s.start}:{s.stop}" for s in sel),
    }


def axes_of(ms: dict) -> str:
    return "".join(a["name"] if isinstance(a, dict) else a for a in ms["axes"])


def is_yx_pyramid(shapes: list[tuple[int, ...]], axes: str) -> bool:
    """True if each level k is level 0 with y and x divided by 2**k (the layout this API creates)."""
    return all(list(shape) == level_shape(list(shapes[0]), axes, k) for k, shape in enumerate(shapes))


async def write_pyramid(levels: list, axes: str, sel: tuple[slice, ...], data: np.ndarray) -> None:
    """Keep lower levels in step with a level-0 write using nearest-neighbour subsampling:
    level-k pixel j along y/x is level-0 pixel j * 2**k."""
    for k, arr in enumerate(levels[1:], start=1):
        f = 2**k
        sub_sel, idx = [], []
        for s, a in zip(sel, axes):
            if a in "yx":
                lo, hi = -(-s.start // f), -(-s.stop // f)
                sub_sel.append(slice(lo, hi))
                idx.append(slice(lo * f - s.start, None, f))
            else:
                sub_sel.append(s)
                idx.append(slice(None))
        if all(s.stop > s.start for s in sub_sel):
            await arr.setitem(tuple(sub_sel), data[tuple(idx)])


# ---------- routes ----------


@app.get("/", summary="Server info")
async def info() -> ServerInfo:
    return ServerInfo(store=STORE_URL, read_only=READ_ONLY)


@app.get("/images", summary="List image names in the store")
async def list_images() -> list[str]:
    return sorted([k async for k in app.state.store.list_dir("") if NAME_RE.match(k) and k not in META_KEYS])


@app.post("/images", status_code=201, summary="Create an empty OME-Zarr (NGFF 0.5) image")
async def create_image(body: ImageSpec) -> Image:
    check_writable()
    store = app.state.store
    if await store.exists(f"{body.name}/zarr.json") or await store.exists(f"{body.name}/.zattrs"):
        raise HTTPException(409, f"image '{body.name}' already exists")
    chunks = body.chunks or [256 if a in "yx" else 1 for a in body.axes]
    scale0 = body.scale or [1.0] * len(body.axes)
    axes = [
        {"name": a, "type": AXIS_TYPES[a], **({"unit": body.unit} if AXIS_TYPES[a] == "space" else {})}
        for a in body.axes
    ]
    datasets = []
    for k in range(body.levels):
        scale = [s * 2**k if a in "yx" else s for s, a in zip(scale0, body.axes)]
        datasets.append({"path": str(k), "coordinateTransformations": [{"type": "scale", "scale": scale}]})
    attrs = {"ome": {"version": "0.5", "multiscales": [{"name": body.name, "axes": axes, "datasets": datasets}]}}

    group = await za.open_group(store, path=body.name, mode="w", zarr_format=3, attributes=attrs)
    for k in range(body.levels):
        shape = level_shape(body.shape, body.axes, k)
        await group.create_array(
            str(k),
            shape=shape,
            chunks=[min(c, n) for c, n in zip(chunks, shape)],
            dtype=body.dtype,
            dimension_names=list(body.axes),
            fill_value=0,
        )
    return await describe(body.name)


@app.get("/images/{name}", summary="Image metadata: axes, levels, shapes, chunks, dtype")
async def get_image(name: str) -> Image:
    return await describe(name)


@app.patch("/images/{name}", summary="Resize an image (all levels), e.g. append time points")
async def resize_image(name: str, body: Resize) -> Image:
    check_writable()
    group, _, ms = await open_image(name, "r+")
    axes = axes_of(ms)
    if len(body.shape) != len(axes) or any(n < 1 for n in body.shape):
        raise HTTPException(400, f"shape needs {len(axes)} positive entries")
    levels = await asyncio.gather(*(group.getitem(ds["path"]) for ds in ms["datasets"]))
    if not is_yx_pyramid([a.shape for a in levels], axes):
        raise HTTPException(409, "pyramid does not halve only y and x per level; resize is not supported")
    async with _locks[name]:
        for k, arr in enumerate(levels):
            await arr.resize(level_shape(body.shape, axes, k))
    return await describe(name)


@app.delete("/images/{name}", status_code=204, summary="Delete an image")
async def delete_image(name: str):
    check_writable()
    await open_image(name)  # 404 if missing
    await app.state.store.delete_dir(name)
    return Response(status_code=204)


@app.get(
    "/images/{name}/levels/{level}/data",
    summary="Stream a region as raw bytes",
    description="For clients without a zarr library. `region` is comma-separated per axis: `i`, `a:b` or `:`. "
    "Omitted trailing axes mean all. The body is C-order bytes; reshape with the `X-Shape` and `X-Dtype` headers. "
    "Send `Accept-Encoding: gzip` for a compressed body.",
    responses={200: {"content": BINARY}},
    response_class=Response,
)
async def read_region(name: str, level: int, region: str | None = None):
    _, _, arr = await open_level(name, level)
    sel = parse_region(region, arr.shape)
    dtype = np.dtype(arr.dtype)

    async def body():
        for slab in slabs(sel, arr.chunks, dtype.itemsize):
            yield np.ascontiguousarray(await arr.getitem(slab)).tobytes()

    headers = region_headers(sel, dtype) | {"Content-Length": str(nbytes(sel, dtype.itemsize))}
    return StreamingResponse(body(), media_type="application/octet-stream", headers=headers)


@app.put(
    "/images/{name}/levels/{level}/data",
    status_code=204,
    summary="Write a region from raw bytes",
    description="Send C-order bytes for exactly the region's shape in the level's dtype. "
    "Writes to level 0 also update lower pyramid levels (nearest-neighbour).",
    openapi_extra={"requestBody": {"required": True, "content": BINARY}},
)
async def write_region(name: str, level: int, request: Request, region: str | None = None):
    check_writable()
    group, ms, arr = await open_level(name, level, "r+")
    sel = parse_region(region, arr.shape)
    dtype = np.dtype(arr.dtype)
    expected = nbytes(sel, dtype.itemsize)
    declared = request.headers.get("content-length")
    if declared is not None and int(declared) != expected:
        raise HTTPException(400, f"body is {declared} bytes, region needs {expected}")

    # Level-0 writes update lower levels, but only for pyramids laid out the way this API creates them.
    pyramid = []
    if level == 0 and len(ms["datasets"]) > 1:
        levels = await asyncio.gather(*(group.getitem(ds["path"]) for ds in ms["datasets"]))
        if is_yx_pyramid([a.shape for a in levels], axes_of(ms)):
            pyramid = levels

    stream = request.stream()
    buf = bytearray()
    async with _locks[name]:
        for slab in slabs(sel, arr.chunks, dtype.itemsize):
            shape = [s.stop - s.start for s in slab]
            need = math.prod(shape) * dtype.itemsize
            while len(buf) < need:
                try:
                    buf += await anext(stream)
                except StopAsyncIteration:
                    raise HTTPException(400, f"body ended early; region needs {expected} bytes") from None
            data = np.frombuffer(bytes(buf[:need]), dtype=dtype).reshape(shape)
            del buf[:need]
            await arr.setitem(slab, data)
            if pyramid:
                await write_pyramid(pyramid, axes_of(ms), slab, data)
    if buf or any([c async for c in stream if c]):
        raise HTTPException(400, f"body longer than the region's {expected} bytes")
    return Response(status_code=204, headers=region_headers(sel, dtype))


@app.get(
    "/zarr/{key:path}",
    summary="Read a raw store key: metadata JSON or a compressed chunk",
    description="The read path. Any zarr client can open `http://host/zarr/<image>` read-only; "
    "the Python client does this for you. Single byte ranges return 206.",
    responses={200: {"content": BINARY}},
    response_class=Response,
)
async def zarr_key(key: str, request: Request):
    if any(part in ("", ".", "..") for part in key.split("/")):
        raise HTTPException(400, "invalid key")
    if key.rsplit("/", 1)[-1] in META_KEYS - {"zarr.json"}:
        # Zarr v2 metadata: hiding it makes v2 images unreadable through the view, at no cost per request.
        # 404, not 4xx-other: zarr clients probe these keys when opening v3 data and treat 404 as "absent".
        raise HTTPException(404, f"Zarr v2 metadata is not served; {V3_ONLY}")
    # Single byte ranges only (sharded arrays read their index and inner chunks this way);
    # anything else gets the whole key, which HTTP allows.
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", request.headers.get("range", ""))
    first, last = m.groups() if m else ("", "")
    byte_range = (
        RangeByteRequest(int(first), int(last) + 1) if first and last
        else OffsetByteRequest(int(first)) if first
        else SuffixByteRequest(int(last)) if last
        else None
    )
    store = app.state.store
    buf = await store.get(key, prototype=default_buffer_prototype(), byte_range=byte_range)
    if buf is None:
        raise HTTPException(404, f"key '{key}' not found")
    data = buf.to_bytes()
    media = "application/json" if key.rsplit("/", 1)[-1] in META_KEYS else "application/octet-stream"
    if byte_range is None:
        return Response(data, media_type=media)
    start = int(first) if first else await store.getsize(key) - len(data)
    headers = {"Content-Range": f"bytes {start}-{start + len(data) - 1}/*"}
    return Response(data, status_code=206, media_type=media, headers=headers)
