"""Python client for the OME-Zarr HTTP API.

    from ome_zarr_api import Client, ImageSpec

    client = Client("http://localhost:8000")
    image = client.create(ImageSpec(name="cells", axes="czyx", shape=[2, 64, 1024, 1024]))
    image[0, 10, :256, :256] = tile            # numpy in
    plane = image.read(c=0, z=10)              # numpy out, by axis name
    thumb = image.levels[2][0, 10]             # any pyramid level

Large data:

    for where, block in image.iter_blocks(c=0): ...   # one chunk-sized block at a time
    image.download("c0.npy", c=0)                     # stream to disk, then np.load(..., mmap_mode="r")
    lazy = image.to_dask()                            # lazy dask array
    cells = image.to_xarray()                         # lazy, labelled, physical coordinates
"""

from __future__ import annotations

import builtins
import itertools
import os
from collections.abc import Iterator, Sequence
from typing import Any

import dask.array as da
import httpx
import numpy as np
import xarray as xr
from pydantic import PrivateAttr

from . import models
from .models import ImageSpec, ServerInfo

__all__ = ["Client", "Image", "Level", "ImageSpec", "ServerInfo", "ApiError"]


class ApiError(Exception):
    """A request the server refused. `status` is the HTTP status, `detail` the server's reason."""

    def __init__(self, status: int, detail: Any):
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


def _check(r: httpx.Response) -> httpx.Response:
    if r.is_error:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ApiError(r.status_code, detail)
    return r


def _region(key: Any, shape: list[int]) -> tuple[list[slice], list[int]]:
    """Turn a numpy-style key into bounded slices plus the axes indexed by integer (to drop later)."""
    if not isinstance(key, tuple):
        key = (key,)
    if any(k is Ellipsis for k in key):
        i = key.index(Ellipsis)
        key = key[:i] + (slice(None),) * (len(shape) - len(key) + 1) + key[i + 1 :]
    if len(key) > len(shape):
        raise IndexError(f"{len(key)} indices for {len(shape)} axes")
    key = key + (slice(None),) * (len(shape) - len(key))
    slices, dropped = [], []
    for axis, (k, n) in enumerate(zip(key, shape)):
        if isinstance(k, slice):
            start, stop, step = k.indices(n)
            if step != 1:
                raise IndexError("steps are not supported; read the range and slice locally")
            slices.append(slice(start, max(start, stop)))
        elif isinstance(k, (int, np.integer)):
            i = int(k) + n if k < 0 else int(k)
            if not 0 <= i < n:
                raise IndexError(f"index {k} out of range for axis {axis} of size {n}")
            slices.append(slice(i, i + 1))
            dropped.append(axis)
        else:
            raise TypeError(f"unsupported index {k!r}; use ints, slices or ...")
    return slices, dropped


class Level(models.Level):
    """One pyramid level. Index it like a numpy array; reads return numpy arrays."""

    _image: Image = PrivateAttr()
    _index: int = PrivateAttr()

    @property
    def index(self) -> int:
        return self._index

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numpy_dtype(self) -> np.dtype:
        return np.dtype(self.dtype)

    def _url(self) -> str:
        return f"/images/{self._image.name}/levels/{self.index}/data"

    def _key(self, sel: dict[str, Any]) -> tuple:
        names = self._image.dims
        unknown = set(sel) - set(names)
        if unknown:
            raise KeyError(f"unknown axes {sorted(unknown)}; image axes are {names!r}")
        return tuple(sel.get(a, slice(None)) for a in names)

    def __getitem__(self, key) -> np.ndarray:
        slices, dropped = _region(key, self.shape)
        query = ",".join(f"{s.start}:{s.stop}" for s in slices)
        r = _check(self._image._client._http.get(self._url(), params={"region": query}))
        data = np.frombuffer(r.content, dtype=self.numpy_dtype).reshape([s.stop - s.start for s in slices])
        return data.squeeze(axis=tuple(dropped)) if dropped else data

    def __setitem__(self, key, value) -> None:
        slices, _ = _region(key, self.shape)
        shape = [s.stop - s.start for s in slices]
        # Accept data shaped like the numpy result (int axes dropped) or a scalar to fill with.
        data = np.asarray(value, dtype=self.numpy_dtype)
        if data.size == 1:
            data = np.broadcast_to(data.reshape(()), shape)
        elif data.size != np.prod(shape):
            raise ValueError(f"data has shape {data.shape}, region needs {tuple(shape)}")
        query = ",".join(f"{s.start}:{s.stop}" for s in slices)
        body = np.ascontiguousarray(data.reshape(shape)).tobytes()
        _check(self._image._client._http.put(self._url(), params={"region": query}, content=body))

    def read(self, **sel) -> np.ndarray:
        """Read by axis name, e.g. `level.read(c=0, z=slice(10, 20))`. Omitted axes are read whole."""
        return self[self._key(sel)]

    def _slices(self, region, sel: dict) -> list[slice]:
        if region is not None and sel:
            raise TypeError("give either a numpy-style region or axis names, not both")
        return _region(self._key(sel) if region is None else region, self.shape)[0]

    def iter_blocks(
        self, region: Any = None, *, block: Sequence[int] | None = None, **sel
    ) -> Iterator[tuple[tuple[slice, ...], np.ndarray]]:
        """Yield `(where, data)` for each block of a region, one request per block.

        Blocks follow the chunk grid (or `block`, a shape in pixels), so memory stays at one block.
        `where` is the block's position in level coordinates; `data` keeps every axis."""
        slices = self._slices(region, sel)
        block = block or self.chunks
        edges = [
            [slice(lo, min(hi, s.stop)) for lo, hi in
             ((max(s.start, b), b + n) for b in range(s.start // n * n, s.stop, n))]
            for s, n in zip(slices, block)
        ]
        for where in itertools.product(*edges):
            yield where, self[where]

    def download(self, path: str | os.PathLike, region: Any = None, **sel) -> tuple[int, ...]:
        """Stream a region to a `.npy` file without holding it in memory. Returns its shape.

        Open it lazily with `np.load(path, mmap_mode="r")`."""
        slices = self._slices(region, sel)
        shape = tuple(s.stop - s.start for s in slices)
        query = ",".join(f"{s.start}:{s.stop}" for s in slices)
        header = {"descr": np.lib.format.dtype_to_descr(self.numpy_dtype), "fortran_order": False, "shape": shape}
        with open(path, "wb") as f, self._image._client._http.stream("GET", self._url(), params={"region": query}) as r:
            if r.is_error:
                r.read()
                _check(r)
            np.lib.format.write_array_header_2_0(f, header)
            for part in r.iter_bytes():
                f.write(part)
        return shape

    def to_dask(self, region: Any = None, *, chunks: Sequence[int] | None = None, **sel):
        """A lazy dask array over this level. Nothing is fetched until you compute.

        Each dask chunk is one request; chunks default to the zarr chunks. Write results back with
        `dask.array.store(result, other_level)`. Uses dask's threaded scheduler; the array does not
        pickle, so it won't ship to a distributed cluster."""
        # meta stops dask probing the source with an empty read
        meta = np.empty((0,) * self.ndim, dtype=self.numpy_dtype)
        arr = da.from_array(_DaskSource(self), chunks=tuple(chunks or self.chunks), name=False, asarray=False, meta=meta)
        if region is None and not sel:
            return arr
        return arr[region if region is not None else self._key(sel)]

    def write(self, data, **sel) -> None:
        """Write by axis name, e.g. `level.write(plane, c=0, z=10)`."""
        self[self._key(sel)] = data


    def to_xarray(self) -> xr.DataArray:
        """A lazy, labelled xarray view of this level.

        Dimensions are the axis names; coordinates are physical positions from the OME scale and
        translation (channels stay integer indices). Select with `.sel(z=5.0, method="nearest")`;
        nothing downloads until `.compute()` or `.values`."""
        coords = {}
        for i, (axis, n) in enumerate(zip(self._image.axes, self.shape)):
            if axis.type == "channel":
                coords[axis.name] = np.arange(n)
            else:
                values = self.translation[i] + self.scale[i] * np.arange(n)
                coords[axis.name] = (axis.name, values, {"units": axis.unit} if axis.unit else {})
        return xr.DataArray(
            self.to_dask(),
            dims=list(self._image.dims),
            coords=coords,
            name=self._image.name,
            attrs={"level": self.index, "ome_version": self._image.ome_version},
        )


class _DaskSource:
    """The array protocol dask.from_array needs, backed by HTTP region reads."""

    def __init__(self, level: Level):
        self.level, self.shape, self.dtype, self.ndim = level, tuple(level.shape), level.numpy_dtype, level.ndim

    def __getitem__(self, key) -> np.ndarray:
        return self.level[key]


class Image(models.Image):
    """An OME-Zarr image on the server. Indexing reads/writes level 0; `levels[k]` reaches the pyramid."""

    levels: list[Level]
    _client: Client = PrivateAttr()

    def _bind(self, client: Client) -> Image:
        self._client = client
        for i, level in enumerate(self.levels):
            level._image, level._index = self, i
        return self

    @property
    def dims(self) -> str:
        """Axis names in order, e.g. 'czyx'."""
        return "".join(a.name for a in self.axes)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.levels[0].shape)

    @property
    def dtype(self) -> np.dtype:
        return self.levels[0].numpy_dtype

    @property
    def sizes(self) -> dict[str, int]:
        """Axis name to length at level 0, e.g. {'c': 2, 'z': 64, ...}."""
        return dict(zip(self.dims, self.shape))

    def __getitem__(self, key) -> np.ndarray:
        return self.levels[0][key]

    def __setitem__(self, key, value) -> None:
        self.levels[0][key] = value

    def read(self, **sel) -> np.ndarray:
        return self.levels[0].read(**sel)

    def write(self, data, **sel) -> None:
        self.levels[0].write(data, **sel)

    def iter_blocks(self, region: Any = None, *, block: Sequence[int] | None = None, **sel):
        return self.levels[0].iter_blocks(region, block=block, **sel)

    def download(self, path: str | os.PathLike, region: Any = None, **sel) -> tuple[int, ...]:
        return self.levels[0].download(path, region, **sel)

    def to_dask(self, region: Any = None, *, chunks: Sequence[int] | None = None, **sel):
        return self.levels[0].to_dask(region, chunks=chunks, **sel)

    def to_xarray(self) -> xr.DataArray:
        return self.levels[0].to_xarray()

    def resize(self, shape: list[int] | None = None, **sizes: int) -> Image:
        """Resize every level. Give a full shape, or change named axes: `image.resize(c=3)`."""
        new = dict(self.sizes) if shape is None else dict(zip(self.dims, shape))
        new.update(sizes)
        body = models.Resize(shape=[new[a] for a in self.dims])
        return self._client._image(self._client._http.patch(f"/images/{self.name}", json=body.model_dump()))

    def refresh(self) -> Image:
        return self._client.get(self.name)

    def delete(self) -> None:
        self._client.delete(self.name)


class Client:
    """Connection to one OME-Zarr API server.

    `http` lets you pass a configured `httpx.Client` (headers, proxies, or a test client)."""

    def __init__(self, url: str = "http://localhost:8000", *, http: httpx.Client | None = None):
        self._http = http or httpx.Client(base_url=url, timeout=None)

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *exc) -> None:
        self._http.close()

    def _image(self, r: httpx.Response) -> Image:
        return Image.model_validate_json(_check(r).content)._bind(self)

    def info(self) -> ServerInfo:
        return ServerInfo.model_validate_json(_check(self._http.get("/")).content)

    def list(self) -> builtins.list[str]:
        return _check(self._http.get("/images")).json()

    def get(self, name: str) -> Image:
        return self._image(self._http.get(f"/images/{name}"))

    __getitem__ = get

    def __contains__(self, name: str) -> bool:
        return name in self.list()

    def create(self, spec: ImageSpec | None = None, **fields) -> Image:
        """Create an image from an `ImageSpec` or its fields: `client.create(name="a", shape=[512, 512], axes="yx")`."""
        spec = spec or ImageSpec(**fields)
        return self._image(self._http.post("/images", json=spec.model_dump()))

    def delete(self, name: str) -> None:
        _check(self._http.delete(f"/images/{name}"))
