"""Pydantic models shared by the server and the Python client: one definition, validated on both sides."""

import re

import numpy as np
from pydantic import BaseModel, Field, model_validator

AXIS_ORDER = "tczyx"
NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")


class ImageSpec(BaseModel):
    """What to create. Validated client-side before any request, and again by the server."""

    name: str = Field(examples=["cells"])
    shape: list[int] = Field(examples=[[2, 64, 1024, 1024]])
    axes: str = Field("czyx", description="Subset of 'tczyx', in that order.", examples=["czyx"])
    dtype: str = Field("uint16", examples=["uint16"])
    chunks: list[int] | None = Field(None, description="Defaults to 1 on t/c/z and 256 on y/x.")
    scale: list[float] | None = Field(None, description="Physical pixel size per axis at level 0.")
    unit: str = Field("micrometer", description="Unit for spatial axes.")
    levels: int = Field(1, ge=1, le=10, description="Pyramid levels; each halves y and x.")

    @model_validator(mode="after")
    def check(self):
        if not NAME_RE.match(self.name):
            raise ValueError("name must match " + NAME_RE.pattern)
        if not (2 <= len(self.axes) <= 5) or "".join(a for a in AXIS_ORDER if a in self.axes) != self.axes:
            raise ValueError("axes must be 2-5 distinct letters from 'tczyx' in that order")
        if not self.axes.endswith("yx"):
            raise ValueError("axes must end with 'yx'")
        for field in ("shape", "chunks", "scale"):
            value = getattr(self, field)
            if value is not None and len(value) != len(self.axes):
                raise ValueError(f"{field} needs one entry per axis ({len(self.axes)})")
        if any(n < 1 for n in self.shape):
            raise ValueError("shape entries must be >= 1")
        np.dtype(self.dtype)
        return self


class Resize(BaseModel):
    shape: list[int] = Field(description="New level-0 shape. Lower levels follow.", examples=[[3, 64, 1024, 1024]])


class Axis(BaseModel):
    name: str
    type: str | None = None
    unit: str | None = None


class Level(BaseModel):
    path: str
    shape: list[int]
    chunks: list[int]
    dtype: str = Field(description="NumPy dtype string, e.g. '<u2'.")
    scale: list[float] = Field(description="Physical pixel spacing per axis.")
    translation: list[float] = Field(description="Physical position of pixel 0 per axis.")


class Image(BaseModel):
    name: str
    ome_version: str
    axes: list[Axis]
    levels: list[Level]


class ServerInfo(BaseModel):
    store: str
    read_only: bool
