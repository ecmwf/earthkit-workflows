# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""JSON serde adapter. The only module which imports the underlying json library.

The wire format is plain, compact JSON text (as bytes). The current backend is msgspec.

Behavioural caveats of the msgspec backend:
 * `set` and `frozenset` are encoded as JSON arrays, and `tuple` likewise. They decode as `list`.
 * `bytes` are encoded as a base64 string, and decode as `str`.
 * dict keys of type `int` (and other scalar keys) are encoded as strings. Non-scalar keys, such as
   tuples, raise.
 * integers up to 2^64 - 1 and beyond are encoded exactly, and decoded as exact python ints.
 * `nan`, `inf` and `-inf` are encoded as `null`. The literals `NaN` and `Infinity` are rejected on
   decode, as is any number overflowing a float such as `1e400`.
 * strings containing lone surrogates raise on encode, and invalid JSON (including empty input and
   trailing garbage) raises `msgspec.DecodeError` on decode.
 * `memoryview`, `bytearray`, `bytes` and `str` are accepted as `json_loads` input.
 * objects of unsupported types (arbitrary classes, numpy scalars) raise `TypeError` on encode.
 * `datetime`, `enum` and dataclass instances are encoded natively, the latter as objects.

Backend notes:
 * orjson was used previously and is now considered insecure, so it is not to be used.
 * meteorjson may be a future candidate.
 * pydantic_core (`to_json`, `from_json`) is a valid alternative, but seemed a bit slower, especially
   on encoding of large payloads. It encodes `nan`/`inf` as invalid JSON literals unless
   `inf_nan_mode="null"` is passed, and does not accept `memoryview`.
"""

from typing import Any

import msgspec

_encoder = msgspec.json.Encoder()
_decoder = msgspec.json.Decoder()


def json_dumps(obj: Any) -> bytes:
    """Encodes `obj` to compact JSON bytes."""
    return _encoder.encode(obj)


def json_loads(data: bytes | bytearray | memoryview | str) -> Any:
    """Decodes JSON text to python builtins (dict, list, str, int, float, bool, None)."""
    return _decoder.decode(data)
