"""
Gaia DR4 epoch photometry for single sources from the DZA bulk mirror.

The Deutsches Zentrum für Astrophysik (https://gaia.dzastro.de) serves the full
DR4 ``EpochPhotometry`` table only as bulk downloads: one uncompressed ``.tar``
of Parquet files per HEALPix region (1–16 GB each).  The file server honours
HTTP range requests and the Parquet files carry page indexes, so one source can
be read without downloading its region:

1. region of the ``source_id``  ← ``healpix-tiles-min-max-source-id.csv``
2. Parquet members of the region tar  ← tar headers (range requests)
3. member holding the source  ← binary search over Parquet footer statistics
4. rows of the source  ← column index + offset index of ``source_id``
5. per column: fetch only the pages covering those rows, rebuild a tiny
   one-column Parquet file in memory and decode it with pyarrow.

About 1 MB and ~15–100 requests per source (pages hold ~17 500 rows, so a
source's ~90 transits always cost one page per column).  Region listings and
footers are cached per process, so further sources in the same region are
cheaper.  This depends on DZA's current file layout and is meant as a fallback
for when the ESA archive's DataLink is unavailable.
"""

from __future__ import annotations

import bisect
import csv
import io
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Optional, Sequence

import requests

__all__ = ["DzaNoData", "epoch_photometry", "LIGHTCURVE_COLUMNS"]

TILE_URL = ("https://xrootd01.desrc.tudastro.de:1095/data-gaia/tiles/"
            "{table}/{table}-{region}.tar")
RANGES_URL = "https://gaia.dzastro.de/healpix-tiles-min-max-source-id.csv"

DZA_TIMEOUT = (5, 20)        # the server occasionally stalls a request: retry
DZA_ATTEMPTS = 4

LIGHTCURVE_COLUMNS = (
    "source_id",
    "g_obs_time", "g_flux", "g_flux_error",
    "bp_obs_time", "bp_flux", "bp_flux_error",
    "rp_obs_time", "rp_flux", "rp_flux_error",
)


class DzaNoData(Exception):
    """DZA answered, but holds no epoch photometry for this source."""


# ────────────────────────────────────────────────────────────────────
# HTTP range reads
# ────────────────────────────────────────────────────────────────────
_local = threading.local()


def _session() -> requests.Session:
    s = getattr(_local, "session", None)
    if s is None:
        s = _local.session = requests.Session()
    return s


def _get_range(url: str, start: int, length: int) -> bytes:
    headers = {"Range": f"bytes={start}-{start + length - 1}"}
    for attempt in range(DZA_ATTEMPTS):
        try:
            r = _session().get(url, headers=headers, timeout=DZA_TIMEOUT)
            break
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout):
            _local.session = None                   # drop the stuck connection
            if attempt == DZA_ATTEMPTS - 1:
                raise
    if r.status_code == 404:
        raise DzaNoData(f"{url.rsplit('/', 1)[-1]} not on the server")
    r.raise_for_status()
    if r.status_code != 206 or len(r.content) != length:
        raise IOError(f"range request not honoured by {url} "
                      f"(HTTP {r.status_code}, {len(r.content)}/{length} B)")
    return r.content


# ────────────────────────────────────────────────────────────────────
# minimal Thrift compact protocol (Parquet metadata)
#   struct -> list of [field_id, type, value];  list -> (elem_type, [values])
# ────────────────────────────────────────────────────────────────────
class _TReader:
    def __init__(self, buf: bytes, pos: int = 0):
        self.b, self.p = buf, pos

    def _byte(self) -> int:
        v = self.b[self.p]
        self.p += 1
        return v

    def _varint(self) -> int:
        shift = res = 0
        while True:
            c = self._byte()
            res |= (c & 0x7F) << shift
            shift += 7
            if not c & 0x80:
                return res

    def _zigzag(self) -> int:
        n = self._varint()
        return (n >> 1) ^ -(n & 1)

    def value(self, t: int):
        if t in (1, 2):                                   # bool field
            return t == 1
        if t == 3:
            v = struct.unpack_from("b", self.b, self.p)[0]
            self.p += 1
            return v
        if t in (4, 5, 6):
            return self._zigzag()
        if t == 7:
            v = struct.unpack_from("<d", self.b, self.p)[0]
            self.p += 8
            return v
        if t == 8:
            n = self._varint()
            v = bytes(self.b[self.p:self.p + n])
            self.p += n
            return v
        if t in (9, 10):
            h = self._byte()
            n, et = h >> 4, h & 0x0F
            if n == 15:
                n = self._varint()
            if et in (1, 2):
                return (et, [self._byte() == 1 for _ in range(n)])
            return (et, [self.value(et) for _ in range(n)])
        if t == 11:
            n = self._varint()
            if n == 0:
                return (0, 0, [])
            kv = self._byte()
            kt, vt = kv >> 4, kv & 0x0F
            return (kt, vt, [(self.value(kt), self.value(vt)) for _ in range(n)])
        if t == 12:
            return self.struct()
        raise ValueError(f"unknown thrift type {t}")

    def struct(self) -> list:
        out, last = [], 0
        while True:
            h = self._byte()
            if h == 0:
                return out
            t, delta = h & 0x0F, h >> 4
            fid = last + delta if delta else self._zigzag()
            last = fid
            out.append([fid, t, self.value(t)])


class _TWriter:
    def __init__(self):
        self.out = bytearray()

    def _varint(self, n: int) -> None:
        while n >= 0x80:
            self.out.append((n & 0x7F) | 0x80)
            n >>= 7
        self.out.append(n)

    def _zigzag(self, n: int, bits: int) -> None:
        self._varint((n << 1) ^ (n >> (bits - 1)))

    def value(self, t: int, v) -> None:
        if t in (1, 2):
            return                                        # in the field header
        if t == 3:
            self.out += struct.pack("b", v)
        elif t in (4, 5):
            self._zigzag(v, 32)
        elif t == 6:
            self._zigzag(v, 64)
        elif t == 7:
            self.out += struct.pack("<d", v)
        elif t == 8:
            self._varint(len(v))
            self.out += v
        elif t in (9, 10):
            et, vals = v
            if len(vals) < 15:
                self.out.append((len(vals) << 4) | et)
            else:
                self.out.append(0xF0 | et)
                self._varint(len(vals))
            for x in vals:
                if et in (1, 2):
                    self.out.append(1 if x else 2)
                else:
                    self.value(et, x)
        elif t == 11:
            kt, vt, items = v
            self._varint(len(items))
            if items:
                self.out.append((kt << 4) | vt)
                for k, x in items:
                    self.value(kt, k)
                    self.value(vt, x)
        elif t == 12:
            self.struct(v)
        else:
            raise ValueError(f"unknown thrift type {t}")

    def struct(self, fields: list) -> None:
        last = 0
        for fid, t, v in sorted(fields, key=lambda f: f[0]):
            if t in (1, 2):
                t = 1 if v else 2
            delta = fid - last
            if 0 < delta <= 15:
                self.out.append((delta << 4) | t)
            else:
                self.out.append(t)
                self._zigzag(fid, 16)
            last = fid
            self.value(t, v)
        self.out.append(0)


def _get(s: list, fid: int, default=None):
    for f in s:
        if f[0] == fid:
            return f[2]
    return default


def _i64(b: bytes) -> int:
    return struct.unpack("<q", b)[0]


# Parquet thrift field ids used below
#   FileMetaData: 1 version, 2 schema, 3 num_rows, 4 row_groups
#   SchemaElement: 4 name, 5 num_children
#   RowGroup: 1 columns, 2 total_byte_size, 3 num_rows
#   ColumnChunk: 2 file_offset, 3 meta_data, 4/5 offset index, 6/7 column index
#   ColumnMetaData: 1 type, 2 encodings, 3 path, 4 codec, 5 num_values,
#                   6/7 sizes, 9 data_page_offset, 11 dictionary_page_offset,
#                   12 statistics (1 max, 2 min, 5 max_value, 6 min_value)
#   ColumnIndex: 2 min_values, 3 max_values;  OffsetIndex: 1 page_locations
#   PageLocation: 1 offset, 2 compressed_page_size (incl. header), 3 first_row
#   PageHeader: 5 data_page_header / 8 data_page_header_v2 (1 num_values)


# ────────────────────────────────────────────────────────────────────
# region / tar / parquet discovery
# ────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def _region_table():
    r = requests.get(RANGES_URL, timeout=DZA_TIMEOUT)
    r.raise_for_status()
    rows = sorted((int(x["min_source_id"]), int(x["max_source_id"]),
                   x["region"].split("=", 1)[1])
                  for x in csv.DictReader(io.StringIO(r.text)))
    if not rows:
        raise IOError("empty DZA region table")
    return rows, [x[0] for x in rows]


def _region_of(source_id: int) -> Optional[str]:
    rows, mins = _region_table()
    i = bisect.bisect_right(mins, source_id) - 1
    if i >= 0 and source_id <= rows[i][1]:
        return rows[i][2]
    return None


@lru_cache(maxsize=64)
def _tar_parquet_members(url: str) -> tuple:
    """(data_offset, size) of the Parquet files in an uncompressed tar."""
    off, out, longname = 0, [], None
    while True:
        h = _get_range(url, off, 512)
        if not h.strip(b"\0"):
            return tuple(out)
        size = int(h[124:136].strip(b"\0 ") or b"0", 8)
        typ, data = h[156:157], off + 512
        if typ == b"L":                                   # GNU long name
            longname = _get_range(url, data, size).rstrip(b"\0").decode()
        elif typ in (b"0", b"\0"):
            name = longname or h[:100].rstrip(b"\0").decode()
            if name.endswith(".parquet"):
                out.append((data, size))
            longname = None
        off = data + (size + 511) // 512 * 512


class _ParquetMember:
    """One Parquet file inside a tar: footer, page indexes, page reads."""

    def __init__(self, url: str, off: int, size: int):
        self.url, self.off = url, off
        tail = _get_range(url, off + size - 8, 8)
        if tail[4:] != b"PAR1":
            raise IOError("not a Parquet file")
        flen = struct.unpack("<I", tail[:4])[0]
        self.meta = _TReader(_get_range(url, off + size - 8 - flen, flen)).struct()
        self.schema = _get(self.meta, 2)[1]
        self.row_groups = _get(self.meta, 4)[1]
        chunks = _get(self.row_groups[0], 1)[1]
        self.leaf_names = [".".join(p.decode() for p in _get(_get(cc, 3), 3)[1])
                           for cc in chunks]
        self.sid_leaf = self.leaf_names.index("source_id")
        self._indexes: dict = {}
        self._lock = threading.Lock()

    def _read(self, start: int, length: int) -> bytes:
        return _get_range(self.url, self.off + start, length)

    def rg_range(self, g: int) -> tuple[int, int]:
        cc = _get(self.row_groups[g], 1)[1][self.sid_leaf]
        st = _get(_get(cc, 3), 12)
        lo = _get(st, 6) or _get(st, 2)
        hi = _get(st, 5) or _get(st, 1)
        return _i64(lo), _i64(hi)

    @property
    def sid_range(self) -> tuple[int, int]:
        return self.rg_range(0)[0], self.rg_range(len(self.row_groups) - 1)[1]

    def indexes(self, g: int):
        """Offset indexes of all columns + source_id column index (1 request)."""
        with self._lock:
            if g in self._indexes:
                return self._indexes[g]
            ccs = _get(self.row_groups[g], 1)[1]
            spans = []
            for cc in ccs:
                if _get(cc, 4) is None or _get(cc, 6) is None:
                    raise IOError("Parquet file has no page index")
                spans += [(_get(cc, 4), _get(cc, 5)), (_get(cc, 6), _get(cc, 7))]
            lo = min(a for a, _ in spans)
            hi = max(a + n for a, n in spans)
            blob = self._read(lo, hi - lo)
            oi = [_get(_TReader(blob, _get(cc, 4) - lo).struct(), 1)[1] for cc in ccs]
            ci = _TReader(blob, _get(ccs[self.sid_leaf], 6) - lo).struct()
            self._indexes[g] = (oi, ci)
            return self._indexes[g]

    def _schema_subtree(self, leaf: int) -> list:
        """Flattened schema of the top-level field that holds ``leaf``."""
        root, rest = self.schema[0], self.schema[1:]
        i = leaves = 0
        while i < len(rest):
            j, todo = i, 1
            while todo:
                todo += (_get(rest[j], 5) or 0) - 1
                j += 1
            n_leaf = sum(1 for e in rest[i:j] if not _get(e, 5))
            if leaves <= leaf < leaves + n_leaf:
                new_root = [[f, t, v] for f, t, v in root if f != 5] + [[5, 5, 1]]
                return [new_root] + rest[i:j]
            leaves += n_leaf
            i = j
        raise IndexError(leaf)

    def field_name(self, leaf: int) -> str:
        return _get(self._schema_subtree(leaf)[1], 4).decode()

    def read_rows(self, g: int, leaf: int, row_lo: int, row_hi: int):
        """pyarrow array with rows [row_lo, row_hi) of row group ``g``."""
        import pyarrow.parquet as pq

        oi, _ = self.indexes(g)
        cmd = _get(_get(self.row_groups[g], 1)[1][leaf], 3)
        n_rg = _get(self.row_groups[g], 3)
        locs = [(_get(p, 1), _get(p, 2), _get(p, 3)) for p in oi[leaf]]
        sel = []
        for k, (off, size, first) in enumerate(locs):
            last = locs[k + 1][2] if k + 1 < len(locs) else n_rg
            if first < row_hi and last > row_lo:
                sel.append((off, size, first, last))
        if not sel:
            raise IOError("offset index does not cover the requested rows")

        dict_off = _get(cmd, 11)
        dict_bytes = (self._read(dict_off, locs[0][0] - dict_off)
                      if dict_off is not None and dict_off < locs[0][0] else b"")
        # consecutive pages are contiguous: fetch them in one request
        start = sel[0][0]
        blob = self._read(start, sel[-1][0] + sel[-1][1] - start)
        n_values = 0
        for off, size, _, _ in sel:
            ph = _TReader(blob, off - start).struct()
            n_values += _get(_get(ph, 5) or _get(ph, 8), 1)
        first_row, last_row = sel[0][2], sel[-1][3]

        body = bytearray(b"PAR1")
        new_dict_off = None
        if dict_bytes:
            new_dict_off = len(body)
            body += dict_bytes
        data_off = len(body)
        body += blob
        chunk_len = len(body) - 4

        md = [list(f) for f in cmd if f[0] in (1, 2, 3, 4)]
        md += [[5, 6, n_values], [6, 6, chunk_len], [7, 6, chunk_len],
               [9, 6, data_off]]
        if new_dict_off is not None:
            md.append([11, 6, new_dict_off])
        n_rows = last_row - first_row
        chunk = [[2, 6, data_off if new_dict_off is None else new_dict_off],
                 [3, 12, md]]
        rg = [[1, 9, (12, [chunk])], [2, 6, chunk_len], [3, 6, n_rows]]
        fmd = [[1, 5, _get(self.meta, 1)],
               [2, 9, (12, self._schema_subtree(leaf))],
               [3, 6, n_rows], [4, 9, (12, [rg])]]
        w = _TWriter()
        w.struct(fmd)
        body += w.out + struct.pack("<I", len(w.out)) + b"PAR1"
        col = pq.read_table(io.BytesIO(bytes(body))).column(0)
        return col.slice(row_lo - first_row, row_hi - row_lo)


@lru_cache(maxsize=512)
def _member(url: str, off: int, size: int) -> _ParquetMember:
    return _ParquetMember(url, off, size)


def _find_member(url: str, source_id: int) -> Optional[_ParquetMember]:
    """Binary search the region's Parquet files (sorted by source_id)."""
    mem = _tar_parquet_members(url)
    lo, hi = 0, len(mem) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        pm = _member(url, *mem[mid])
        a, b = pm.sid_range
        if source_id < a:
            hi = mid - 1
        elif source_id > b:
            lo = mid + 1
        else:
            return pm
    return None


# ────────────────────────────────────────────────────────────────────
# public API
# ────────────────────────────────────────────────────────────────────
def epoch_photometry(source_id, columns: Optional[Sequence[str]] = LIGHTCURVE_COLUMNS,
                     table: str = "EpochPhotometry", workers: int = 8):
    """Epoch photometry rows of one Gaia DR4 source as a ``pyarrow.Table``.

    ``columns=None`` returns every column of the DZA table.  Raises
    :class:`DzaNoData` when the source is not in the mirror, network errors
    otherwise.
    """
    import pyarrow as pa

    source_id = int(source_id)
    region = _region_of(source_id)
    if region is None:
        raise DzaNoData("source_id outside every DZA region")
    url = TILE_URL.format(table=table, region=region)
    pm = _find_member(url, source_id)
    if pm is None:
        raise DzaNoData(f"not in region {region}")

    leaves = (range(len(pm.leaf_names)) if columns is None
              else [pm.leaf_names.index(c) for c in columns])
    parts = []
    for g in range(len(pm.row_groups)):
        a, b = pm.rg_range(g)
        if not a <= source_id <= b:
            continue
        oi, ci = pm.indexes(g)
        mins = [_i64(x) for x in _get(ci, 2)[1]]
        maxs = [_i64(x) for x in _get(ci, 3)[1]]
        pages = [k for k in range(len(mins)) if mins[k] <= source_id <= maxs[k]]
        if not pages:
            continue
        locs = oi[pm.sid_leaf]
        n_rg = _get(pm.row_groups[g], 3)
        r0 = _get(locs[pages[0]], 3)
        r1 = _get(locs[pages[-1] + 1], 3) if pages[-1] + 1 < len(locs) else n_rg
        sids = pm.read_rows(g, pm.sid_leaf, r0, r1).to_numpy()
        hit = (sids == source_id).nonzero()[0]
        if not len(hit):
            continue
        lo, hi = r0 + int(hit[0]), r0 + int(hit[-1]) + 1
        with ThreadPoolExecutor(min(workers, len(leaves))) as ex:
            cols = list(ex.map(lambda j: pm.read_rows(g, j, lo, hi), leaves))
        parts.append(pa.table({pm.field_name(j): c for j, c in zip(leaves, cols)}))
    if not parts:
        raise DzaNoData(f"not in region {region}")
    return pa.concat_tables(parts)
