"""Map captured virtual addresses to bytes in a Linux ELF64 core file.

``CoreImage`` reads an immutable core. ``CaptureStore`` layers page-sized
supplemental captures on top of such a core inside a bounded working
directory, with crash-safe revisions (generations) and named pinned views.
"""
import bisect
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import os
from os import path as osp
import re
import stat
import struct
import tempfile

HEADER = struct.Struct('<16sHHIQQQIHHHHHH')
PROGRAM = struct.Struct('<IIQQQQQQ')
MAX_HEADERS = 4096
MAX_READ = 1024 * 1024
ADDRESS_SPACE = 1 << 64

PAGE_SIZE = 4096
PAGE_MASK = PAGE_SIZE - 1
MAX_WINDOW_PAGES = 512
MAX_BATCH_PAGES = 32
MAX_PIN_NAMES = 2
POOL_SLOTS_MAX = 3 * MAX_WINDOW_PAGES + MAX_BATCH_PAGES
MAX_PIN_NAME = 32
# Worst case: two pinned full-window generations plus the current generation,
# with one staged batch (up to 32 pages) whose predecessors stay live until
# the atomic commit. The pool never grows beyond this fixed allocation.
STORAGE_LIMIT = 7 * 1024 * 1024
PIN_NAME_RE = re.compile(r'[A-Za-z0-9_-]{1,%d}' % MAX_PIN_NAME)

MANIFEST_NAME = 'manifest.json'
TMP_NAME = 'manifest.tmp'
POOL_NAME = 'pool.bin'
PUBLISH_LOCK_NAME = 'publish.lock'
META_LOCK_NAME = 'meta.lock'
MANIFEST_VERSION = 1


class InvalidCore(ValueError):
    pass


class AddressUnavailable(ValueError):
    def __init__(self, address, reason):
        self.address, self.reason = address, reason
        super().__init__(f'{reason} at {address:#x}')


@dataclass(frozen=True)
class Segment:
    start: int
    captured_end: int
    end: int
    offset: int


def _validate_range(address, size):
    if (type(address) is not int or type(size) is not int or not 0 <= address < ADDRESS_SPACE
            or not 1 <= size <= MAX_READ or address + size > ADDRESS_SPACE):
        raise ValueError('invalid virtual read range')


class CoreImage:
    """Own a read-only descriptor. The producer must keep the file immutable."""
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY)
        try:
            self.segments = self._parse(os.fstat(self.fd).st_size)
        except BaseException:
            self.close()
            raise
        self.starts = tuple(segment.start for segment in self.segments)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _exact(self, size, offset):
        if self.fd is None:
            raise ValueError('core image is closed')
        data = os.pread(self.fd, size, offset)
        if len(data) != size:
            raise InvalidCore('truncated core file')
        return data

    def _parse(self, length):
        fields = HEADER.unpack(self._exact(HEADER.size, 0))
        ident, kind, machine, version, _, table, _, _, header_size, entry_size, count, *_ = fields
        if ident[:7] != b'\x7fELF\x02\x01\x01' or kind != 4 or version != 1 or machine not in (62, 183):
            raise InvalidCore('expected a little-endian x86-64 or AArch64 ELF64 core')
        if header_size != HEADER.size or entry_size != PROGRAM.size or not 1 <= count <= MAX_HEADERS:
            raise InvalidCore('unsupported program header layout')
        if table < header_size or table + count * entry_size > length:
            raise InvalidCore('program header table outside file')
        rows = self._exact(count * entry_size, table)
        segments = []
        for kind, _, offset, addr, _, saved, mapped, align in PROGRAM.iter_unpack(rows):
            if kind != 1:
                continue
            if saved > mapped or addr + mapped > ADDRESS_SPACE or (saved and offset + saved > length):
                raise InvalidCore('PT_LOAD outside file or address space')
            if align > 1 and (align & (align - 1) or offset % align != addr % align):
                raise InvalidCore('invalid PT_LOAD alignment')
            if mapped:
                segments.append(Segment(addr, addr + saved, addr + mapped, offset))
        segments.sort(key=lambda segment: segment.start)
        if any(right.start < left.end for left, right in zip(segments, segments[1:])):
            raise InvalidCore('overlapping PT_LOAD mappings')
        return tuple(segments)

    def read(self, address, size):
        if self.fd is None:
            raise ValueError('core image is closed')
        _validate_range(address, size)
        end = address + size
        output = bytearray()
        while address < end:
            index = bisect.bisect_right(self.starts, address) - 1
            if index < 0 or address >= self.segments[index].end:
                raise AddressUnavailable(address, 'unmapped')
            segment = self.segments[index]
            if address >= segment.captured_end:
                raise AddressUnavailable(address, 'not captured')
            count = min(end, segment.captured_end) - address
            output.extend(self._exact(count, segment.offset + address - segment.start))
            address += count
        return bytes(output)


class PinnedView:
    """Read handle fixed to the generation captured when the name was pinned."""
    def __init__(self, store, name, generation, slots):
        self._store = store
        self._name = name
        self.generation = generation
        self._slots = dict(slots)
        self._closed = False

    @property
    def name(self):
        return self._name

    def read(self, address, size):
        if self._closed:
            raise ValueError('pinned view is closed')
        return self._store._read_pinned(self._slots, address, size)

    def close(self):
        if not self._closed:
            self._closed = True
            self._store._close_pin(self._name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class CaptureStore:
    """Crash-safe page-capture store layered over an immutable ``CoreImage``.

    The working directory holds one fixed-size slot pool, one JSON manifest
    and a lock file. Publishers swap whole batches atomically; analysts pin
    a name to a generation and keep reading it after later publications.
    """

    def __init__(self, base, directory, window):
        if not isinstance(window, tuple) or len(window) != 2:
            raise ValueError('window must be a (start, count) tuple')
        start, count = window
        if type(start) is not int or type(count) is not int:
            raise ValueError('window bounds must be integers')
        if start & PAGE_MASK or not 1 <= count <= MAX_WINDOW_PAGES:
            raise ValueError('window start must be page aligned and span 1..%d pages' % MAX_WINDOW_PAGES)
        if start + count * PAGE_SIZE > ADDRESS_SPACE:
            raise ValueError('window outside address space')
        self.base_path = base
        self.directory = osp.abspath(directory)
        self.window_start = start
        self.window_end = start + count * PAGE_SIZE
        self.window_pages = count
        # Two retained full windows, one active full window and one staged
        # batch are simultaneously live in the worst case.
        self.pool_slots = min(POOL_SLOTS_MAX, 3 * count + MAX_BATCH_PAGES)
        self.pool_bytes = self.pool_slots * PAGE_SIZE
        self._base = CoreImage(base)
        self._closed = False
        self._writer_alive = False
        try:
            self._validate_window()
            os.makedirs(self.directory, exist_ok=True)
            self._publish_lock_fd = os.open(osp.join(self.directory, PUBLISH_LOCK_NAME),
                                            os.O_RDWR | os.O_CREAT, 0o600)
            self._meta_lock_fd = os.open(osp.join(self.directory, META_LOCK_NAME),
                                         os.O_RDWR | os.O_CREAT, 0o600)
            entries = sorted(os.listdir(self.directory))
            if entries == sorted((PUBLISH_LOCK_NAME, META_LOCK_NAME)):
                self._initialize()
            elif MANIFEST_NAME in entries and POOL_NAME in entries:
                # A non-null staged reservation belongs either to a live
                # publisher (which still holds the publish lock) or to a
                # process that died at the staged checkpoint. Probe the lock
                # before deciding whether the slots may be reclaimed.
                self._writer_alive = not self._try_acquire_publish_lock()
                if not self._writer_alive:
                    self._release_publish_lock()
                self._reopen(entries)
            else:
                raise ValueError('working directory is not an empty capture store')
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ setup
    def _validate_window(self):
        for page in range(self.window_start, self.window_end, PAGE_SIZE):
            index = bisect.bisect_right(self._base.starts, page) - 1
            if index < 0:
                raise ValueError('window page %#x is outside PT_LOAD mappings' % page)
            segment = self._base.segments[index]
            if page < segment.start or page + PAGE_SIZE > segment.end:
                raise ValueError('window page %#x is not a fully mapped page' % page)

    def _pool_path(self):
        return osp.join(self.directory, POOL_NAME)

    def _manifest_path(self):
        return osp.join(self.directory, MANIFEST_NAME)

    def _fsync_dir(self):
        fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _initialize(self):
        self._pool_fd = os.open(self._pool_path(), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.ftruncate(self._pool_fd, self.pool_bytes)
            # Pre-fault every block once so slot allocation and reuse only
            # ever touches already-allocated blocks: st_blocks cannot grow
            # with the number of commits.
            zero = b'\0' * (1024 * 1024)
            for offset in range(0, self.pool_bytes, len(zero)):
                os.pwrite(self._pool_fd, zero[:min(len(zero), self.pool_bytes - offset)], offset)
            os.fsync(self._pool_fd)
            manifest = {
                'version': MANIFEST_VERSION,
                'base': osp.abspath(self.base_path),
                'window': [self.window_start, self.window_pages],
                'current': 0,
                # Cumulative page -> slot mapping of the active revision.
                'active': {},
                # A batch whose bytes are durable but whose generation switch
                # has not happened yet; None otherwise.
                'staged': None,
                'pins': {},
                'free': list(range(self.pool_slots)),
            }
            self._write_manifest(manifest)
            self._fsync_dir()
            self._manifest = manifest
        except BaseException:
            os.close(self._pool_fd)
            self._pool_fd = None
            raise

    def _reopen(self, entries):
        allowed = {PUBLISH_LOCK_NAME, META_LOCK_NAME, MANIFEST_NAME, POOL_NAME, TMP_NAME}
        if set(entries) - allowed:
            raise ValueError('working directory contains foreign files')
        # A leftover temp means the atomic rename never completed: the
        # existing manifest.json remains the authoritative generation.
        tmp_path = osp.join(self.directory, TMP_NAME)
        if osp.exists(tmp_path):
            os.unlink(tmp_path)
            self._fsync_dir()
        self._pool_fd = os.open(self._pool_path(), os.O_RDWR)
        if os.fstat(self._pool_fd).st_size != self.pool_bytes:
            raise ValueError('capture pool has unexpected size')
        with open(self._manifest_path(), encoding='utf-8') as handle:
            manifest = json.load(handle)
        self._check_manifest(manifest)
        # Reclaim a stale reservation only when no publisher is alive. While a
        # writer holds the publish lock its staged batch must stay reserved.
        if manifest.get('staged') and not self._writer_alive:
            manifest = self._recover_staged(manifest)
        self._manifest = manifest

    def _check_manifest(self, manifest):
        if not isinstance(manifest, dict) or manifest.get('version') != MANIFEST_VERSION:
            raise ValueError('invalid capture manifest')
        if manifest.get('window') != [self.window_start, self.window_pages]:
            raise ValueError('capture store window does not match the directory')
        if osp.abspath(manifest.get('base', '')) != osp.abspath(self.base_path):
            raise ValueError('capture store base core does not match the directory')
        if not isinstance(manifest.get('pins'), dict) or not isinstance(manifest.get('free'), list):
            raise ValueError('invalid capture manifest')
        if not isinstance(manifest.get('active'), dict):
            raise ValueError('invalid capture manifest')
    # ----------------------------------------------------------------- locking
    def _lock_meta(self):
        fcntl.flock(self._meta_lock_fd, fcntl.LOCK_EX)

    def _unlock_meta(self):
        fcntl.flock(self._meta_lock_fd, fcntl.LOCK_UN)

    def _acquire_publish_lock(self):
        # Non-blocking: at most one publish call per store. The lock is kept
        # across checkpoint callbacks and is released by the kernel if the
        # writer process is killed.
        try:
            fcntl.flock(self._publish_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('another publish is in progress') from None

    def _try_acquire_publish_lock(self):
        try:
            fcntl.flock(self._publish_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False

    def _release_publish_lock(self):
        fcntl.flock(self._publish_lock_fd, fcntl.LOCK_UN)

    def _read_manifest(self):
        with open(self._manifest_path(), encoding='utf-8') as handle:
            manifest = json.load(handle)
        self._check_manifest(manifest)
        return manifest

    def _write_json(self, name, payload):
        target = osp.join(self.directory, name)
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            blob = json.dumps(payload, separators=(',', ':')).encode('utf-8')
            view = memoryview(blob)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)

    def _read_json(self, name):
        with open(osp.join(self.directory, name), encoding='utf-8') as handle:
            return json.load(handle)

    def _write_manifest(self, manifest):
        # The only operation that changes the visible generation: an atomic
        # rename plus a directory fsync. staged.json never takes this path.
        self._write_json(TMP_NAME, manifest)
        os.replace(osp.join(self.directory, TMP_NAME), self._manifest_path())
        self._fsync_dir()

    # ---------------------------------------------------------------- publish
    def publish(self, pages, *, checkpoint=None):
        if self._closed:
            raise ValueError('capture store is closed')
        if checkpoint is not None and not callable(checkpoint):
            raise ValueError('checkpoint must be callable')
        batch = self._validate_batch(pages)

        # Held across both callbacks: a killed writer releases it via the
        # kernel, and no other publish can interleave with this one.
        self._acquire_publish_lock()
        try:
            self._lock_meta()
            try:
                manifest = self._read_manifest()
                # The publish lock is exclusive, so a non-null reservation can
                # only be a leftover from a writer that died at staged.
                if manifest.get('staged'):
                    manifest = self._recover_staged(manifest)
                active_slots = set(manifest['active'].values())
                for entry in manifest['pins'].values():
                    active_slots.update(entry['pages'].values())
                # Never pick a slot that can still be read by any view: the
                # whole batch lands in fresh slots (copy on write).
                candidates = [slot for slot in manifest['free'] if slot not in active_slots]
                if len(candidates) < len(batch):
                    raise RuntimeError('capture pool exhausted')
                chosen = {}
                for address, _data in batch:
                    chosen[address] = candidates.pop()
                # Reserve the slots inside the manifest itself. current and
                # active are untouched, so the old generation stays visible;
                # the free list is already correct for concurrent reopeners.
                reserved = dict(manifest)
                reserved['staged'] = {
                    'slots': sorted(chosen.values()),
                    'pages': {str(address): slot for address, slot in chosen.items()},
                }
                reserved['free'] = sorted(set(manifest['free']) - set(chosen.values()))
                self._write_manifest(reserved)
                self._manifest = reserved
            finally:
                self._unlock_meta()
            for address, data in batch:
                slot = chosen[address]
                view = memoryview(data)
                offset = slot * PAGE_SIZE
                while view:
                    written = os.pwrite(self._pool_fd, view, offset)
                    view = view[written:]
                    offset += written
            os.fsync(self._pool_fd)

            # Stage point: every byte is durable and the reservation is on
            # disk, but current/active still name the previous generation.
            # A kill here leaves the old revision fully readable.
            if checkpoint is not None:
                try:
                    checkpoint('staged')
                except BaseException:
                    # The batch never became visible: hand the fresh slots back.
                    self._abort_staged(chosen.values())
                    raise

            # Commit point: the rename is the single atomic generation switch.
            self._lock_meta()
            try:
                latest = self._read_manifest()
                new_generation = latest['current'] + 1
                page_map = dict(latest['staged']['pages'])
                # The active mapping is cumulative across batches within the
                # current revision: replaced pages point at the fresh slots.
                new_active = dict(latest['active'])
                replaced_slots = set()
                for key, slot in page_map.items():
                    old = new_active.get(key)
                    if old is not None:
                        replaced_slots.add(old)
                    new_active[key] = slot
                pinned_slots = set()
                for entry in latest['pins'].values():
                    pinned_slots.update(entry['pages'].values())
                # Old slots freed by replacement stay allocated only while a
                # pin still references them.
                dead_slots = replaced_slots - pinned_slots
                new_manifest = dict(latest)
                new_manifest['current'] = new_generation
                new_manifest['active'] = new_active
                new_manifest['staged'] = None
                new_manifest['free'] = sorted(set(latest['free']) | dead_slots)
                self._write_manifest(new_manifest)
                self._manifest = new_manifest
            finally:
                self._unlock_meta()

            # Committed point: reopening any process must see the new revision.
            if checkpoint is not None:
                checkpoint('committed')
            return new_generation
        finally:
            self._release_publish_lock()

    def _recover_staged(self, manifest):
        """Reclaim slots reserved by a writer that died while a batch was staged."""
        staged = manifest.get('staged') or {}
        reserved = set(staged.get('slots', ()))
        recovered = dict(manifest)
        recovered['staged'] = None
        recovered['free'] = sorted(set(manifest['free']) | reserved)
        self._write_manifest(recovered)
        self._manifest = recovered
        return recovered

    def _abort_staged(self, slots):
        """A staged batch failed its callback: release its reservation."""
        self._lock_meta()
        try:
            manifest = self._read_manifest()
            manifest['staged'] = None
            manifest['free'] = sorted(set(manifest['free']) | set(slots))
            self._write_manifest(manifest)
            self._manifest = manifest
        finally:
            self._unlock_meta()

    def _validate_batch(self, pages):
        try:
            items = list(pages)
        except TypeError:
            raise ValueError('pages must be an iterable of (address, bytes) pairs') from None
        if not 1 <= len(items) <= MAX_BATCH_PAGES:
            raise ValueError('publish expects 1..%d page pairs' % MAX_BATCH_PAGES)
        batch = []
        seen = set()
        for item in items:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError('each page must be a (address, bytes) pair')
            address, data = item
            if type(address) is not int or address & PAGE_MASK:
                raise ValueError('page address must be a page-aligned integer')
            if not (self.window_start <= address < self.window_end):
                raise ValueError('page %#x is outside the capture window' % address)
            if address in seen:
                raise ValueError('duplicate page %#x in batch' % address)
            if not isinstance(data, bytes) or len(data) != PAGE_SIZE:
                raise ValueError('each capture must be exactly %d bytes' % PAGE_SIZE)
            seen.add(address)
            batch.append((address, data))
        return batch

    # -------------------------------------------------------------------- pins
    def pin(self, name):
        if self._closed:
            raise ValueError('capture store is closed')
        if not isinstance(name, str) or not PIN_NAME_RE.fullmatch(name):
            raise ValueError('pin name must be 1..%d ASCII letters, digits, _ or -' % MAX_PIN_NAME)
        self._lock_meta()
        try:
            manifest = self._read_manifest()
            pins = manifest['pins']
            if name in pins:
                entry = pins[name]
                entry['refs'] += 1
                generation = entry['gen']
            else:
                if len(pins) >= MAX_PIN_NAMES:
                    raise ValueError('at most %d pin names may be retained' % MAX_PIN_NAMES)
                generation = manifest['current']
                # Snapshot the complete cumulative mapping: earlier batches of
                # this revision remain visible through the pin forever.
                pages = dict(manifest['active'])
                entry = {'gen': generation, 'pages': pages, 'refs': 1}
                pins[name] = entry
            self._write_manifest(manifest)
            self._manifest = manifest
            slots = {int(address): slot for address, slot in entry['pages'].items()}
        finally:
            self._unlock_meta()
        return PinnedView(self, name, generation, slots)

    def _close_pin(self, name):
        self._lock_meta()
        try:
            manifest = self._read_manifest()
            entry = manifest['pins'].get(name)
            if entry is not None and entry['refs'] > 0:
                entry['refs'] -= 1
                self._write_manifest(manifest)
                self._manifest = manifest
        finally:
            self._unlock_meta()

    def release(self, name):
        if self._closed:
            raise ValueError('capture store is closed')
        if not isinstance(name, str) or not PIN_NAME_RE.fullmatch(name):
            raise ValueError('invalid pin name')
        self._lock_meta()
        try:
            manifest = self._read_manifest()
            pins = manifest['pins']
            if name not in pins:
                raise ValueError('unknown pin name %r' % name)
            if pins[name]['refs'] > 0:
                raise ValueError('pin name %r still has open views' % name)
            del pins[name]
            self._write_manifest(manifest)
            self._manifest = manifest
        finally:
            self._unlock_meta()

    @property
    def generation(self):
        return self._manifest['current']

    # ------------------------------------------------------------------- reads
    def _read_pinned(self, slots, address, size):
        if self._closed:
            raise ValueError('capture store is closed')
        _validate_range(address, size)
        end = address + size
        output = bytearray()
        base = self._base
        while address < end:
            page = address & ~PAGE_MASK
            if self.window_start <= address < self.window_end:
                slot = slots.get(page)
                if slot is not None:
                    count = min(end, page + PAGE_SIZE) - address
                    data = os.pread(self._pool_fd, count, slot * PAGE_SIZE + (address & PAGE_MASK))
                    if len(data) != count:
                        raise InvalidCore('truncated capture pool')
                    output.extend(data)
                    address += count
                    continue
            index = bisect.bisect_right(base.starts, address) - 1
            if index < 0 or address >= base.segments[index].end:
                raise AddressUnavailable(address, 'unmapped')
            segment = base.segments[index]
            if address >= segment.captured_end:
                raise AddressUnavailable(address, 'not captured')
            count = min(end, segment.captured_end) - address
            output.extend(base._exact(count, segment.offset + address - segment.start))
            address += count
        return bytes(output)

    # ----------------------------------------------------------------- storage
    def storage_used(self):
        """Allocated bytes (st_blocks * 512) of live and open-deleted work files."""
        total = 0
        seen = set()
        for name in os.listdir(self.directory):
            target = osp.join(self.directory, name)
            result = os.stat(target, follow_symlinks=False)
            if stat.S_ISREG(result.st_mode):
                seen.add((result.st_dev, result.st_ino))
                total += result.st_blocks * 512
        if self._pool_fd is not None:
            result = os.fstat(self._pool_fd)
            key = (result.st_dev, result.st_ino)
            if key not in seen:
                seen.add(key)
                total += result.st_blocks * 512
        return total

    def close(self):
        if self._closed:
            return
        self._closed = True
        if getattr(self, '_pool_fd', None) is not None:
            os.close(self._pool_fd)
            self._pool_fd = None
        if getattr(self, '_publish_lock_fd', None) is not None:
            os.close(self._publish_lock_fd)
            self._publish_lock_fd = None
        if getattr(self, '_meta_lock_fd', None) is not None:
            os.close(self._meta_lock_fd)
            self._meta_lock_fd = None
        if getattr(self, '_base', None) is not None:
            self._base.close()
            self._base = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------------------
# Redacted release packages and receipt-based candidate acceptance
# ---------------------------------------------------------------------------

RELEASE_FORMAT = 'core-image-release-receipt/1'
RELEASE_VERSION = 1
RELEASE_IO_CHUNK = 128 * 1024
RELEASE_EXTRA_DATA_LIMIT = 2 * 1024 * 1024
RELEASE_SOURCE_DEDUP_LIMIT = 32 * 1024 * 1024
RELEASE_VA_CAPTURE_LIMIT = 128 * 1024 * 1024
RELEASE_BLOCKED_LIMIT = 256

ELF_HEADER_BYTES = HEADER.size
ZERO_IDENT_TAIL = b'\0' * 9


@dataclass(frozen=True)
class ReleaseLoad:
    flags: int
    offset: int
    vaddr: int
    paddr: int
    filesz: int
    memsz: int
    align: int


def _merge_intervals(intervals):
    """Merge half-open intervals. Adjacent intervals are also unioned."""
    ordered = sorted((int(start), int(end)) for start, end in intervals if end > start)
    merged = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        elif end > merged[-1][1]:
            merged[-1][1] = end
    return [(start, end) for start, end in merged]


def _subtract_intervals(base, cuts):
    """Return ``base - union(cuts)`` for disjoint, sorted base intervals."""
    result = []
    for base_start, base_end in base:
        cursor = base_start
        for cut_start, cut_end in cuts:
            if cut_end <= cursor:
                continue
            if cut_start >= base_end:
                break
            if cut_start > cursor:
                result.append((cursor, min(cut_start, base_end)))
            cursor = max(cursor, cut_end)
            if cursor >= base_end:
                break
        if cursor < base_end:
            result.append((cursor, base_end))
    return result


def _intervals_overlap(left, right):
    return max(left[0], right[0]) < min(left[1], right[1])


def _read_exact(fd, size, offset, read_at=None):
    """Read exactly ``size`` bytes, always through ``read_at`` when supplied."""
    if type(size) is not int or size < 0 or type(offset) is not int or offset < 0:
        raise ValueError('invalid file read range')
    if size == 0:
        return b''
    if read_at is None:
        data = os.pread(fd, size, offset)
        if len(data) != size:
            raise InvalidCore('truncated ELF file')
        return bytes(data)

    chunks = []
    wanted = size
    position = offset
    while wanted:
        chunk = read_at(fd, wanted, position)
        if isinstance(chunk, memoryview):
            chunk = chunk.tobytes()
        elif isinstance(chunk, bytearray):
            chunk = bytes(chunk)
        elif not isinstance(chunk, bytes):
            raise InvalidCore('read_at must return bytes-like data')
        if not chunk:
            raise InvalidCore('truncated ELF file')
        if len(chunk) > wanted:
            chunk = chunk[:wanted]
        chunks.append(chunk)
        consumed = len(chunk)
        wanted -= consumed
        position += consumed
    return b''.join(chunks)


def _write_all(fd, data, offset):
    view = memoryview(data)
    while view:
        written = os.pwrite(fd, view, offset)
        if written <= 0:
            raise OSError('short write to release artifact')
        view = view[written:]
        offset += written


def _fsync_directory(path):
    directory_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _validate_blocked(blocked):
    try:
        items = list(blocked)
    except TypeError:
        raise ValueError('blocked must be an iterable of (start, end) intervals') from None
    if len(items) > RELEASE_BLOCKED_LIMIT:
        raise ValueError('blocked may contain at most %d intervals' % RELEASE_BLOCKED_LIMIT)

    intervals = []
    for item in items:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError('each blocked interval must be a (start, end) pair')
        start, end = item
        if type(start) is not int or type(end) is not int:
            raise ValueError('blocked interval endpoints must be integers')
        if not (0 <= start < end <= ADDRESS_SPACE):
            raise ValueError('blocked interval is outside the 64-bit address space')
        if start & PAGE_MASK or end & PAGE_MASK:
            raise ValueError('blocked interval endpoints must be page aligned')
        intervals.append((start, end))
    return intervals


def _parse_release_header(header, length):
    if len(header) != ELF_HEADER_BYTES:
        raise InvalidCore('truncated ELF64 header')
    (ident, kind, machine, version, entry, phoff, shoff, flags,
     ehsize, phentsize, phnum, shentsize, shnum, shstrndx) = HEADER.unpack(header)

    if ident[:7] != b'\x7fELF\x02\x01\x01':
        raise InvalidCore('expected a little-endian ELF64 core')
    if kind != 4 or version != 1 or machine not in (62, 183):
        raise InvalidCore('expected a little-endian x86-64 or AArch64 ELF64 core')
    if ehsize != ELF_HEADER_BYTES or phentsize != PROGRAM.size:
        raise InvalidCore('unsupported ELF64 header layout')
    if not 1 <= phnum <= MAX_HEADERS:
        raise InvalidCore('program header count must be between 1 and %d' % MAX_HEADERS)
    table_end = phoff + phnum * PROGRAM.size
    if phoff < ELF_HEADER_BYTES or table_end > length:
        raise InvalidCore('program header table outside file')

    return {
        'ident': ident,
        'kind': kind,
        'machine': machine,
        'version': version,
        'entry': entry,
        'phoff': phoff,
        'shoff': shoff,
        'flags': flags,
        'ehsize': ehsize,
        'phentsize': phentsize,
        'phnum': phnum,
        'shentsize': shentsize,
        'shnum': shnum,
        'shstrndx': shstrndx,
        'table_end': table_end,
    }


def _ensure_loads_nonoverlapping(loads):
    ordered = sorted(loads, key=lambda load: load.vaddr)
    for left, right in zip(ordered, ordered[1:]):
        if right.vaddr < left.vaddr + left.memsz:
            raise InvalidCore('overlapping PT_LOAD mappings')


def _parse_release_loads(table, length, *, strict_candidate=False, check_overlap=True):
    loads = []
    for row in PROGRAM.iter_unpack(table):
        (p_type, p_flags, p_offset, p_vaddr, p_paddr,
         p_filesz, p_memsz, p_align) = row
        if p_type != 1:
            if strict_candidate:
                raise InvalidCore('candidate program header table may contain only PT_LOAD')
            continue

        if p_filesz > p_memsz:
            raise InvalidCore('PT_LOAD p_filesz exceeds p_memsz')
        if p_vaddr + p_memsz > ADDRESS_SPACE:
            raise InvalidCore('PT_LOAD virtual range outside address space')
        if p_filesz and p_offset + p_filesz > length:
            raise InvalidCore('PT_LOAD outside file')
        if p_align > 1 and (p_align & (p_align - 1) or
                            p_offset % p_align != p_vaddr % p_align):
            raise InvalidCore('invalid PT_LOAD alignment')

        if strict_candidate:
            if p_flags != 0:
                raise InvalidCore('candidate PT_LOAD p_flags must be zero')
            if p_paddr != 0:
                raise InvalidCore('candidate PT_LOAD p_paddr must be zero')
            if p_align and (p_align & (p_align - 1)):
                raise InvalidCore('invalid PT_LOAD p_align')

        if p_memsz:
            loads.append(ReleaseLoad(p_flags, p_offset, p_vaddr, p_paddr,
                                      p_filesz, p_memsz, p_align))

    loads.sort(key=lambda load: load.vaddr)
    if check_overlap:
        _ensure_loads_nonoverlapping(loads)
    return loads


def _coerce_receipt(receipt):
    if isinstance(receipt, dict):
        credential = receipt
    elif isinstance(receipt, os.PathLike):
        with open(receipt, 'rb') as handle:
            credential = json.load(handle)
    elif isinstance(receipt, str):
        try:
            credential = json.loads(receipt)
        except json.JSONDecodeError:
            with open(receipt, encoding='utf-8') as handle:
                credential = json.load(handle)
    elif isinstance(receipt, (bytes, bytearray)):
        credential = json.loads(bytes(receipt).decode('utf-8'))
    elif hasattr(receipt, 'read'):
        credential = json.load(receipt)
    else:
        raise InvalidCore('invalid release receipt')
    if not isinstance(credential, dict):
        raise InvalidCore('invalid release receipt')
    return credential


def _receipt_interval_list(credential, key):
    value = credential.get(key)
    if not isinstance(value, list):
        raise InvalidCore('invalid release receipt: missing %s' % key)
    intervals = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise InvalidCore('invalid release receipt: bad %s interval' % key)
        start, end = item
        if type(start) is not int or type(end) is not int or not (0 <= start < end <= ADDRESS_SPACE):
            raise InvalidCore('invalid release receipt: bad %s bounds' % key)
        intervals.append((start, end))
    return _merge_intervals(intervals)


def _validate_receipt(credential):
    if credential.get('format') != RELEASE_FORMAT or credential.get('version') != RELEASE_VERSION:
        raise InvalidCore('unsupported release receipt format')
    machine = credential.get('machine')
    if machine not in (62, 183):
        raise InvalidCore('invalid release receipt machine type')

    mapped = _receipt_interval_list(credential, 'mapped')

    evidence = []
    if 'pages' in credential:
        # Compact page evidence: [virtual_start, sha256, virtual_start, ...].
        raw_pages = credential.get('pages')
        page_size = credential.get('page_size', PAGE_SIZE)
        if (not isinstance(raw_pages, list) or len(raw_pages) % 2 != 0 or
                type(page_size) is not int or page_size <= 0):
            raise InvalidCore('invalid release receipt page evidence')
        for index in range(0, len(raw_pages), 2):
            start, digest = raw_pages[index], raw_pages[index + 1]
            end = start + page_size
            if (type(start) is not int or not (0 <= start < end <= ADDRESS_SPACE) or
                    not isinstance(digest, str) or len(digest) != 64 or
                    any(ch not in '0123456789abcdef' for ch in digest)):
                raise InvalidCore('invalid release receipt page evidence')
            evidence.append((start, end, digest))
    else:
        raw_evidence = credential.get('captured')
        if not isinstance(raw_evidence, list):
            raise InvalidCore('invalid release receipt: missing captured evidence')
        for item in raw_evidence:
            if isinstance(item, dict):
                start, end = item.get('start'), item.get('end')
                digest = item.get('sha256')
            elif isinstance(item, (list, tuple)) and len(item) == 3:
                start, end, digest = item
            else:
                raise InvalidCore('invalid release receipt evidence')
            if (type(start) is not int or type(end) is not int or
                    not (0 <= start < end <= ADDRESS_SPACE) or
                    not isinstance(digest, str) or len(digest) != 64 or
                    any(ch not in '0123456789abcdef' for ch in digest)):
                raise InvalidCore('invalid release receipt evidence')
            evidence.append((start, end, digest))

    captured_union = _merge_intervals((start, end) for start, end, _ in evidence)
    for start, end in captured_union:
        if not any(ms <= start and end <= me for ms, me in mapped):
            raise InvalidCore('release receipt captured range outside mapping')
    return machine, mapped, evidence, captured_union


def _data_extents(fd, size):
    """Yield filesystem-allocated data extents using sparse-file seek semantics."""
    position = 0
    while position < size:
        try:
            data_start = os.lseek(fd, position, os.SEEK_DATA)
        except OSError as exc:
            if exc.errno == errno.ENXIO:
                return
            raise
        if data_start >= size:
            return
        try:
            hole_start = os.lseek(fd, data_start, os.SEEK_HOLE)
        except OSError:
            hole_start = size
        if hole_start <= data_start:
            hole_start = size
        extent_end = min(hole_start, size)
        yield data_start, extent_end
        position = extent_end


def _verify_candidate_bytes(fd, captured_segments, evidence, read_at):
    segments = sorted(captured_segments, key=lambda load: load.vaddr)
    starts = [segment.vaddr for segment in segments]

    # The release contract is page aligned.  Verify each distinct candidate
    # physical page-range once and compare it with every virtual page mapped to
    # it; this keeps shared aliases well below the two-reads-per-byte budget.
    page_evidence = all(end - start == PAGE_SIZE for start, end, _ in evidence)
    if page_evidence:
        physical_groups = {}
        for evidence_index, (start, end, _expected_digest) in enumerate(evidence):
            index = bisect.bisect_right(starts, start) - 1
            if index < 0:
                raise InvalidCore('evidence mismatch: virtual range is not captured')
            segment = segments[index]
            captured_end = segment.vaddr + segment.filesz
            if start < segment.vaddr or end > captured_end:
                # A candidate split inside an evidence page needs ordered,
                # byte-stream verification below.
                page_evidence = False
                break
            physical_start = segment.offset + (start - segment.vaddr)
            physical_key = (physical_start, physical_start + PAGE_SIZE)
            physical_groups.setdefault(physical_key, []).append(evidence_index)

        if page_evidence:
            for (physical_start, physical_end), evidence_indexes in physical_groups.items():
                data = _read_exact(
                    fd, physical_end - physical_start, physical_start, read_at)
                digest = hashlib.sha256(data).hexdigest()
                for evidence_index in evidence_indexes:
                    expected = evidence[evidence_index][2]
                    if digest != expected:
                        start, end, _ = evidence[evidence_index]
                        raise InvalidCore(
                            'evidence mismatch: actual bytes differ for virtual '
                            'page 0x%x..0x%x' % (start, end))
            return

    for start, end, expected_digest in sorted(evidence, key=lambda item: item[0]):
        digest = hashlib.sha256()
        position = start

        while position < end:
            index = bisect.bisect_right(starts, position) - 1
            if index < 0:
                raise InvalidCore('evidence mismatch: virtual range is not captured')
            segment = segments[index]
            captured_end = segment.vaddr + segment.filesz
            if position < segment.vaddr or position >= captured_end:
                raise InvalidCore('evidence mismatch: virtual coverage differs from receipt')

            chunk_size = min(RELEASE_IO_CHUNK, end - position, captured_end - position)
            if chunk_size <= 0:
                raise InvalidCore('evidence mismatch: invalid captured range')
            file_offset = segment.offset + (position - segment.vaddr)
            data = _read_exact(fd, chunk_size, file_offset, read_at)
            digest.update(data)
            position += len(data)

        if digest.hexdigest() != expected_digest:
            raise InvalidCore(
                'evidence mismatch: actual bytes differ for virtual range '
                '0x%x..0x%x' % (start, end))


def _scan_candidate_extra_bytes(fd, size, allowed_intervals, read_at):
    allowed = _merge_intervals(allowed_intervals)
    extra_parts = []
    reported_extra = 0

    # Sparse holes are zero by filesystem semantics and are not read.  Only
    # allocated extents outside the three permitted physical regions are
    # inspected; the aggregate inspected length is bounded by the 2 MiB quota.
    for extent_start, extent_end in _data_extents(fd, size):
        for part_start, part_end in _subtract_intervals(
                [(extent_start, extent_end)], allowed):
            part_length = part_end - part_start
            if reported_extra + part_length > RELEASE_EXTRA_DATA_LIMIT:
                raise InvalidCore(
                    'candidate reports more than 2 MiB of data outside the ELF '
                    'header, program header table and payload regions')
            reported_extra += part_length
            extra_parts.append((part_start, part_end))

    for part_start, part_end in extra_parts:
        position = part_start
        while position < part_end:
            chunk_size = min(RELEASE_IO_CHUNK, part_end - position)
            data = _read_exact(fd, chunk_size, position, read_at)
            for index, byte in enumerate(data):
                if byte != 0:
                    raise InvalidCore(
                        'extra bytes: nonzero byte at file offset 0x%x outside '
                        'the permitted ELF regions' % (position + index))
            position += len(data)


def prepare_release(source, destination, blocked, *, read_at=None):
    """Create an atomic, redacted ELF64 release core and its receipt.

    The source file is only read through ``read_at`` when supplied.  Physical
    payload bytes selected by a blocked virtual page are removed from every
    virtual mapping that references the same source file bytes.
    """
    if read_at is not None and not callable(read_at):
        raise ValueError('read_at must be callable')

    blocked_intervals = _validate_blocked(blocked)
    source_path = os.fspath(source)
    destination_path = os.fspath(destination)
    parent = osp.dirname(osp.abspath(destination_path))

    source_fd = os.open(source_path, os.O_RDONLY)
    output_fd = -1
    temporary_path = None
    try:
        source_stat = os.fstat(source_fd)
        source_size = source_stat.st_size
        if source_size > (1 << 32):
            raise InvalidCore('source core logical size exceeds the 4 GiB limit')
        try:
            destination_stat = os.stat(destination_path)
        except FileNotFoundError:
            destination_stat = None
        if destination_stat is not None and (
                destination_stat.st_dev, destination_stat.st_ino) == (
                source_stat.st_dev, source_stat.st_ino):
            raise ValueError('release destination must not be the immutable source file')

        header = _read_exact(source_fd, ELF_HEADER_BYTES, 0, read_at)
        source_header = _parse_release_header(header, source_size)
        table_bytes = _read_exact(
            source_fd, source_header['phnum'] * PROGRAM.size,
            source_header['phoff'], read_at)
        loads = _parse_release_loads(table_bytes, source_size)

        table_interval = (source_header['phoff'], source_header['table_end'])
        for load in loads:
            if load.filesz:
                payload_interval = (load.offset, load.offset + load.filesz)
                if (_intervals_overlap(payload_interval, (0, ELF_HEADER_BYTES)) or
                        _intervals_overlap(payload_interval, table_interval)):
                    raise InvalidCore(
                        'source PT_LOAD payload physically overlaps the ELF '
                        'header or program header table')

        physical_references = [
            (load.offset, load.offset + load.filesz)
            for load in loads if load.filesz
        ]
        physical_union = _merge_intervals(physical_references)
        deduplicated_payload_bytes = sum(end - start for start, end in physical_union)
        if deduplicated_payload_bytes > RELEASE_SOURCE_DEDUP_LIMIT:
            raise InvalidCore('deduplicated source payload exceeds 32 MiB')
        virtual_payload_bytes = sum(load.filesz for load in loads)
        if virtual_payload_bytes > RELEASE_VA_CAPTURE_LIMIT:
            raise InvalidCore('virtual captured payload exceeds 128 MiB')

        blocked_union = _merge_intervals(blocked_intervals)

        # Map blocked virtual-page hits to exact source file byte ranges.
        # These ranges are never read or hashed.
        forbidden_physical = []
        for load in loads:
            if not load.filesz:
                continue
            captured_virtual_end = load.vaddr + load.filesz
            for blocked_start, blocked_end in blocked_union:
                hit_virtual_start = max(load.vaddr, blocked_start)
                hit_virtual_end = min(captured_virtual_end, blocked_end)
                if hit_virtual_start < hit_virtual_end:
                    forbidden_physical.append((
                        load.offset + (hit_virtual_start - load.vaddr),
                        load.offset + (hit_virtual_end - load.vaddr)))
        forbidden_union = _merge_intervals(forbidden_physical)
        allowed_physical = _subtract_intervals(physical_union, forbidden_union)

        canonical_payloads = []
        for canonical_id, (payload_start, payload_end) in enumerate(allowed_physical):
            canonical_payloads.append({
                'id': canonical_id,
                'start': payload_start,
                'end': payload_end,
                'length': payload_end - payload_start,
                'dest_offset': 0,
                'atoms': [],
                'digest': None,
            })
        canonical_starts = [payload['start'] for payload in canonical_payloads]

        # The stated production fixture uses page-aligned VA/offset/length.
        # Keep page alignment for the artifact; byte-granular inputs still work
        # by using p_align=1, which is valid ELF alignment.
        page_aligned_plan = all(
            load.filesz == 0 or (
                load.vaddr & PAGE_MASK == 0 and
                load.offset & PAGE_MASK == 0 and
                load.filesz & PAGE_MASK == 0
            )
            for load in loads
        )

        fragments = []
        evidence_atoms = []
        for load in loads:
            mapped_end = load.vaddr + load.memsz
            if load.filesz:
                source_span = [(load.offset, load.offset + load.filesz)]
                allowed_chunks = _subtract_intervals(source_span, forbidden_union)
            else:
                allowed_chunks = []

            cursor = load.vaddr
            for source_start, source_end in allowed_chunks:
                virtual_start = load.vaddr + (source_start - load.offset)
                virtual_end = load.vaddr + (source_end - load.offset)
                canonical_index = bisect.bisect_right(canonical_starts, source_start) - 1
                if (canonical_index < 0 or
                        source_end > canonical_payloads[canonical_index]['end']):
                    raise InvalidCore('internal release payload mapping error')

                atom = {
                    'start': virtual_start,
                    'end': virtual_end,
                    'canonical': canonical_index,
                    'source_start': source_start,
                    'source_end': source_end,
                    'hasher': None if page_aligned_plan else hashlib.sha256(),
                    'digest': None,
                }
                evidence_atoms.append(atom)
                canonical_payloads[canonical_index]['atoms'].append(atom)

                if cursor < virtual_start:
                    fragments.append({
                        'start': cursor, 'end': virtual_start,
                        'filesz': 0, 'offset': 0,
                    })
                fragments.append({
                    'start': virtual_start, 'end': virtual_end,
                    'filesz': virtual_end - virtual_start,
                    'offset': 0, 'atom': atom,
                })
                cursor = virtual_end

            if cursor < mapped_end:
                fragments.append({
                    'start': cursor, 'end': mapped_end,
                    'filesz': 0, 'offset': 0,
                })

        if not fragments:
            raise InvalidCore('source core has no PT_LOAD mapping to release')
        if len(fragments) > MAX_HEADERS:
            raise InvalidCore(
                'redacted release requires %d PT_LOAD headers; baseline limit is %d'
                % (len(fragments), MAX_HEADERS))

        program_count = len(fragments)
        table_offset = ELF_HEADER_BYTES
        table_end = table_offset + program_count * PROGRAM.size

        if canonical_payloads:
            if page_aligned_plan:
                payload_cursor = (table_end + PAGE_MASK) & ~PAGE_MASK
                output_align = PAGE_SIZE
            else:
                payload_cursor = table_end
                output_align = 1
            for payload in canonical_payloads:
                payload['dest_offset'] = payload_cursor
                payload_cursor += payload['length']
            artifact_size = payload_cursor
        else:
            output_align = PAGE_SIZE if page_aligned_plan else 1
            artifact_size = table_end

        for fragment in fragments:
            if fragment['filesz']:
                atom = fragment['atom']
                payload = canonical_payloads[atom['canonical']]
                fragment['offset'] = (
                    payload['dest_offset'] +
                    atom['source_start'] - payload['start']
                )

        # Copy/hash streaming visits source offsets in order; sort the alias
        # tasks attached to each deduplicated physical extent.
        for payload in canonical_payloads:
            payload['atoms'].sort(key=lambda atom: (atom['source_start'],
                                                     atom['source_end']))

        output_header = bytearray(ELF_HEADER_BYTES)
        output_header[:16] = b'\x7fELF\x02\x01\x01' + ZERO_IDENT_TAIL
        struct.pack_into('<HHI', output_header, 16, 4, source_header['machine'], 1)
        # e_entry (offset 24) and e_flags (offset 48) remain zero.
        struct.pack_into('<Q', output_header, 32, table_offset)
        # e_shoff at 40 remains zero: no section header table.
        struct.pack_into('<HHHHHH', output_header, 52,
                         ELF_HEADER_BYTES, PROGRAM.size, program_count, 0, 0, 0)

        output_table = bytearray(program_count * PROGRAM.size)
        for index, fragment in enumerate(fragments):
            row = PROGRAM.pack(
                1,                          # PT_LOAD
                0,                          # p_flags is zero
                fragment['offset'],
                fragment['start'],
                0,                          # p_paddr is zero
                fragment['filesz'],
                fragment['end'] - fragment['start'],
                output_align,
            )
            row_offset = index * PROGRAM.size
            output_table[row_offset:row_offset + PROGRAM.size] = row

        source_page_digests = {}
        os.makedirs(parent, exist_ok=True)
        output_fd, temporary_path = tempfile.mkstemp(
            prefix='.core-release-', suffix='.tmp', dir=parent)
        try:
            os.fchmod(output_fd, 0o644)
            os.ftruncate(output_fd, artifact_size)
            _write_all(output_fd, bytes(output_header), 0)
            _write_all(output_fd, bytes(output_table), table_offset)

            # One streaming pass over each deduplicated allowed source extent.
            # Forbidden ranges are absent from this read plan.
            for payload in canonical_payloads:
                current = payload['start']
                payload_end = payload['end']
                while current < payload_end:
                    chunk_size = min(RELEASE_IO_CHUNK, payload_end - current)
                    data = _read_exact(source_fd, chunk_size, current, read_at)
                    destination_offset = payload['dest_offset'] + (current - payload['start'])
                    _write_all(output_fd, data, destination_offset)

                    if page_aligned_plan and len(data) % PAGE_SIZE == 0:
                        for page_offset in range(0, len(data), PAGE_SIZE):
                            page = data[page_offset:page_offset + PAGE_SIZE]
                            source_page_digests[current + page_offset] = (
                                hashlib.sha256(page).hexdigest())

                    for atom in payload['atoms']:
                        atom_hasher = atom['hasher']
                        if atom_hasher is None:
                            continue
                        atom_start = atom['source_start']
                        atom_end = atom['source_end']
                        if atom_end <= current:
                            continue
                        if atom_start >= current + len(data):
                            break
                        overlap_start = max(atom_start, current)
                        overlap_end = min(atom_end, current + len(data))
                        atom_hasher.update(
                            data[overlap_start - current:overlap_end - current])

                    current += len(data)

                for atom in payload['atoms']:
                    if atom['hasher'] is not None:
                        atom['digest'] = atom['hasher'].hexdigest()

            os.fsync(output_fd)
            os.close(output_fd)
            output_fd = -1

            # Atomic publication.  The old destination remains untouched until
            # this replace; the temporary file is removed on every earlier error.
            os.replace(temporary_path, destination_path)
            temporary_path = None
            _fsync_directory(parent)
        except BaseException:
            if output_fd >= 0:
                os.close(output_fd)
                output_fd = -1
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass
            raise
    finally:
        os.close(source_fd)

    mapped_receipt = [list(interval) for interval in _merge_intervals(
        (fragment['start'], fragment['end']) for fragment in fragments)]
    missing_receipt = [list(interval) for interval in _merge_intervals(
        (fragment['start'], fragment['end'])
        for fragment in fragments if fragment['filesz'] == 0)]
    blocked_receipt = [list(interval) for interval in blocked_union]

    if page_aligned_plan:
        # Flat alternating [virtual_page, sha256] keeps the worst-case receipt
        # small enough for the bounded tracemalloc requirement.
        page_evidence = []
        for atom in evidence_atoms:
            length = atom['end'] - atom['start']
            for page_index in range(length // PAGE_SIZE):
                virtual_start = atom['start'] + page_index * PAGE_SIZE
                source_page = atom['source_start'] + page_index * PAGE_SIZE
                page_evidence.append(virtual_start)
                page_evidence.append(source_page_digests[source_page])

        receipt = {
            'format': RELEASE_FORMAT,
            'version': RELEASE_VERSION,
            'machine': source_header['machine'],
            'page_size': PAGE_SIZE,
            'header_count': program_count,
            'mapped': mapped_receipt,
            'pages': page_evidence,
            'missing': missing_receipt,
            'blocked': blocked_receipt,
        }
    else:
        captured_evidence = [
            [atom['start'], atom['end'], atom['digest']]
            for atom in sorted(evidence_atoms, key=lambda item: item['start'])
        ]
        receipt = {
            'format': RELEASE_FORMAT,
            'version': RELEASE_VERSION,
            'machine': source_header['machine'],
            'page_size': 1,
            'header_count': program_count,
            'mapped': mapped_receipt,
            'captured': captured_evidence,
            'missing': missing_receipt,
            'blocked': blocked_receipt,
        }
    return receipt


def accept_release(candidate, receipt, *, read_at=None):
    """Verify a released candidate against a trusted JSON-serializable receipt.

    Returns ``True`` only when the candidate is a strict compliant ELF64 core,
    has the receipt's machine/mapping/capture coverage and contains exactly the
    attested bytes.  Equivalent layouts and sparse files are supported.
    """
    if read_at is not None and not callable(read_at):
        raise ValueError('read_at must be callable')

    credential = _coerce_receipt(receipt)
    machine, expected_mapped, evidence, expected_captured = _validate_receipt(credential)

    candidate_path = os.fspath(candidate)
    candidate_fd = os.open(candidate_path, os.O_RDONLY)
    try:
        candidate_size = os.fstat(candidate_fd).st_size
        if candidate_size > (1 << 32):
            raise InvalidCore('candidate logical size exceeds the 4 GiB limit')

        header_bytes = _read_exact(candidate_fd, ELF_HEADER_BYTES, 0, read_at)
        header = _parse_release_header(header_bytes, candidate_size)

        if header_bytes[7:16] != ZERO_IDENT_TAIL:
            raise InvalidCore('candidate ELF identification bytes after e_version must be zero')
        if header['entry'] != 0:
            raise InvalidCore('candidate e_entry must be zero')
        if header['flags'] != 0:
            raise InvalidCore('candidate e_flags must be zero')
        if (header['shoff'] != 0 or header['shentsize'] != 0 or
                header['shnum'] != 0 or header['shstrndx'] != 0):
            raise InvalidCore('candidate must not contain a section header table')
        if header['machine'] != machine:
            raise InvalidCore(
                'evidence mismatch: candidate machine %d does not match receipt machine %d'
                % (header['machine'], machine))

        table_bytes = _read_exact(
            candidate_fd, header['phnum'] * PROGRAM.size, header['phoff'], read_at)
        loads = _parse_release_loads(
            table_bytes, candidate_size, strict_candidate=True, check_overlap=False)

        table_interval = (header['phoff'], header['table_end'])
        payload_intervals = []
        for load in loads:
            if load.filesz:
                payload_interval = (load.offset, load.offset + load.filesz)
                if (_intervals_overlap(payload_interval, (0, ELF_HEADER_BYTES)) or
                        _intervals_overlap(payload_interval, table_interval)):
                    raise InvalidCore(
                        'candidate payload physically overlaps the ELF header or '
                        'program header table')
                payload_intervals.append(payload_interval)

        candidate_mapped = _merge_intervals(
            (load.vaddr, load.vaddr + load.memsz) for load in loads)
        if candidate_mapped != expected_mapped:
            raise InvalidCore(
                'evidence mismatch: virtual mapping coverage differs from receipt')

        captured_segments = [load for load in loads if load.filesz]
        candidate_captured = _merge_intervals(
            (load.vaddr, load.vaddr + load.filesz) for load in captured_segments)
        if candidate_captured != expected_captured:
            raise InvalidCore(
                'evidence mismatch: captured coverage differs from receipt')

        # A candidate accepted here must also be readable by the baseline
        # CoreImage, whose PT_LOAD mappings are non-overlapping.
        _ensure_loads_nonoverlapping(loads)

        _verify_candidate_bytes(candidate_fd, captured_segments, evidence, read_at)

        allowed_physical = [(0, ELF_HEADER_BYTES), table_interval]
        allowed_physical.extend(payload_intervals)
        _scan_candidate_extra_bytes(
            candidate_fd, candidate_size, allowed_physical, read_at)

        return True
    finally:
        os.close(candidate_fd)


# ---------------------------------------------------------------------------
# NT_FILE build attribution
# ---------------------------------------------------------------------------

PT_NOTE = 4
NT_FILE = 0x46494C45
NTFILE_OWNER = b'CORE\0'
NTFILE_MAX_RECORDS = 4096
NTFILE_MAX_DESC = 2 * 1024 * 1024
ATTRIB_MAX_CATALOG_ENTRIES = 64
ATTRIB_MAX_WITNESSES = 64
ATTRIB_MAX_BUILDS = 8
ATTRIB_MAX_SYMBOLS = 4096
ATTRIB_MAX_PCS = 8192
ATTRIB_MIN_EVIDENCE = 16
ATTRIB_PAYLOAD_LIMIT = 32 * 1024 * 1024
ATTRIB_READ_CHUNK = 64 * 1024

NOTE_HEADER = struct.Struct('<III')
NTFILE_HEAD = struct.Struct('<QQ')
NTFILE_RECORD = struct.Struct('<QQQ')


@dataclass(frozen=True)
class FileMapping:
    start: int
    end: int
    file_offset: int
    base: int
    instance: int
    path: bytes


def _parse_attribution_core(fd, length, read_at):
    """Parse ELF64 headers for attribution, keeping payloads separate from
    the header table and PT_NOTE file regions."""
    header = _read_exact(fd, ELF_HEADER_BYTES, 0, read_at)
    fields = HEADER.unpack(header)
    (ident, kind, machine, version, _, table, _, _,
     header_size, entry_size, count, *_) = fields
    if (ident[:7] != b'\x7fELF\x02\x01\x01' or kind != 4 or version != 1
            or machine not in (62, 183)):
        raise InvalidCore('expected a little-endian x86-64 or AArch64 ELF64 core')
    if header_size != HEADER.size or entry_size != PROGRAM.size or not 1 <= count <= MAX_HEADERS:
        raise InvalidCore('unsupported program header layout')
    table_end = table + count * entry_size
    if table < header_size or table_end > length:
        raise InvalidCore('program header table outside file')
    rows = _read_exact(fd, count * entry_size, table, read_at)

    segments = []
    note_regions = []
    for p_type, _flags, offset, addr, _paddr, saved, mapped, align in PROGRAM.iter_unpack(rows):
        if p_type == 1:
            if saved > mapped or addr + mapped > ADDRESS_SPACE or (saved and offset + saved > length):
                raise InvalidCore('PT_LOAD outside file or address space')
            if align > 1 and (align & (align - 1) or offset % align != addr % align):
                raise InvalidCore('invalid PT_LOAD alignment')
            if mapped:
                segments.append(Segment(addr, addr + saved, addr + mapped, offset))
        elif p_type == PT_NOTE:
            if offset + saved > length:
                raise InvalidCore('PT_NOTE outside file')
            if saved:
                note_regions.append((offset, offset + saved))

    segments.sort(key=lambda segment: segment.start)
    if any(right.start < left.end for left, right in zip(segments, segments[1:])):
        raise InvalidCore('overlapping PT_LOAD mappings')

    table_interval = (table, table_end)
    for segment in segments:
        if segment.captured_end <= segment.start:
            continue
        payload = (segment.offset,
                   segment.offset + (segment.captured_end - segment.start))
        if _intervals_overlap(payload, table_interval):
            raise InvalidCore('PT_LOAD payload overlaps the program header table')
        for region in note_regions:
            if _intervals_overlap(payload, region):
                raise InvalidCore('PT_LOAD payload overlaps a PT_NOTE region')
    return segments, note_regions


def _parse_nt_file(desc):
    """Interpret one CORE NT_FILE descriptor using its declared page size."""
    if len(desc) < NTFILE_HEAD.size or len(desc) > NTFILE_MAX_DESC:
        raise InvalidCore('NT_FILE descriptor has an invalid size')
    record_count, page_size = NTFILE_HEAD.unpack_from(desc, 0)
    if not 1 <= record_count <= NTFILE_MAX_RECORDS:
        raise InvalidCore('NT_FILE record count out of range')
    if page_size <= 0 or page_size & (page_size - 1):
        raise InvalidCore('NT_FILE page size must be a positive power of two')

    records_end = NTFILE_HEAD.size + record_count * NTFILE_RECORD.size
    if records_end > len(desc):
        raise InvalidCore('truncated NT_FILE record table')
    records = []
    position = NTFILE_HEAD.size
    for _ in range(record_count):
        start, end, file_offset = NTFILE_RECORD.unpack_from(desc, position)
        position += NTFILE_RECORD.size
        if not (0 <= start < end <= ADDRESS_SPACE):
            raise InvalidCore('NT_FILE mapping outside the address space')
        mask = page_size - 1
        if start & mask or end & mask or file_offset & mask:
            raise InvalidCore('NT_FILE mapping is not page aligned')
        if file_offset + (end - start) > ADDRESS_SPACE or start < file_offset:
            raise InvalidCore('NT_FILE mapping is not a linear load image')
        records.append((start, end, file_offset))

    paths_blob = desc[records_end:]
    paths = []
    cursor = 0
    while cursor < len(paths_blob):
        nul = paths_blob.find(b'\0', cursor)
        if nul < 0:
            raise InvalidCore('truncated NT_FILE path table')
        raw_path = paths_blob[cursor:nul]
        if not raw_path:
            raise InvalidCore('NT_FILE path table contains an empty path')
        paths.append(raw_path)
        cursor = nul + 1
    if len(paths) != record_count:
        raise InvalidCore('NT_FILE path table does not match the record count')

    for left, right in zip(sorted(records), sorted(records)[1:]):
        if right[0] < left[1]:
            raise InvalidCore('overlapping NT_FILE mappings')

    groups = {}
    instance_order = []
    mappings = []
    for (start, end, file_offset), raw_path in zip(records, paths):
        base = start - file_offset
        key = (raw_path, base)
        ident = groups.get(key)
        if ident is None:
            ident = len(instance_order)
            groups[key] = ident
            instance_order.append(key)
        mappings.append(FileMapping(start, end, file_offset, base, ident, raw_path))

    anchored = set()
    for mapping in mappings:
        if mapping.file_offset == 0:
            if mapping.instance in anchored:
                raise InvalidCore('duplicate NT_FILE zero-offset load anchor')
            if mapping.start != mapping.base:
                raise InvalidCore('NT_FILE zero-offset anchor must start at the load base')
            anchored.add(mapping.instance)
    if len(anchored) != len(instance_order):
        raise InvalidCore('NT_FILE load instance is missing a zero-offset anchor')

    mappings.sort(key=lambda mapping: mapping.start)
    return tuple(instance_order), tuple(mappings)


def _parse_core_notes(fd, note_regions, read_at):
    nt_file = None
    for region_start, region_end in note_regions:
        blob = _read_exact(fd, region_end - region_start, region_start, read_at)
        cursor = 0
        while cursor < len(blob):
            if len(blob) - cursor < NOTE_HEADER.size:
                raise InvalidCore('truncated PT_NOTE entry header')
            namesz, descsz, ntype = NOTE_HEADER.unpack_from(blob, cursor)
            cursor += NOTE_HEADER.size
            name_pad = (4 - namesz % 4) % 4
            desc_pad = (4 - descsz % 4) % 4
            entry_end = cursor + namesz + name_pad + descsz + desc_pad
            if entry_end > len(blob):
                raise InvalidCore('truncated PT_NOTE entry')
            name = blob[cursor:cursor + namesz]
            descriptor = blob[cursor + namesz + name_pad:
                              cursor + namesz + name_pad + descsz]
            cursor = entry_end
            # Unknown notes and NT_FILE notes owned by someone else are ignored.
            if ntype == NT_FILE and name == NTFILE_OWNER:
                if nt_file is not None:
                    raise InvalidCore('at most one CORE NT_FILE note is allowed')
                nt_file = _parse_nt_file(descriptor)
    return nt_file


def _validate_interval_list(items, limit, *, name, allow_empty=False):
    if not isinstance(items, (list, tuple)) or (not items and not allow_empty):
        raise ValueError('%s must be a non-empty list of intervals' % name)
    if len(items) > limit:
        raise ValueError('%s may contain at most %d intervals' % (name, limit))
    intervals = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError('each %s interval must be a (start, end) pair' % name)
        start, end = item
        if type(start) is not int or type(end) is not int:
            raise ValueError('%s interval endpoints must be integers' % name)
        if not (0 <= start < end <= ADDRESS_SPACE):
            raise ValueError('%s interval is outside the 64-bit address space' % name)
        intervals.append((start, end))
    intervals.sort()
    for left, right in zip(intervals, intervals[1:]):
        if right[0] < left[1]:
            raise ValueError('%s intervals must not overlap' % name)
    return intervals


def _validate_catalog(catalog):
    if not isinstance(catalog, dict) or len(catalog) > ATTRIB_MAX_CATALOG_ENTRIES:
        raise ValueError('catalog must contain at most %d path entries'
                         % ATTRIB_MAX_CATALOG_ENTRIES)
    validated = {}
    for raw_path, entry in catalog.items():
        if not isinstance(raw_path, bytes) or not raw_path:
            raise ValueError('catalog paths must be non-empty raw byte strings')
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError('catalog entry must be a (witnesses, builds) pair')
        witnesses, builds = entry
        witness_list = _validate_interval_list(
            witnesses, ATTRIB_MAX_WITNESSES, name='witness', allow_empty=True)

        if not isinstance(builds, (list, tuple)) or len(builds) > ATTRIB_MAX_BUILDS:
            raise ValueError('each catalog entry lists at most %d builds' % ATTRIB_MAX_BUILDS)
        build_list = []
        seen_ids = set()
        for build in builds:
            if not isinstance(build, (list, tuple)) or len(build) != 3:
                raise ValueError('each build must be a (id, path, symbols) triple')
            build_id, build_path, symbols = build
            if not isinstance(build_id, str) or not build_id:
                raise ValueError('build id must be a non-empty string')
            if build_id in seen_ids:
                raise ValueError('build id %r is not unique within its catalog entry' % build_id)
            seen_ids.add(build_id)
            try:
                build_path = os.fspath(build_path)
            except TypeError:
                raise ValueError('build path must be a filesystem path') from None
            if not isinstance(symbols, (list, tuple)) or len(symbols) > ATTRIB_MAX_SYMBOLS:
                raise ValueError('each build lists at most %d symbol ranges' % ATTRIB_MAX_SYMBOLS)
            symbol_list = []
            for symbol in symbols:
                if not isinstance(symbol, (list, tuple)) or len(symbol) != 3:
                    raise ValueError('each symbol must be a (start, end, name) triple')
                start, end, symbol_name = symbol
                if type(start) is not int or type(end) is not int:
                    raise ValueError('symbol bounds must be integers')
                if not (0 <= start < end <= ADDRESS_SPACE) or not isinstance(symbol_name, str):
                    raise ValueError('invalid symbol range')
                symbol_list.append((start, end, symbol_name))
            symbol_list.sort()
            for left, right in zip(symbol_list, symbol_list[1:]):
                if right[0] < left[1]:
                    raise ValueError('symbol ranges must not overlap')
            build_list.append((build_id, build_path, tuple(symbol_list)))
        validated[raw_path] = (witness_list, tuple(build_list))
    return validated


def _validate_pcs(pcs):
    try:
        pc_list = list(pcs)
    except TypeError:
        raise ValueError('pcs must be an iterable of 64-bit addresses') from None
    if len(pc_list) > ATTRIB_MAX_PCS:
        raise ValueError('at most %d addresses may be attributed at once' % ATTRIB_MAX_PCS)
    for address in pc_list:
        if type(address) is not int or not 0 <= address < ADDRESS_SPACE:
            raise ValueError('each pc must be an unsigned 64-bit integer')
    return pc_list


def _witness_pieces(ident, instance_mappings, witnesses, segments, segment_starts):
    """Physical core byte ranges that captured this instance's witnesses."""
    pieces = []
    ordered = sorted(instance_mappings, key=lambda mapping: mapping.file_offset)
    for witness_start, witness_end in witnesses:
        for mapping in ordered:
            map_end = mapping.file_offset + (mapping.end - mapping.start)
            file_lo = max(witness_start, mapping.file_offset)
            file_hi = min(witness_end, map_end)
            if file_lo >= file_hi:
                continue
            va_lo = mapping.start + (file_lo - mapping.file_offset)
            va_hi = mapping.start + (file_hi - mapping.file_offset)
            cursor = va_lo
            while cursor < va_hi:
                index = bisect.bisect_right(segment_starts, cursor) - 1
                if index < 0 or cursor < segments[index].start or cursor >= segments[index].end:
                    # Gap between PT_LOAD entries: no evidence here, but an
                    # adjacent later segment may still capture the remainder.
                    next_index = max(0, index + 1)
                    if next_index >= len(segments) or segments[next_index].start >= va_hi:
                        break
                    cursor = segments[next_index].start
                    continue
                segment = segments[index]
                captured_hi = min(va_hi, segment.captured_end)
                if cursor < captured_hi:
                    physical = segment.offset + (cursor - segment.start)
                    file_cursor = mapping.file_offset + (cursor - mapping.start)
                    pieces.append((physical, physical + (captured_hi - cursor),
                                   ident, file_cursor,
                                   file_cursor + (captured_hi - cursor)))
                    cursor = captured_hi
                else:
                    # Mapped but not captured in this segment; try the next one.
                    next_index = index + 1
                    if next_index >= len(segments) or segments[next_index].start >= va_hi:
                        break
                    cursor = segments[next_index].start
    return pieces


def attribute_frames(core, pcs, catalog, *, read_at=None, scratch=None):
    """Attribute instruction addresses to the loaded build and function.

    The build behind each NT_FILE load instance is confirmed by comparing the
    core's actually captured witness bytes against every offline candidate.
    Returns ``(status, id, name, displacement)`` per input pc, in order.
    """
    if read_at is not None and not callable(read_at):
        raise ValueError('read_at must be callable')
    if scratch is not None and (not isinstance(scratch, str) or not osp.isdir(scratch)):
        raise ValueError('scratch must be an existing directory')
    pc_list = _validate_pcs(pcs)
    catalog_table = _validate_catalog(catalog)

    core_fd = os.open(os.fspath(core), os.O_RDONLY)
    build_fds = {}
    try:
        length = os.fstat(core_fd).st_size
        segments, note_regions = _parse_attribution_core(core_fd, length, read_at)
        nt_file = _parse_core_notes(core_fd, note_regions, read_at)
        if nt_file is None:
            return [('unmapped', None, None, None) for _ in pc_list]
        _instance_keys, mappings = nt_file
        mapping_starts = tuple(mapping.start for mapping in mappings)
        segment_starts = tuple(segment.start for segment in segments)

        def mapping_for(address):
            index = bisect.bisect_right(mapping_starts, address) - 1
            if index < 0 or address >= mappings[index].end:
                return None
            return mappings[index]

        involved = {}
        pc_mappings = []
        for address in pc_list:
            mapping = mapping_for(address)
            pc_mappings.append(mapping)
            if mapping is not None and mapping.instance not in involved:
                involved[mapping.instance] = mapping

        # Plan every physical byte read needed for witness comparison.
        pieces = []
        evidence_bytes = {}
        candidates = {}
        for ident, anchor in involved.items():
            path = anchor.path
            base = anchor.base
            entry = catalog_table.get(path)
            if entry is None or not entry[1]:
                evidence_bytes[ident] = 0
                continue
            witnesses, builds = entry
            instance_mappings = [m for m in mappings if m.instance == ident]
            instance_pieces = _witness_pieces(
                ident, instance_mappings, witnesses,
                segments, segment_starts)
            evidence_bytes[ident] = sum(end - start for start, end, *_ in instance_pieces)
            pieces.extend(instance_pieces)

            build_entries = []
            witness_end = max((end for _, end in witnesses), default=0)
            for build_id, build_path, symbol_list in builds:
                build_fd = build_fds.get(build_path)
                if build_fd is None:
                    try:
                        build_fd = os.open(build_path, os.O_RDONLY)
                    except OSError as exc:
                        raise InvalidCore('cannot open candidate build %r: %s'
                                          % (build_path, exc)) from None
                    build_fds[build_path] = build_fd
                try:
                    build_size = os.fstat(build_fd).st_size
                except OSError as exc:
                    raise InvalidCore('cannot stat candidate build %r: %s'
                                      % (build_path, exc)) from None
                if build_size < witness_end:
                    raise InvalidCore(
                        'candidate build %r does not cover its claimed witness range'
                        % build_path)
                build_entries.append((build_id, build_path, symbol_list, build_fd))
            candidates[ident] = build_entries

        plan = _merge_intervals((start, end) for start, end, *_ in pieces)
        if sum(end - start for start, end in plan) > ATTRIB_PAYLOAD_LIMIT:
            raise InvalidCore('deduplicated witness payload exceeds 32 MiB')

        alive = {ident: set(range(len(candidates[ident])))
                 for ident in candidates}
        pieces.sort(key=lambda piece: piece[0])
        piece_cursor = 0
        for plan_start, plan_end in plan:
            position = plan_start
            while position < plan_end:
                chunk_end = min(plan_end, position + ATTRIB_READ_CHUNK)
                core_chunk = _read_exact(
                    core_fd, chunk_end - position, position, read_at)
                while (piece_cursor < len(pieces)
                       and pieces[piece_cursor][1] <= position):
                    piece_cursor += 1
                scan = piece_cursor
                while scan < len(pieces) and pieces[scan][0] < chunk_end:
                    phys0, phys1, ident, file0, file1 = pieces[scan]
                    overlap_lo = max(position, phys0)
                    overlap_hi = min(chunk_end, phys1)
                    if overlap_lo < overlap_hi:
                        core_slice = core_chunk[overlap_lo - position:
                                                overlap_hi - position]
                        build_lo = file0 + (overlap_lo - phys0)
                        length_here = overlap_hi - overlap_lo
                        for build_index in tuple(alive.get(ident, ())):
                            build_fd = candidates[ident][build_index][3]
                            try:
                                candidate_chunk = os.pread(
                                    build_fd, length_here, build_lo)
                            except OSError as exc:
                                raise InvalidCore('candidate build read failed: %s'
                                                  % exc) from None
                            if len(candidate_chunk) != length_here:
                                raise InvalidCore('short read from candidate build')
                            if candidate_chunk != core_slice:
                                alive[ident].discard(build_index)
                    scan += 1
                position = chunk_end

        decisions = {}
        for ident in involved:
            if ident not in candidates:
                decisions[ident] = ('unknown', None)
                continue
            if evidence_bytes[ident] < ATTRIB_MIN_EVIDENCE:
                decisions[ident] = ('unknown', None)
                continue
            matching = alive[ident]
            if not matching:
                decisions[ident] = ('conflict', None)
            elif len(matching) > 1:
                decisions[ident] = ('unknown', None)
            else:
                decisions[ident] = ('resolved', candidates[ident][next(iter(matching))])

        results = []
        for address, mapping in zip(pc_list, pc_mappings):
            if mapping is None:
                results.append(('unmapped', None, None, None))
                continue
            status, build = decisions[mapping.instance]
            if build is None:
                results.append((status, None, None, None))
                continue
            build_id, _build_path, symbol_list, _build_fd = build
            # Linear load: file position of a VA is VA minus the load base
            # (the virtual address where file offset zero was mapped).
            file_offset = address - mapping.base
            symbol_starts = [start for start, _end, _name in symbol_list]
            symbol_index = bisect.bisect_right(symbol_starts, file_offset) - 1
            if symbol_index >= 0 and symbol_list[symbol_index][1] > file_offset:
                start, _end, name = symbol_list[symbol_index]
                results.append(('resolved', build_id, name, file_offset - start))
            else:
                results.append(('no_symbol', build_id, None, None))
        return results
    finally:
        for build_fd in build_fds.values():
            os.close(build_fd)
        os.close(core_fd)
