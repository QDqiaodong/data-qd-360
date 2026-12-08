"""Map captured virtual addresses to bytes in a Linux ELF64 core file.

``CoreImage`` reads an immutable core. ``CaptureStore`` layers page-sized
supplemental captures on top of such a core inside a bounded working
directory, with crash-safe revisions (generations) and named pinned views.
"""
import bisect
from dataclasses import dataclass
import fcntl
import json
import os
from os import path as osp
import re
import stat
import struct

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
