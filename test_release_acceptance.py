"""End-to-end checks for prepare_release/accept_release redaction workflow."""
import hashlib
import json
import os
import struct
import tempfile
import tracemalloc
import unittest
from pathlib import Path

from core_image import (
    AddressUnavailable,
    CoreImage,
    InvalidCore,
    PAGE_SIZE,
    PROGRAM,
    accept_release,
    prepare_release,
)

MACHINE_AARCH64 = 183
VA_A = 0x1000_0000
VA_B = 0x0000_0008_0000_0000
SEG_C_VA = 0x3000_0000
SHARED_PHYS = 0x1000
SHARED_LEN = 64 * 1024
BLOCK_PAGE_OFFSET = 0x2000
BLOCKED = (VA_A + BLOCK_PAGE_OFFSET, VA_A + BLOCK_PAGE_OFFSET + PAGE_SIZE)
FORBIDDEN_PHYS = (SHARED_PHYS + BLOCK_PAGE_OFFSET,
                  SHARED_PHYS + BLOCK_PAGE_OFFSET + PAGE_SIZE)
SEG_C_PHYS = 0x20000
SEG_C_FILESZ = PAGE_SIZE
SEG_C_MEMSZ = 3 * PAGE_SIZE
SOURCE_SIZE = 0x21000


def shared_byte(offset):
    value = (offset * 7 + 3) & 0xFF
    if offset == 0x100:
        return 0
    return value


def build_source(path):
    data = bytearray(SOURCE_SIZE)
    data[:16] = b'\x7fELF\x02\x01\x01' + bytes(9)
    struct.pack_into('<HHI', data, 16, 4, MACHINE_AARCH64, 1)
    struct.pack_into('<Q', data, 32, 64)
    struct.pack_into('<HHH', data, 52, 64, PROGRAM.size, 3)

    rows = [
        # Third mapping has one captured page and two omitted mapped pages.
        (1, 6, SEG_C_PHYS, SEG_C_VA, 0, SEG_C_FILESZ, SEG_C_MEMSZ, PAGE_SIZE),
        # Two far-separated virtual addresses alias the same physical bytes.
        (1, 6, SHARED_PHYS, VA_A, 0, SHARED_LEN, SHARED_LEN, PAGE_SIZE),
        (1, 6, SHARED_PHYS, VA_B, 0, SHARED_LEN, SHARED_LEN, PAGE_SIZE),
    ]
    for index, row in enumerate(rows):
        data[64 + index * PROGRAM.size:64 + (index + 1) * PROGRAM.size] = PROGRAM.pack(*row)

    for offset in range(SHARED_LEN):
        data[SHARED_PHYS + offset] = shared_byte(offset)
    for offset in range(SEG_C_FILESZ):
        data[SEG_C_PHYS + offset] = (offset * 13 + 5) & 0xFF
    Path(path).write_bytes(data)
    return bytes(data)


class CountingReadAt:
    def __init__(self):
        self.calls = []
        self.requested_bytes = 0

    def __call__(self, fd, size, offset):
        data = os.pread(fd, size, offset)
        self.calls.append((size, offset, len(data)))
        self.requested_bytes += size
        return data

    def overlaps(self, start, end):
        return any(offset < end and offset + size > start
                   for size, offset, _ in self.calls)

    def outside_request_bytes(self, allowed):
        total = 0
        for size, offset, _ in self.calls:
            end = offset + size
            for left, right in allowed:
                if offset < right and end > left:
                    # Intersection is already allowed; subtract it below.
                    pass
            pieces = [(offset, end)]
            for allowed_start, allowed_end in allowed:
                next_pieces = []
                for start, stop in pieces:
                    if stop <= allowed_start or start >= allowed_end:
                        next_pieces.append((start, stop))
                    else:
                        if start < allowed_start:
                            next_pieces.append((start, allowed_start))
                        if stop > allowed_end:
                            next_pieces.append((allowed_end, stop))
                pieces = next_pieces
            total += sum(stop - start for start, stop in pieces)
        return total

    def page_request_counts(self, physical_pages):
        counts = {page: 0 for page in physical_pages}
        for size, offset, _ in self.calls:
            if size == PAGE_SIZE and offset in counts:
                counts[offset] += 1
        return counts


def write_elf_header(fd, machine, phoff, phnum):
    header = bytearray(64)
    header[:16] = b'\x7fELF\x02\x01\x01' + bytes(9)
    struct.pack_into('<HHI', header, 16, 4, machine, 1)
    struct.pack_into('<Q', header, 32, phoff)
    struct.pack_into('<HHHHHH', header, 52, 64, PROGRAM.size, phnum, 0, 0, 0)
    _pwrite_all(fd, bytes(header), 0)


def _pwrite_all(fd, data, offset):
    view = memoryview(data)
    while view:
        written = os.pwrite(fd, view, offset)
        view = view[written:]
        offset += written


def build_sparse_equivalent(path, released_path, receipt, *, extra_byte=None,
                           bad_payload_byte=None, uncapture_va=None):
    """Build a reordered, page-split sparse equivalent from the receipt."""
    phoff = 0x1000
    payload_off = 0x20000
    page_store = {}
    page_order = []
    virtual_physical = {}
    rows = []

    with CoreImage(released_path) as image:
        page_entries = receipt.get('pages')
        if page_entries is not None:
            evidence_pages = [
                (page_entries[index], page_entries[index + 1])
                for index in range(0, len(page_entries), 2)
            ]
        else:
            evidence_pages = [
                (start, digest) for start, _end, digest in receipt['captured']
            ]
        for virtual, _expected_digest in evidence_pages:
            page = image.read(virtual, PAGE_SIZE)
            assert len(page) == PAGE_SIZE
            digest = hashlib.sha256(page).digest()
            if digest not in page_store:
                page_store[digest] = payload_off + len(page_store) * PAGE_SIZE
                page_order.append((page_store[digest], page))
            physical = page_store[digest]
            virtual_physical[virtual] = physical
            rows.append(PROGRAM.pack(
                1, 0, physical, virtual, 0, PAGE_SIZE, PAGE_SIZE, PAGE_SIZE))

        for start, end in receipt['missing']:
            rows.append(PROGRAM.pack(
                1, 0, 0, start, 0, 0, end - start, PAGE_SIZE))

    # Deliberately reverse header order; acceptance must normalize layout.
    rows.reverse()
    table = b''.join(rows)
    phnum = len(rows)
    payload_end = payload_off + len(page_store) * PAGE_SIZE
    padding_start = payload_end
    file_size = payload_end + (1 << 30)

    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, file_size)
        write_elf_header(fd, receipt['machine'], phoff, phnum)
        _pwrite_all(fd, table, phoff)
        for physical, page in page_order:
            _pwrite_all(fd, page, physical)

        if bad_payload_byte is not None:
            physical, index, value = bad_payload_byte
            os.pwrite(fd, bytes([value]), physical + index)

        if extra_byte is not None:
            offset, value = extra_byte
            assert padding_start <= offset < file_size
            os.pwrite(fd, bytes([value]), offset)

        os.fsync(fd)
    finally:
        os.close(fd)

    if uncapture_va is not None:
        fd = os.open(path, os.O_RDWR)
        try:
            table = os.pread(fd, phnum * PROGRAM.size, phoff)
            for index, row in enumerate(PROGRAM.iter_unpack(table)):
                if row[3] == uncapture_va:  # p_vaddr
                    os.pwrite(fd, struct.pack('<Q', 0),
                              phoff + index * PROGRAM.size + 32)  # p_filesz
                    break
            else:
                raise AssertionError('uncapture target VA not found')
        finally:
            os.close(fd)

    return {
        'path': path,
        'phoff': phoff,
        'phnum': phnum,
        'table_end': phoff + phnum * PROGRAM.size,
        'payload_pages': set(page_store.values()),
        'virtual_physical': virtual_physical,
        'payload_end': payload_end,
        'padding_start': padding_start,
    }


class ReleaseWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.tmp / 'aarch64.core'
        self.source_bytes = build_source(self.source)
        self.released = self.tmp / 'release.core'

    def test_full_redaction_equivalence_sparse_and_mutations(self):
        counter = CountingReadAt()
        before_hash = hashlib.sha256(self.source_bytes).hexdigest()
        receipt = prepare_release(
            self.source, self.released, [BLOCKED], read_at=counter)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), before_hash)

        # The forbidden physical page was never requested, even for hashing.
        self.assertFalse(counter.overlaps(*FORBIDDEN_PHYS))
        payload_read_bytes = sum(
            size for size, offset, _ in counter.calls
            if offset >= SHARED_PHYS and offset < SEG_C_PHYS + SEG_C_FILESZ)
        self.assertEqual(payload_read_bytes,
                         (SHARED_LEN - PAGE_SIZE) + SEG_C_FILESZ)
        json.dumps(receipt, allow_nan=False)

        # Ordinary CoreImage semantics after global physical dedup masking.
        with CoreImage(self.released) as image:
            self.assertEqual(image.read(VA_A, BLOCK_PAGE_OFFSET),
                             self.source_bytes[SHARED_PHYS:SHARED_PHYS + BLOCK_PAGE_OFFSET])
            self.assertEqual(image.read(VA_B, BLOCK_PAGE_OFFSET),
                             self.source_bytes[SHARED_PHYS:SHARED_PHYS + BLOCK_PAGE_OFFSET])
            after_block = image.read(VA_A + BLOCK_PAGE_OFFSET + PAGE_SIZE, PAGE_SIZE)
            self.assertEqual(after_block,
                             self.source_bytes[FORBIDDEN_PHYS[1]:FORBIDDEN_PHYS[1] + PAGE_SIZE])
            self.assertEqual(
                image.read(VA_B + BLOCK_PAGE_OFFSET + PAGE_SIZE, PAGE_SIZE), after_block)
            self.assertEqual(
                image.read(SEG_C_VA, 16),
                bytes((i * 13 + 5) & 0xFF for i in range(16)))

            for address in (VA_A + BLOCK_PAGE_OFFSET, VA_B + BLOCK_PAGE_OFFSET):
                with self.subTest(address=hex(address)), self.assertRaises(AddressUnavailable) as fail:
                    image.read(address, 1)
                self.assertEqual((fail.exception.address, fail.exception.reason),
                                 (address, 'not captured'))
            with self.assertRaises(AddressUnavailable) as fail:
                image.read(SEG_C_VA + SEG_C_FILESZ, 1)
            self.assertEqual(fail.exception.reason, 'not captured')
            with self.assertRaises(AddressUnavailable) as fail:
                image.read(0x1234, 1)
            self.assertEqual((fail.exception.address, fail.exception.reason),
                             (0x1234, 'unmapped'))

        # The delivered artifact itself is accepted with the original receipt.
        direct_counter = CountingReadAt()
        self.assertTrue(accept_release(self.released, receipt, read_at=direct_counter))

        # A reordered/page-split sparse equivalent is accepted by the same receipt.
        sparse_path = self.tmp / 'equivalent.sparse.core'
        layout = build_sparse_equivalent(sparse_path, self.released, receipt)
        accept_counter = CountingReadAt()
        self.assertTrue(accept_release(
            sparse_path, json.loads(json.dumps(receipt)), read_at=accept_counter))

        allowed_physical = [
            (0, 64),
            (layout['phoff'], layout['table_end']),
        ] + [(page, page + PAGE_SIZE) for page in layout['payload_pages']]
        other_requested = accept_counter.outside_request_bytes(allowed_physical)
        self.assertLessEqual(other_requested, 2 * 1024 * 1024)
        page_counts = accept_counter.page_request_counts(layout['payload_pages'])
        self.assertTrue(page_counts)
        self.assertLessEqual(max(page_counts.values()), 2)

        # Filesystem-reported extra data also stays under the 2 MiB candidate cap.
        fd = os.open(sparse_path, os.O_RDONLY)
        try:
            reported_extra = 0
            from core_image import _data_extents, _subtract_intervals, _merge_intervals
            merged_allowed = _merge_intervals(allowed_physical)
            for start, end in _data_extents(fd, os.fstat(fd).st_size):
                reported_extra += sum(
                    stop - start_ for start_, stop in
                    _subtract_intervals([(start, end)], merged_allowed))
            self.assertLessEqual(reported_extra, 2 * 1024 * 1024)
        finally:
            os.close(fd)

        # The sparse candidate has identical ordinary reads.
        with CoreImage(sparse_path) as image:
            self.assertEqual(image.read(VA_A, BLOCK_PAGE_OFFSET),
                             self.source_bytes[SHARED_PHYS:SHARED_PHYS + BLOCK_PAGE_OFFSET])
            with self.assertRaises(AddressUnavailable) as fail:
                image.read(VA_A + BLOCK_PAGE_OFFSET, 1)
            self.assertEqual(fail.exception.reason, 'not captured')

        # One nonzero byte in the 1 GiB padding is visible to sparse audit and
        # rejected even though ordinary CoreImage reads are unchanged.
        extra_path = self.tmp / 'extra-byte.sparse.core'
        extra_offset = layout['payload_end'] + 0x12345
        extra_layout = build_sparse_equivalent(
            extra_path, self.released, receipt,
            extra_byte=(extra_offset, 0x01))
        with CoreImage(extra_path) as image:
            self.assertEqual(image.read(VA_A, 16),
                             self.source_bytes[SHARED_PHYS:SHARED_PHYS + 16])
        with self.assertRaisesRegex(InvalidCore, 'extra bytes'):
            accept_release(extra_path, receipt)

        # Replacing one allowed actual byte is an evidence mismatch.
        bad_path = self.tmp / 'bad-byte.sparse.core'
        clean_layout = build_sparse_equivalent(bad_path, self.released, receipt)
        bad_phys = clean_layout['virtual_physical'][VA_A]
        original = self.source_bytes[SHARED_PHYS + 0x123]
        build_sparse_equivalent(
            bad_path, self.released, receipt,
            bad_payload_byte=(bad_phys, 0x123, original ^ 0xFF))
        with self.assertRaisesRegex(InvalidCore, 'evidence mismatch'):
            accept_release(bad_path, receipt)

        # Changing an allowed zero-containing page to uncaptured is rejected.
        uncapture_path = self.tmp / 'uncaptured-zero.sparse.core'
        build_sparse_equivalent(
            uncapture_path, self.released, receipt, uncapture_va=VA_A)
        with CoreImage(uncapture_path) as image:
            with self.assertRaises(AddressUnavailable) as fail:
                image.read(VA_A + 0x100, 1)
            self.assertEqual(fail.exception.reason, 'not captured')
            # The aliased copy at VA_B still contains the original zero.
            self.assertEqual(image.read(VA_B + 0x100, 1), b'\0')
        with self.assertRaisesRegex(InvalidCore, 'evidence mismatch'):
            accept_release(uncapture_path, receipt)

    def test_all_payload_blocked_is_a_valid_all_missing_core(self):
        output = self.tmp / 'all-blocked.core'
        receipt = prepare_release(self.source, output, [(0, 1 << 64)])
        self.assertEqual(receipt['pages'], [])
        self.assertTrue(accept_release(output, receipt))
        with CoreImage(output) as image:
            for address in (VA_A, VA_B, SEG_C_VA):
                with self.subTest(address=hex(address)), self.assertRaises(AddressUnavailable) as fail:
                    image.read(address, 1)
                self.assertEqual(fail.exception.reason, 'not captured')
            with self.assertRaises(AddressUnavailable) as fail:
                image.read(0x1234, 1)
            self.assertEqual(fail.exception.reason, 'unmapped')

    def test_destination_cannot_replace_immutable_source(self):
        before = hashlib.sha256(self.source.read_bytes()).hexdigest()
        with self.assertRaises(ValueError):
            prepare_release(self.source, self.source, [BLOCKED])
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), before)
        self.assertEqual([p.name for p in self.tmp.iterdir()
                          if p.name.startswith('.core-release-')], [])

    def test_failure_preserves_existing_destination_and_no_temp(self):
        destination = self.tmp / 'existing.core'
        destination.write_bytes(b'keep-existing-target')
        with self.assertRaises(ValueError):
            prepare_release(self.source, destination, [(0x1000, 0x1001)])
        self.assertEqual(destination.read_bytes(), b'keep-existing-target')
        self.assertEqual([p.name for p in self.tmp.iterdir()
                          if p.name.startswith('.core-release-')], [])

        overlap_source = self.tmp / 'overlap.core'
        data = bytearray(self.source_bytes)
        # Point the first AArch64 alias row's payload at the ELF header/table.
        struct.pack_into('<Q', data, 64 + 1 * PROGRAM.size + 8, 0)  # p_offset
        overlap_source.write_bytes(data)
        with self.assertRaises(InvalidCore):
            prepare_release(overlap_source, destination, [BLOCKED])
        self.assertEqual(destination.read_bytes(), b'keep-existing-target')
        self.assertEqual([p.name for p in self.tmp.iterdir()
                          if p.name.startswith('.core-release-')], [])

    def test_prepare_and_accept_keep_python_peak_under_12_mib(self):
        source = self.tmp / 'memory.core'
        build_source(source)
        output = self.tmp / 'memory-release.core'
        tracemalloc.start(25)
        try:
            receipt = prepare_release(source, output, [BLOCKED])
            current, peak = tracemalloc.get_traced_memory()
            prepare_peak = peak
        finally:
            tracemalloc.stop()
        self.assertLess(prepare_peak, 12 * 1024 * 1024, prepare_peak)

        tracemalloc.start(25)
        try:
            accepted = accept_release(output, receipt)
            _, peak = tracemalloc.get_traced_memory()
            accept_peak = peak
        finally:
            tracemalloc.stop()
        self.assertTrue(accepted)
        self.assertLess(accept_peak, 12 * 1024 * 1024, accept_peak)


if __name__ == '__main__':
    unittest.main(verbosity=2)
