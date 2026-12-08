"""Acceptance tests for NT_FILE build attribution via ``attribute_frames``."""
import os
from pathlib import Path
import struct
import tempfile
import tracemalloc
import unittest

from core_image import (
    AddressUnavailable,
    CoreImage,
    InvalidCore,
    PAGE_SIZE,
    PROGRAM,
    attribute_frames,
)

INSTALL_PATH = b'/opt/app/binary'
BUILD_SIZE = 64 * 1024
BASE_A = 0x50000000
BASE_B = 0x60000000
BASE_C = 0x70000000
BASE_D = 0x80000000

# Non-overlapping witness ranges; one crosses an adjacent PT_LOAD boundary
# and two of them contain genuine zero bytes.
WITNESSES = [
    (0x0000, 0x0040),
    (0x0100, 0x0140),
    (0x1000, 0x1040),
    (0x2000, 0x2040),
    (0x2ff0, 0x3010),
    (0x4000, 0x4040),
]

SYMBOLS = [
    (0x1000, 0x2000, 'func_a'),
    (0x2000, 0x2800, 'func_b'),   # adjacent boundary with func_a
    (0x4000, 0x5000, 'func_c'),
    (0x5000, 0x6000, 'func_d'),
]


def build_variant(path, variant):
    data = bytearray(BUILD_SIZE)
    for i in range(BUILD_SIZE):
        data[i] = (i * 7 + 3) & 0xFF
    data[0x100] = 0       # real zero inside a witness
    data[0x3002] = 0      # real zero inside the cross-segment witness
    if variant == 2:
        for i in range(0x4000, 0x5000):
            data[i] = ((i * 7 + 3) ^ 0xA5) & 0xFF
    Path(path).write_bytes(data)
    return bytes(data)


def pad4(value):
    return (4 - value % 4) % 4


def make_note(records, page_size=PAGE_SIZE, owner=b'CORE', n_type=0x46494C45,
              *, paths=None, bad_final_nul=False):
    desc = struct.pack('<QQ', len(records), page_size)
    for start, end, foff in records:
        desc += struct.pack('<QQQ', start, end, foff)
    if paths is None:
        paths = [INSTALL_PATH for _ in records]
    path_blob = b''
    for raw_path in paths:
        path_blob += raw_path + b'\0'
    if bad_final_nul:
        path_blob = path_blob[:-1] + b'X'
    desc += path_blob
    name = owner + b'\0'
    header = struct.pack('<III', len(name), len(desc), n_type)
    entry = header + name + b'\0' * pad4(len(name)) + desc + b'\0' * pad4(len(desc))
    return entry


class CountingReadAt:
    def __init__(self):
        self.calls = []

    def __call__(self, fd, size, offset):
        data = os.pread(fd, size, offset)
        self.calls.append((offset, offset + size))
        return data

    def bytes_requested_twice(self):
        ordered = sorted(self.calls)
        for left, right in zip(ordered, ordered[1:]):
            if right[0] < left[1]:
                return True
        return False


def build_core(path, loads, nt_records, *, note_blob=None, machine=62):
    """Assemble an ELF64 core with separated PT_NOTE and PT_LOAD regions.

    ``loads`` entries may also carry an explicit physical placement as a
    sixth element so multiple mappings can alias one payload.
    """
    phnum = len(loads) + 1
    table_off = 64
    note_off = (table_off + phnum * PROGRAM.size + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)
    if note_blob is None:
        note_blob = make_note(nt_records)
    payload_cursor = (note_off + len(note_blob) + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)

    rows = [struct.pack('<IIQQQQQQ', 4, 0, note_off, 0, 0, len(note_blob),
                        len(note_blob), 4)]
    placements = []
    for load in loads:
        va, foff, filesz, memsz, content = load[:5]
        if len(load) >= 6:
            placement = load[5]
        else:
            placement = payload_cursor
            payload_cursor = (payload_cursor + filesz + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)
        rows.append(struct.pack('<IIQQQQQQ', 1, 5, placement, va, 0,
                                filesz, memsz, PAGE_SIZE))
        placements.append((placement, content))
    payload_cursor = max(payload_cursor,
                         max((placement + len(content)
                              for placement, content in placements),
                             default=payload_cursor))
    payload_cursor = (payload_cursor + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)

    data = bytearray(payload_cursor)
    data[:16] = b'\x7fELF\x02\x01\x01' + bytes(9)
    struct.pack_into('<HHI', data, 16, 4, machine, 1)
    struct.pack_into('<Q', data, 32, table_off)
    struct.pack_into('<HHHHHH', data, 52, 64, PROGRAM.size, phnum, 0, 0, 0)
    for index, row in enumerate(rows):
        data[table_off + index * PROGRAM.size:
             table_off + (index + 1) * PROGRAM.size] = row
    data[note_off:note_off + len(note_blob)] = note_blob
    for placement, content in placements:
        data[placement:placement + len(content)] = content
    Path(path).write_bytes(data)
    return bytes(data), note_off, len(note_blob)


def standard_layout(v1):
    """Three instances; A spans adjacent PT_LOADs with an uncaptured page."""
    loads = [
        # Instance A, base BASE_A
        (BASE_A + 0x0000, 0x0000, 0x3000, 0x3000, v1[0x0000:0x3000]),
        (BASE_A + 0x3000, 0x3000, 0x2000, 0x3000, v1[0x3000:0x5000]),
        (BASE_A + 0x6000, 0x6000, 0x1000, 0x1000, v1[0x6000:0x7000]),
        # Instance B, base BASE_B
        (BASE_B + 0x0000, 0x0000, 0x2000, 0x2000, v1[0x0000:0x2000]),
        (BASE_B + 0x4000, 0x4000, 0x1000, 0x1000, v1[0x4000:0x5000]),
        # Instance C: only eight witness bytes are actually captured.
        (BASE_C + 0x0000, 0x0000, 0x8, 0x1000, v1[0x0000:0x8]),
    ]
    records = [
        (BASE_A + 0x0000, BASE_A + 0x3000, 0x0000),
        (BASE_A + 0x3000, BASE_A + 0x6000, 0x3000),
        (BASE_A + 0x6000, BASE_A + 0x7000, 0x6000),
        (BASE_B + 0x0000, BASE_B + 0x2000, 0x0000),
        (BASE_B + 0x4000, BASE_B + 0x5000, 0x4000),
        (BASE_C + 0x0000, BASE_C + 0x1000, 0x0000),
    ]
    return loads, records


class AttributeFramesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.v1_path = self.tmp / 'build-v1.bin'
        self.v2_path = self.tmp / 'build-v2.bin'
        self.v1 = build_variant(self.v1_path, 1)
        self.v2 = build_variant(self.v2_path, 2)
        self.core_path = self.tmp / 'crash.core'
        self.catalog = {
            INSTALL_PATH: (
                list(WITNESSES),
                [('v1', self.v1_path, list(SYMBOLS)),
                 ('v2', self.v2_path, list(SYMBOLS))],
            ),
        }
        loads, records = standard_layout(self.v1)
        self.core_bytes, self.note_off, self.note_len = build_core(
            self.core_path, loads, records)
        self.records = records

    def attribute(self, pcs, **kwargs):
        return attribute_frames(self.core_path, pcs, self.catalog, **kwargs)

    def test_full_attribution_flow_and_input_order(self):
        pcs = [
            BASE_A + 0x1010,   # func_a + 0x10
            BASE_A + 0x2005,   # func_b + 5, adjacent boundary
            BASE_A + 0x27ff,   # last byte of func_b
            BASE_A + 0x4000,   # func_c entry
            BASE_A + 0x5500,   # mapped page whose payload is not captured
            BASE_A + 0x6008,   # no symbol there
            BASE_B + 0x4010,   # func_c + 0x10
            BASE_B + 0x1010,   # func_a + 0x10
            BASE_C + 0x0,      # insufficient evidence
            0xDEAD0000,        # no file mapping at all
        ]
        results = self.attribute(pcs)
        self.assertEqual(results, [
            ('resolved', 'v1', 'func_a', 0x10),
            ('resolved', 'v1', 'func_b', 0x05),
            ('resolved', 'v1', 'func_b', 0x7ff),
            ('resolved', 'v1', 'func_c', 0x0),
            ('resolved', 'v1', 'func_d', 0x500),
            ('no_symbol', 'v1', None, None),
            ('resolved', 'v1', 'func_c', 0x10),
            ('resolved', 'v1', 'func_a', 0x10),
            ('unknown', None, None, None),
            ('unmapped', None, None, None),
        ])

    def test_core_image_still_reports_not_captured_for_omitted_pages(self):
        with CoreImage(self.core_path) as image:
            blob = image.read(BASE_A + 0x2ff0, 0x20)
            self.assertEqual(blob, self.v1[0x2ff0:0x3010])
            self.assertEqual(blob[0x12], 0)  # real zero byte preserved
            with self.assertRaises(AddressUnavailable) as fail:
                image.read(BASE_A + 0x5500, 1)
            self.assertEqual(fail.exception.reason, 'not captured')
            with self.assertRaises(AddressUnavailable) as fail:
                image.read(0xDEAD0000, 1)
            self.assertEqual(fail.exception.reason, 'unmapped')

    def test_changing_only_a_later_captured_value_selects_v2(self):
        # Rebuild instance A with the v2 back region only; front bytes stay v1.
        loads, _ = standard_layout(self.v1)
        loads[1] = (BASE_A + 0x3000, 0x3000, 0x2000, 0x3000,
                    self.v2[0x3000:0x5000])
        v2_core = self.tmp / 'crash-v2.core'
        build_core(v2_core, loads, self.records)
        results = attribute_frames(v2_core,
                                   [BASE_A + 0x4010, BASE_B + 0x4010],
                                   self.catalog)
        self.assertEqual(results[0], ('resolved', 'v2', 'func_c', 0x10))
        self.assertEqual(results[1], ('resolved', 'v1', 'func_c', 0x10))

    def test_neither_build_matching_is_a_conflict(self):
        data = bytearray(self.core_bytes)
        # Corrupt one captured back witness byte inside instance A's second
        # PT_LOAD payload (header index 2: index 0 is the PT_NOTE).
        table = 64
        a2_offset_field = table + 2 * PROGRAM.size + 8
        payload = struct.unpack_from('<Q', data, a2_offset_field)[0]
        # Witness 0x4000..0x4040 sits at local offset 0x1000 of this PT_LOAD.
        data[payload + 0x1010] ^= 0x5C
        conflict_core = self.tmp / 'crash-conflict.core'
        conflict_core.write_bytes(data)
        results = attribute_frames(conflict_core,
                                   [BASE_A + 0x4010, BASE_B + 0x4010, BASE_C],
                                   self.catalog)
        self.assertEqual(results[0], ('conflict', None, None, None))
        self.assertEqual(results[1], ('resolved', 'v1', 'func_c', 0x10))
        self.assertEqual(results[2], ('unknown', None, None, None))

    def test_unknown_and_other_owner_notes_are_ignored(self):
        loads, records = standard_layout(self.v1)
        unknown = make_note(records, n_type=0x47474747)
        other_owner = make_note(records, owner=b'USER')
        path = self.tmp / 'unknown-note.core'
        build_core(path, loads, records, note_blob=unknown + other_owner)
        self.assertEqual(
            attribute_frames(path, [BASE_A + 0x1000], self.catalog),
            [('unmapped', None, None, None)])

    def test_missing_nt_file_maps_everything_unmapped(self):
        # A core whose only note is not NT_FILE.
        loads, _ = standard_layout(self.v1)
        note = make_note([(BASE_A, BASE_A + 1, 0)], n_type=1)
        path = self.tmp / 'no-ntfile.core'
        build_core(path, loads, [], note_blob=note)
        results = attribute_frames(
            path, [BASE_A + 0x1000, BASE_B + 0x10, BASE_C], self.catalog)
        self.assertEqual(results, [('unmapped', None, None, None)] * 3)

    def test_truncated_path_table_and_bad_nul_are_rejected(self):
        truncated = self.tmp / 'truncated.core'
        # Cut the file in the middle of the NT_FILE path table.
        path_pos = self.note_off
        truncated.write_bytes(self.core_bytes[:path_pos + 16])
        with self.assertRaises(InvalidCore):
            attribute_frames(truncated, [BASE_A + 0x1000], self.catalog)

        loads, records = standard_layout(self.v1)
        bad_nul = self.tmp / 'bad-nul.core'
        build_core(bad_nul, loads, records,
                   note_blob=make_note(records, bad_final_nul=True))
        with self.assertRaisesRegex(InvalidCore, 'truncated NT_FILE path table'):
            attribute_frames(bad_nul, [BASE_A + 0x1000], self.catalog)

    def test_overlapping_nt_file_mappings_are_rejected(self):
        loads, records = standard_layout(self.v1)
        records.append((BASE_A + 0x1000, BASE_A + 0x2000, 0x1000))
        path = self.tmp / 'overlap.core'
        build_core(path, loads, records)
        with self.assertRaisesRegex(InvalidCore, 'overlapping NT_FILE'):
            attribute_frames(path, [BASE_A + 0x1000], self.catalog)

    def test_truncated_record_table_and_duplicate_nt_file_are_rejected(self):
        # A zero-record NT_FILE cannot carry a load instance and is invalid.
        empty_note = make_note([])
        loads, _ = standard_layout(self.v1)
        empty_core = self.tmp / 'empty-ntfile.core'
        build_core(empty_core, loads, [], note_blob=empty_note)
        with self.assertRaisesRegex(InvalidCore, 'record count'):
            attribute_frames(empty_core, [BASE_A + 0x1000], self.catalog)

        # Two CORE NT_FILE notes in one PT_NOTE segment.
        loads, records = standard_layout(self.v1)
        double_note = make_note(records) + make_note(records)
        double_core = self.tmp / 'double-ntfile.core'
        build_core(double_core, loads, records, note_blob=double_note)
        with self.assertRaisesRegex(InvalidCore, 'at most one CORE NT_FILE'):
            attribute_frames(double_core, [BASE_A + 0x1000], self.catalog)

    def test_declared_page_size_is_honored(self):
        # 8 KiB page size with a single page-aligned mapping.
        big_page = 8192
        loads = [(BASE_D, 0, big_page, big_page, self.v1[:big_page])]
        records = [(BASE_D, BASE_D + big_page, 0)]
        path = self.tmp / 'big-page.core'
        build_core(path, loads, records,
                   note_blob=make_note(records, page_size=big_page))
        catalog = {INSTALL_PATH: ([(0x0000, 0x0040), (0x1000, 0x1040)],
                                  [('v1', self.v1_path, list(SYMBOLS))])}
        results = attribute_frames(path, [BASE_D + 0x1010], catalog)
        self.assertEqual(results[0], ('resolved', 'v1', 'func_a', 0x10))

        bad_note = make_note([(BASE_D + 1, BASE_D + big_page, 1)],
                             page_size=big_page)
        bad_core = self.tmp / 'bad-page.core'
        build_core(bad_core, loads, [], note_blob=bad_note)
        with self.assertRaisesRegex(InvalidCore, 'page aligned'):
            attribute_frames(bad_core, [BASE_D], self.catalog)

    def test_witness_payload_over_32_mib_is_rejected(self):
        # Witnesses spanning more than 32 MiB of distinct physical payload.
        giant = 33 * 1024 * 1024
        giant_build = self.tmp / 'giant.bin'
        with open(giant_build, 'wb') as handle:
            handle.seek(giant - 1)
            handle.write(b'\x01')
        giant_va = 0x90000000
        loads = [(giant_va, 0, giant, giant, b'')]
        records = [(giant_va, giant_va + giant, 0)]
        giant_core = self.tmp / 'giant.core'
        # Sparse PT_LOAD payload: only the final page is physically captured.
        build_core(giant_core,
                   [(giant_va, 0, PAGE_SIZE, giant, b'\x00' * PAGE_SIZE)],
                   records)
        catalog = {INSTALL_PATH: (
            [(giant - PAGE_SIZE, giant)],
            [('v1', giant_build, [])])}
        # Only one page is actually captured: evidence stays under the
        # 16-byte threshold, so the instance stays unknown.
        results = attribute_frames(giant_core, [giant_va], catalog)
        self.assertEqual(results[0], ('unknown', None, None, None))

        wide = self.tmp / 'wide.core'
        payload = bytes((i * 7) & 0xFF for i in range(giant))
        build_core(wide, [(giant_va, 0, giant, giant, payload)], records)
        wide_catalog = {INSTALL_PATH: (
            [(0, giant)],
            [('v1', giant_build, [])])}
        with self.assertRaisesRegex(InvalidCore, '32 MiB'):
            attribute_frames(wide, [giant_va], wide_catalog)

    def test_candidate_must_cover_claimed_witness_range(self):
        short_build = self.tmp / 'short.bin'
        short_build.write_bytes(self.v1[:0x100])
        catalog = {INSTALL_PATH: (list(WITNESSES),
                                  [('v1', short_build, list(SYMBOLS))])}
        with self.assertRaisesRegex(InvalidCore, 'witness range'):
            attribute_frames(self.core_path, [BASE_A + 0x1000], catalog)

    def test_missing_catalog_path_is_unknown_not_conflict(self):
        results = attribute_frames(self.core_path, [BASE_A + 0x1000],
                                   {b'/other/path': (list(WITNESSES), [])})
        self.assertEqual(results, [('unknown', None, None, None)])

    def test_reads_go_through_read_at_and_each_physical_byte_once(self):
        counter = CountingReadAt()
        results = attribute_frames(
            self.core_path,
            [BASE_A + 0x1010, BASE_B + 0x4010, BASE_C, 0xDEAD0000],
            self.catalog, read_at=counter)
        self.assertEqual(results[0][0], 'resolved')
        self.assertEqual(results[3][0], 'unmapped')
        self.assertFalse(counter.bytes_requested_twice())
        # Only witness payloads plus ELF metadata are read from the core.
        payload_requests = [
            (start, end) for start, end in counter.calls
            if start >= self.note_off + self.note_len]
        total = sum(end - start for start, end in payload_requests)
        self.assertLess(total, 8 * 1024 * 1024)

    def test_repeated_alias_references_dedup_reads_and_keep_peak_low(self):
        # Four zero-offset load instances alias one physical payload.
        alias_size = 0x4000
        content = self.v1[:alias_size]
        va0 = BASE_D
        first_loads = [(va0, 0, alias_size, alias_size, content)]
        first_records = [(va0, va0 + alias_size, 0)]
        probe = self.tmp / 'probe.core'
        _, _, _ = build_core(probe, first_loads, first_records)
        with CoreImage(probe) as image:
            shared_placement = image.segments[0].offset

        loads = list(first_loads)
        records = list(first_records)
        for slot in range(1, 4):
            va = BASE_D + slot * 0x100000
            loads.append((va, 0, alias_size, alias_size, content,
                          shared_placement))
            records.append((va, va + alias_size, 0))
        alias_core = self.tmp / 'aliases.core'
        build_core(alias_core, loads, records)
        pcs = [BASE_D + slot * 0x100000 + 0x1010 for slot in range(4)]
        alias_witnesses = [(0x0000, 0x0040), (0x0100, 0x0140), (0x1000, 0x1040)]

        counter = CountingReadAt()
        single_build_catalog = {INSTALL_PATH: (
            [(0x0000, 0x0040), (0x0100, 0x0140), (0x1000, 0x1040)],
            [('v1', self.v1_path, list(SYMBOLS))])}
        tracemalloc.start(25)
        try:
            results = attribute_frames(alias_core, pcs, single_build_catalog,
                                       read_at=counter)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertTrue(all(row[0] == 'resolved' and row[1] == 'v1'
                            for row in results))
        self.assertFalse(counter.bytes_requested_twice())
        payload_requests = [
            (start, end) for start, end in counter.calls
            if start >= 0x2000]
        # Only witness bytes are read, deduplicated across the four aliases.
        self.assertEqual(sum(end - start for start, end in payload_requests),
                         sum(end - start for start, end in alias_witnesses))
        self.assertLess(peak, 8 * 1024 * 1024, peak)

    def test_uncataloged_path_and_pc_limits_validated(self):
        with self.assertRaises(ValueError):
            attribute_frames(self.core_path, ['not-an-int'], self.catalog)
        with self.assertRaises(ValueError):
            attribute_frames(self.core_path, [0] * 8193, self.catalog)
        with self.assertRaises(ValueError):
            attribute_frames(self.core_path, [BASE_A], self.catalog,
                             read_at=42)

    def test_real_zero_byte_participates_in_identification(self):
        # Flip the genuine zero at file offset 0x100 inside instance B's
        # captured payload: v1 no longer matches, v2 still has nonzero there.
        data = bytearray(self.core_bytes)
        table = 64
        # B1 is the fourth PT_LOAD header (index 4 after the note header).
        b1_payload = struct.unpack_from('<Q', data,
                                       table + 4 * PROGRAM.size + 8)[0]
        self.assertEqual(data[b1_payload + 0x100], 0)
        data[b1_payload + 0x100] = 0x77
        path = self.tmp / 'zero-flipped.core'
        path.write_bytes(data)
        # Second candidate equals v1 at every byte except the flipped zero.
        v2_modified = bytearray(self.v1)
        v2_modified[0x100] = 0x77
        v2_path = self.tmp / 'build-v2-modified.bin'
        v2_path.write_bytes(v2_modified)
        catalog = {INSTALL_PATH: (
            list(WITNESSES),
            [('v1', self.v1_path, list(SYMBOLS)),
             ('v2', v2_path, list(SYMBOLS))])}
        results = attribute_frames(path, [BASE_B + 0x1010], catalog)
        self.assertEqual(results[0], ('resolved', 'v2', 'func_a', 0x10))


if __name__ == '__main__':
    unittest.main(verbosity=2)
