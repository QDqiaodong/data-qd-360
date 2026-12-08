from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from core_image import AddressUnavailable, CoreImage, InvalidCore, MAX_READ
from sample import core


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / 'sample.core'

    def load(self, data):
        self.path.write_bytes(data)
        return CoreImage(self.path)

    def test_reads_actual_bytes_across_adjacent_mappings(self):
        with self.load(core()) as image:
            self.assertEqual(image.read(0x1000, 8), b'AB\0DEFGH')
            self.assertEqual(image.read(0x1003, 2), b'DE')
        with self.assertRaisesRegex(ValueError, 'closed'):
            image.read(0x1000, 1)

    def test_distinguishes_omitted_memory_from_unmapped(self):
        with self.load(core(machine=183)) as image:
            for location, size, expected, reason in ((0x1007, 2, 0x1008, 'not captured'),
                                                    (0xfff, 2, 0xfff, 'unmapped'),
                                                    (0x100c, 1, 0x100c, 'unmapped')):
                with self.subTest(location=location), self.assertRaises(AddressUnavailable) as fail:
                    image.read(location, size)
                self.assertEqual((fail.exception.address, fail.exception.reason), (expected, reason))
            self.assertEqual(image.read(0x1002, 1), b'\0')

    def test_malformed_headers_and_segments_rejected(self):
        for data, reason in ((core()[:90], 'table outside'), (core(overlap=True), 'overlapping'),
                             (core(bad_offset=True), 'PT_LOAD outside'), (core()[:0x182], 'PT_LOAD outside'),
                             (core(machine=3), 'expected a little-endian')):
            with self.subTest(reason=reason), self.assertRaisesRegex(InvalidCore, reason):
                self.load(data)

    def test_bounds_and_sparse_64_bit_addresses(self):
        data = core()
        struct.pack_into('<Q', data, 176 + 16, (1 << 64) - 4)
        with self.load(data) as image:
            self.assertEqual(image.read((1 << 64) - 4, 4), b'AB\0D')
            for address, size in ((0x1000, MAX_READ + 1), ((1 << 64) - 1, 2), (0x1000, 0)):
                with self.assertRaisesRegex(ValueError, 'invalid virtual read range'):
                    image.read(address, size)
