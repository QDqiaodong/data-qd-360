"""Map captured virtual addresses to bytes in a Linux ELF64 core file."""
import bisect
from dataclasses import dataclass
import os
import struct

HEADER = struct.Struct('<16sHHIQQQIHHHHHH')
PROGRAM = struct.Struct('<IIQQQQQQ')
MAX_HEADERS = 4096
MAX_READ = 1024 * 1024
ADDRESS_SPACE = 1 << 64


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
        if (type(address) is not int or type(size) is not int or not 0 <= address < ADDRESS_SPACE
                or not 1 <= size <= MAX_READ or address + size > ADDRESS_SPACE):
            raise ValueError('invalid virtual read range')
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
