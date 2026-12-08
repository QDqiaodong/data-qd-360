"""Synthetic ELF64 core with two adjacent mappings and one omitted tail."""
import struct


def core(*, overlap=False, bad_offset=False, machine=62):
    data = bytearray(0x190)
    data[:16] = b'\x7fELF\x02\x01\x01' + bytes(9)
    struct.pack_into('<HHI', data, 16, 4, machine, 1)
    struct.pack_into('<Q', data, 32, 64)
    struct.pack_into('<HHH', data, 52, 64, 56, 3)
    # File order differs from virtual address order. The note is ignored.
    struct.pack_into('<IIQQQQQQ', data, 64, 1, 6, 0x180, 0x1003 if overlap else 0x1004, 0, 4, 8, 1)
    struct.pack_into('<IIQQQQQQ', data, 120, 4, 0, 0x160, 0, 0, 0, 0, 4)
    struct.pack_into('<IIQQQQQQ', data, 176, 1, 4, 0x470 if bad_offset else 0x170, 0x1000, 0, 4, 4, 1)
    data[0x170:0x174] = b'AB\0D'
    data[0x180:0x184] = b'EFGH'
    return data
