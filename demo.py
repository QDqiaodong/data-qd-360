from pathlib import Path
from tempfile import TemporaryDirectory

from core_image import AddressUnavailable, CoreImage
from sample import core

with TemporaryDirectory() as tmp:
    path = Path(tmp) / 'capture.core'
    path.write_bytes(core())
    with CoreImage(path) as image:
        blob = image.read(0x1000, 8)
        assert blob == b'AB\0DEFGH'
        print(f'0x1000 + 8: {blob!r}')
        for address, expected in ((0x1008, 'not captured'), (0x100c, 'unmapped')):
            try:
                image.read(address, 1)
            except AddressUnavailable as exc:
                assert (exc.address, exc.reason) == (address, expected)
                print(exc)
            else:
                raise AssertionError('read returned bytes outside captured regions')
