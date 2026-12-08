"""Acceptance tests for CaptureStore: revisions, pins, crash points and quota."""
import multiprocessing as mp
import os
from pathlib import Path
import signal
import struct
from tempfile import TemporaryDirectory
import time
import unittest

from core_image import (
    AddressUnavailable,
    CaptureStore,
    CoreImage,
    PAGE_MASK,
    PAGE_SIZE,
    STORAGE_LIMIT,
)

WINDOW_START = 0x180000
WINDOW_PAGES = 512
WINDOW_END = WINDOW_START + WINDOW_PAGES * PAGE_SIZE
BATCH = 32
BATCHES_PER_FILL = WINDOW_PAGES // BATCH
SEG_A = (0x100000, 0x200000, 0x100000)      # mapped 2 MiB, first half captured
SEG_B = (0x300000, 0x200000, 0x180000)      # adjacent to A, partial capture
SEG_C = (0x600000, 0x100000, 0x100000)      # separated by an unmapped gap
SEG_D = (0x710000, 0x800, 0x800)            # partial last page, fully saved


def base_byte(address):
    return (address * 7 + 3) & 0xFF


def capture_byte(generation, page_index, offset):
    return (generation * 31 + page_index * 13 + offset * 5 + 11) & 0xFF


def capture_page(generation, address):
    index = (address - WINDOW_START) // PAGE_SIZE
    return bytes(capture_byte(generation, index, offset) for offset in range(PAGE_SIZE))


def build_core(path):
    segments = (SEG_A, SEG_B, SEG_C)
    phnum = len(segments) + 1
    table_off = 64
    data_off = table_off + phnum * 56
    rows = bytearray()
    cursor = data_off
    layout = []
    # One ignored note header, mirroring the original fixture profile.
    rows += struct.pack('<IIQQQQQQ', 4, 0, 0, 0, 0, 0, 0, 4)
    for addr, memsz, filesz in segments:
        layout.append((addr, memsz, filesz, cursor))
        rows += struct.pack('<IIQQQQQQ', 1, 6, cursor, addr, 0, filesz, memsz, 1)
        cursor += filesz
    header = bytearray(64)
    header[:16] = b'\x7fELF\x02\x01\x01' + bytes(9)
    struct.pack_into('<HHI', header, 16, 4, 183, 1)   # ET_CORE, AArch64
    struct.pack_into('<Q', header, 32, table_off)
    struct.pack_into('<HHH', header, 52, 64, 56, phnum)
    body = bytearray(cursor - data_off)
    for addr, memsz, filesz, offset in layout:
        for pos in range(filesz):
            body[offset - data_off + pos] = base_byte(addr + pos)
    Path(path).write_bytes(bytes(header) + bytes(rows) + bytes(body))


def expected_window_bytes(generation, address, size):
    out = bytearray()
    for pos in range(address, address + size):
        page = pos & ~PAGE_MASK
        index = (page - WINDOW_START) // PAGE_SIZE
        out.append(capture_byte(generation, index, pos & PAGE_MASK))
    return bytes(out)


def all_window_pages():
    return [WINDOW_START + index * PAGE_SIZE for index in range(WINDOW_PAGES)]


def batches(generation):
    pages = all_window_pages()
    for start in range(0, len(pages), BATCH):
        yield [(address, capture_page(generation, address))
               for address in pages[start:start + BATCH]]


def fill_generation(store, generation, checkpoint=None):
    returned = []
    for batch in batches(generation):
        returned.append(store.publish(batch, checkpoint=checkpoint))
    return returned


def expect_storage(store):
    used = store.storage_used()
    assert used <= STORAGE_LIMIT, f'storage {used} exceeds {STORAGE_LIMIT}'
    return used


class SingleProcessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(TemporaryDirectory())
        self.core_path = osp = os.path.join(self.tmp, 'sample.core')
        self.store_dir = os.path.join(self.tmp, 'store')
        build_core(self.core_path)
        self.window = (WINDOW_START, WINDOW_PAGES)

    def open(self):
        return CaptureStore(self.core_path, self.store_dir, self.window)

    def test_empty_store_is_generation_zero_and_matches_core_image(self):
        with self.open() as store:
            self.assertEqual(store.generation, 0)
            self.assertLessEqual(expect_storage(store), STORAGE_LIMIT)
            with CoreImage(self.core_path) as image, store.pin('seed') as view:
                self.assertEqual(view.generation, 0)
                for address, size in ((0x100000, 17), (0x300100, 4096),
                                      (WINDOW_END - 7, 7), (0x600000, 16)):
                    self.assertEqual(view.read(address, size), image.read(address, size))
                with self.assertRaises(AddressUnavailable) as fail:
                    view.read(0x200000, 1)
                self.assertEqual((fail.exception.address, fail.exception.reason),
                                 (0x200000, 'not captured'))
                with self.assertRaises(AddressUnavailable) as fail:
                    view.read(0x500000, 1)
                self.assertEqual((fail.exception.address, fail.exception.reason),
                                 (0x500000, 'unmapped'))
        # Reopening with the same parameters after a clean close works.
        with self.open() as store:
            self.assertEqual(store.generation, 0)

    def test_window_and_batch_validation(self):
        with self.assertRaises(ValueError):
            CaptureStore(self.core_path, os.path.join(self.tmp, 'bad1'),
                         (WINDOW_START + 1, 4))
        with self.assertRaises(ValueError):
            CaptureStore(self.core_path, os.path.join(self.tmp, 'bad2'),
                         (WINDOW_START, 0))
        with self.assertRaises(ValueError):
            CaptureStore(self.core_path, os.path.join(self.tmp, 'bad3'),
                         (WINDOW_START, 513))
        # A window may cross adjacent PT_LOAD boundaries (this one does).
        with CaptureStore(self.core_path, os.path.join(self.tmp, 'cross'),
                          (0x2ff000, 2)):
            pass
        # A page only partially covered by a PT_LOAD is rejected.
        with self.assertRaises(ValueError):
            CaptureStore(self.core_path, os.path.join(self.tmp, 'bad4'),
                         (0x710000, 1))
        # The unmapped gap cannot be part of the window.
        with self.assertRaises(ValueError):
            CaptureStore(self.core_path, os.path.join(self.tmp, 'bad5'),
                         (0x500000, 1))
        page = WINDOW_START
        with self.open() as store:
            good = (page, b'x' * PAGE_SIZE)
            for bad in ([], [good] * (BATCH + 1),
                        [(page, b'x' * (PAGE_SIZE - 1))],
                        [(page + 1, b'x' * PAGE_SIZE)],
                        [(WINDOW_END, b'x' * PAGE_SIZE)],
                        [(page, bytearray(PAGE_SIZE))]):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        store.publish(bad)
            with self.assertRaises(ValueError):
                store.publish([(page, b'x' * PAGE_SIZE),
                               (page, b'y' * PAGE_SIZE)])
            self.assertEqual(store.generation, 0)

    def test_pin_name_rules_and_release(self):
        with self.open() as store:
            for bad in ('', 'a' * 33, 'bad name', 'slash/x', 'dotted.name'):
                with self.assertRaises(ValueError):
                    store.pin(bad)
            first = store.pin('alpha-1_0')
            second = store.pin('beta-2_9')
            with self.assertRaises(ValueError):
                store.pin('gamma')
            with self.assertRaises(ValueError):
                store.release('unknown')
            with self.assertRaises(ValueError):
                store.release('alpha-1_0')       # view still open
            first.close()
            second.close()
            store.release('alpha-1_0')
            third = store.pin('gamma')           # slot freed
            self.assertEqual(third.generation, 0)
            third.close()
            store.release('gamma')
            store.release('beta-2_9')
            with self.assertRaises(ValueError):
                store.release('beta-2_9')

    def test_three_full_generations_two_pinned_views_and_cross_page_reads(self):
        with self.open() as store:
            first_full = 512 // BATCH           # 16 batches fill the window
            gens = fill_generation(store, 1)
            self.assertEqual(gens, list(range(1, first_full + 1)))
            self.assertLessEqual(expect_storage(store), STORAGE_LIMIT)
            alpha = store.pin('alpha')
            self.assertEqual(alpha.generation, first_full)

            fill_generation(store, 2)
            beta = store.pin('beta')
            self.assertEqual(beta.generation, 2 * first_full)
            fill_generation(store, 3)
            self.assertEqual(store.generation, 3 * first_full)
            self.assertLessEqual(expect_storage(store), STORAGE_LIMIT)

            # Re-pinning an existing name fixes the original generation.
            with store.pin('alpha') as again:
                self.assertEqual(again.generation, first_full)

            # Cross-page reads inside the window stay on the pinned revision.
            for address in (WINDOW_START + 100, 0x2ffff0, 0x300ff0, WINDOW_END - 300):
                blob = alpha.read(address, 300)
                self.assertEqual(blob, expected_window_bytes(1, address, 300))
                self.assertEqual(beta.read(address, 300), expected_window_bytes(2, address, 300))

            # Crossing the adjacent PT_LOAD boundary at 0x300000 on a pin.
            seam = 0x2fff80
            self.assertEqual(alpha.read(seam, 0x100), expected_window_bytes(1, seam, 0x100))
            self.assertEqual(beta.read(seam, 0x100), expected_window_bytes(2, seam, 0x100))

            # A replaced window page followed by an original core page. The
            # window ends mid-segment, so the next pages come from the core.
            mixed_addr = WINDOW_END - PAGE_SIZE          # last window page replaced
            blob = alpha.read(mixed_addr, PAGE_SIZE + 16)
            self.assertEqual(blob[:PAGE_SIZE], expected_window_bytes(1, mixed_addr, PAGE_SIZE))
            self.assertEqual(blob[PAGE_SIZE:],
                             bytes(base_byte(WINDOW_END + i) for i in range(16)))

            # First-unavailable-address semantics are unchanged for genuinely
            # uncaptured memory that the window never covers.
            with self.assertRaises(AddressUnavailable) as fail:
                alpha.read(0x490000, 1)
            self.assertEqual((fail.exception.address, fail.exception.reason),
                             (0x490000, 'not captured'))
            with self.assertRaises(AddressUnavailable) as fail:
                alpha.read(0x500000, 1)
            self.assertEqual((fail.exception.address, fail.exception.reason),
                             (0x500000, 'unmapped'))

            # Original core remains readable and literally unchanged outside
            # the window, including a real zero-free pattern byte.
            with CoreImage(self.core_path) as image:
                self.assertEqual(alpha.read(0x600000, 64), image.read(0x600000, 64))

            # The active (third) revision is what a fresh reopen reports.
            with self.open() as reopened:
                self.assertEqual(reopened.generation, 3 * first_full)
                slot = reopened._manifest['active'][str(WINDOW_START)]
                self.assertEqual(os.pread(reopened._pool_fd, PAGE_SIZE, slot * PAGE_SIZE),
                                 capture_page(3, WINDOW_START))
                self.assertLessEqual(expect_storage(reopened), STORAGE_LIMIT)

            # Pinned views survive their handles being closed.
            alpha.close()
            beta.close()
        with self.open() as store:
            with store.pin('alpha') as view:
                self.assertEqual(view.generation, first_full)
                self.assertEqual(view.read(0x2ffff0, 300),
                                 expected_window_bytes(1, 0x2ffff0, 300))

    def test_repeated_replacement_does_not_grow_work_files(self):
        with self.open() as store:
            fill_generation(store, 1)
            store.pin('alpha').close()
            fill_generation(store, 2)
            store.pin('beta').close()
            fill_generation(store, 3)
            pool_stat = os.stat(os.path.join(self.store_dir, 'pool.bin'))
            baseline = expect_storage(store)
            free_baseline = len(store._manifest['free'])
            first_pages = all_window_pages()[:BATCH]
            for round_index in range(12):
                store.publish([(address, capture_page(100 + round_index, address))
                               for address in first_pages])
                self.assertLessEqual(expect_storage(store), STORAGE_LIMIT)
                self.assertEqual(os.stat(os.path.join(self.store_dir, 'pool.bin')).st_blocks,
                                 pool_stat.st_blocks)
                self.assertEqual(len(store._manifest['free']), free_baseline)
            self.assertEqual(expect_storage(store), baseline)
            # Old evidence is still intact.
            with store.pin('alpha') as view:
                self.assertEqual(view.read(first_pages[0], PAGE_SIZE),
                                 capture_page(1, first_pages[0]))

    def test_checkpoint_failure_leaves_previous_revision(self):
        with self.open() as store:
            page = WINDOW_START
            batch = [(page, capture_page(1, page))]
            store.publish(batch)

            def failing_checkpoint(phase):
                raise RuntimeError('paused caller killed itself')

            with self.assertRaises(RuntimeError):
                store.publish([(page, capture_page(2, page))], checkpoint=failing_checkpoint)
            self.assertEqual(store.generation, 1)
            with store.pin('alpha') as view:
                self.assertEqual(view.read(page, PAGE_SIZE), capture_page(1, page))
            # The same batch can be resubmitted afterwards.
            self.assertEqual(store.publish([(page, capture_page(2, page))]), 2)

    def test_leftover_temp_manifest_recovers_previous_revision(self):
        with self.open() as store:
            store.publish([(WINDOW_START, capture_page(1, WINDOW_START))])
            Path(self.store_dir, 'manifest.tmp').write_bytes(b'{"broken": true}')
        with self.open() as store:
            self.assertEqual(store.generation, 1)
            self.assertFalse(Path(self.store_dir, 'manifest.tmp').exists())

    def test_reopen_requires_matching_parameters_and_rejects_foreign_files(self):
        with self.open() as store:
            store.publish([(WINDOW_START, capture_page(1, WINDOW_START))])
        with self.assertRaises(ValueError):
            CaptureStore(self.core_path, self.store_dir, (WINDOW_START, 256))
        other_core = os.path.join(self.tmp, 'other.core')
        build_core(other_core)
        with self.assertRaises(ValueError):
            CaptureStore(other_core, self.store_dir, self.window)
        Path(self.store_dir, 'foreign.tmp').write_bytes(b'x')
        with self.assertRaises(ValueError):
            self.open()
        os.unlink(Path(self.store_dir, 'foreign.tmp'))
        with self.open() as store:
            self.assertEqual(store.generation, 1)


# --------------------------------------------------------------- process model

def analyst_main(core_path, store_dir, window, q_in, q_out):
    try:
        store = CaptureStore(core_path, store_dir, window)
        views = {}
        q_out.put(('ready', store.generation))
        while True:
            command = q_in.get()
            name = command[0]
            if name == 'stop':
                store.close()
                q_out.put(('stopped',))
                return
            if name == 'gen':
                q_out.put(('ok', store.generation))
            elif name == 'storage':
                q_out.put(('ok', store.storage_used()))
            elif name == 'pin':
                view = store.pin(command[1])
                views[command[1]] = view
                q_out.put(('ok', view.generation))
            elif name == 'read':
                _, pin_name, address, size = command
                try:
                    q_out.put(('ok', views[pin_name].read(address, size)))
                except AddressUnavailable as exc:
                    q_out.put(('unavailable', exc.address, exc.reason))
            elif name == 'close':
                views[command[1]].close()
                q_out.put(('ok', None))
    except BaseException as exc:  # pragma: no cover - surfaced to parent
        q_out.put(('fatal', type(exc).__name__, str(exc)))


def writer_main(core_path, store_dir, window, batch, generation_pages, events):
    staged, committed, resume, pause_at_staged = events

    def checkpoint(phase):
        if phase == 'staged':
            staged.set()
            if pause_at_staged:
                # Block until the test releases us or kills this process.
                resume.wait()
        elif phase == 'committed':
            committed.set()
            # Stay alive past the commit so the parent can kill a process
            # that had already made the new revision visible.
            time.sleep(5)

    store = CaptureStore(core_path, store_dir, window)
    try:
        store.publish(batch, checkpoint=checkpoint)
    finally:
        store.close()


class ConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(TemporaryDirectory())
        self.core_path = os.path.join(self.tmp, 'sample.core')
        self.store_dir = os.path.join(self.tmp, 'store')
        build_core(self.core_path)
        self.window = (WINDOW_START, WINDOW_PAGES)
        self.ctx = mp.get_context('fork')

    def test_analyst_opens_and_pins_while_writer_parked_at_staged(self):
        pages = all_window_pages()[:8]
        batch = [(address, capture_page(7, address)) for address in pages]
        with CaptureStore(self.core_path, self.store_dir, self.window) as store:
            fill_generation(store, 1)
            store.pin('alpha').close()
            base_generation = store.generation

        staged, resume = self.ctx.Event(), self.ctx.Event()

        def parked(core_path, store_dir, window):
            def checkpoint(phase):
                if phase == 'staged':
                    staged.set()
                    resume.wait(20)
            writer_store = CaptureStore(core_path, store_dir, window)
            try:
                writer_store.publish(batch, checkpoint=checkpoint)
            finally:
                writer_store.close()

        writer = self.ctx.Process(target=parked,
                                  args=(self.core_path, self.store_dir, self.window))
        writer.start()
        try:
            self.assertTrue(staged.wait(20))
            # The analyst opens only after the reservation is already on disk.
            with CaptureStore(self.core_path, self.store_dir, self.window) as analyst:
                self.assertTrue(analyst._writer_alive)
                self.assertEqual(analyst.generation, base_generation)
                with analyst.pin('alpha') as view:
                    self.assertEqual(view.generation, base_generation)
                    self.assertEqual(view.read(pages[0], 8),
                                     capture_page(1, pages[0])[:8])
                second = analyst.pin('beta')
                self.assertEqual(second.generation, base_generation)
                second.close()
                self.assertLessEqual(analyst.storage_used(), STORAGE_LIMIT)
        finally:
            resume.set()
            writer.join(15)
            self.assertFalse(writer.is_alive())

        with CaptureStore(self.core_path, self.store_dir, self.window) as store:
            self.assertEqual(store.generation, base_generation + 1)
            self.assertIsNone(store._manifest['staged'])
            # Free a name, then pin the new active revision and read the batch.
            store.release('beta')
            current = store.pin('gamma')
            self.assertEqual(current.read(pages[0], PAGE_SIZE),
                             capture_page(7, pages[0]))
            current.close()


class CrashPointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(TemporaryDirectory())
        self.core_path = os.path.join(self.tmp, 'sample.core')
        self.store_dir = os.path.join(self.tmp, 'store')
        build_core(self.core_path)
        self.window = (WINDOW_START, WINDOW_PAGES)
        ctx = mp.get_context('fork')
        self.ctx = ctx
        with CaptureStore(self.core_path, self.store_dir, self.window) as store:
            fill_generation(store, 1)
            store.pin('alpha').close()
            fill_generation(store, 2)
            store.pin('beta').close()
            # The third full revision stays active but is not pinned.
            fill_generation(store, 3)
            self.previous_generation = store.generation
            self.peak_before = store.storage_used()

    def start_analyst(self):
        q_in = self.ctx.Queue()
        q_out = self.ctx.Queue()
        proc = self.ctx.Process(target=analyst_main,
                                args=(self.core_path, self.store_dir, self.window,
                                      q_in, q_out), daemon=True)
        proc.start()
        self.assertEqual(q_out.get(), ('ready', self.previous_generation))
        return proc, q_in, q_out

    def stop_analyst(self, proc, q_in, q_out):
        q_in.put(('stop',))
        self.assertEqual(q_out.get(), ('stopped',))
        proc.join(10)
        self.assertFalse(proc.is_alive())

    def launch_writer(self, batch, generation, pause_at_staged):
        staged = self.ctx.Event()
        committed = self.ctx.Event()
        resume = self.ctx.Event()
        proc = self.ctx.Process(
            target=writer_main,
            args=(self.core_path, self.store_dir, self.window, batch, None,
                  (staged, committed, resume, pause_at_staged)))
        proc.start()
        return proc, staged, committed, resume

    def test_kill_at_staged_keeps_old_revision_and_allows_resubmit(self):
        target_pages = all_window_pages()[:BATCH]
        batch = [(address, capture_page(9, address)) for address in target_pages]
        writer, staged, committed, resume = self.launch_writer(batch, 9, True)
        self.assertTrue(staged.wait(20))
        time.sleep(0.2)                       # let the writer settle in the callback
        self.assertFalse(committed.is_set())

        # A separate analyst process reopens while the writer is paused and
        # keeps reading the old pinned evidence.
        analyst, q_in, q_out = self.start_analyst()
        q_in.put(('pin', 'alpha'))
        self.assertEqual(q_out.get(), ('ok', BATCHES_PER_FILL))
        seam = 0x2fff80
        q_in.put(('read', 'alpha', seam, 0x100))
        expected_old = expected_window_bytes(1, seam, 0x100)
        self.assertEqual(q_out.get(), ('ok', expected_old))
        q_in.put(('read', 'alpha', 0x490000, 1))
        self.assertEqual(q_out.get(), ('unavailable', 0x490000, 'not captured'))
        q_in.put(('read', 'alpha', 0x500000, 1))
        self.assertEqual(q_out.get(), ('unavailable', 0x500000, 'unmapped'))
        q_in.put(('storage',))
        self.assertLessEqual(q_out.get()[1], STORAGE_LIMIT)
        self.stop_analyst(analyst, q_in, q_out)

        with CaptureStore(self.core_path, self.store_dir, self.window) as watcher:
            self.assertEqual(watcher.generation, self.previous_generation)
            self.assertLessEqual(watcher.storage_used(), STORAGE_LIMIT)

        os.kill(writer.pid, signal.SIGKILL)
        writer.join(10)
        self.assertEqual(writer.exitcode, -signal.SIGKILL)

        # Reopen: previous revision preserved, staged bytes never visible.
        with CaptureStore(self.core_path, self.store_dir, self.window) as store:
            self.assertEqual(store.generation, self.previous_generation)
            with store.pin('alpha') as view:
                self.assertEqual(view.read(target_pages[0], PAGE_SIZE),
                                 capture_page(1, target_pages[0]))
            # Resubmit the very same batch and it takes effect normally.
            new_generation = store.publish(batch)
            self.assertEqual(new_generation, self.previous_generation + 1)
            with store.pin('alpha') as old:
                self.assertEqual(old.generation, BATCHES_PER_FILL)
                self.assertEqual(old.read(seam, 0x100), expected_old)
            self.assertLessEqual(store.storage_used(), STORAGE_LIMIT)

    def test_kill_at_committed_exposes_full_new_batch_everywhere(self):
        target_pages = all_window_pages()[:BATCH]
        batch = [(address, capture_page(9, address)) for address in target_pages]
        writer, staged, committed, resume = self.launch_writer(batch, 9, False)
        self.assertTrue(committed.wait(20))
        os.kill(writer.pid, signal.SIGKILL)
        writer.join(10)
        self.assertEqual(writer.exitcode, -signal.SIGKILL)

        with CaptureStore(self.core_path, self.store_dir, self.window) as store:
            self.assertEqual(store.generation, self.previous_generation + 1)
            self.assertLessEqual(store.storage_used(), STORAGE_LIMIT)

            # Both retained names still return their original evidence even
            # though the active revision has moved on.
            first, last = target_pages[0], target_pages[-1]
            alpha = store.pin('alpha')
            self.assertEqual(alpha.generation, BATCHES_PER_FILL)
            beta = store.pin('beta')
            self.assertEqual(beta.generation, 2 * BATCHES_PER_FILL)
            self.assertEqual(alpha.read(first, PAGE_SIZE), capture_page(1, first))
            self.assertEqual(beta.read(first, PAGE_SIZE), capture_page(2, first))
            beta.close()

            # Free one retained name so a third pin can observe the new
            # revision (at most two names may be retained); alpha stays open.
            store.release('beta')
            current = store.pin('fresh')
            self.assertEqual(current.generation, self.previous_generation + 1)
            self.assertEqual(current.read(first, PAGE_SIZE), capture_page(9, first))
            # The still-open old view is unaffected by the new revision.
            self.assertEqual(alpha.read(first, PAGE_SIZE), capture_page(1, first))

            cross_addr = last - 0x80
            expected_cross = bytearray()
            for pos in range(cross_addr, cross_addr + 0x200):
                page = pos & ~PAGE_MASK
                index = (page - WINDOW_START) // PAGE_SIZE
                generation = 9 if page in target_pages else 3
                expected_cross.append(capture_byte(generation, index, pos & PAGE_MASK))
            self.assertEqual(current.read(cross_addr, 0x200), bytes(expected_cross))

            # Cross the original-core boundary at the window's end. This last
            # window page is not part of the batch, so it stays on revision 3;
            # bytes past WINDOW_END come straight from the immutable core.
            edge = WINDOW_END - 0x40
            edge_blob = current.read(edge, 0x80)
            expected_edge = bytearray()
            for pos in range(edge, edge + 0x80):
                if pos < WINDOW_END:
                    page = pos & ~PAGE_MASK
                    index = (page - WINDOW_START) // PAGE_SIZE
                    expected_edge.append(capture_byte(3, index, pos & PAGE_MASK))
                else:
                    expected_edge.append(base_byte(pos))
            self.assertEqual(edge_blob, bytes(expected_edge))
            current.close()
            store.release('fresh')

            # The never-released old name still yields its original
            # generation, and the freed name can be pinned to the current one.
            self.assertEqual(alpha.generation, BATCHES_PER_FILL)
            self.assertEqual(alpha.read(first, PAGE_SIZE), capture_page(1, first))
            with store.pin('beta') as beta_now:
                self.assertEqual(beta_now.generation, self.previous_generation + 1)
            alpha.close()
            self.assertLessEqual(store.storage_used(), STORAGE_LIMIT)


if __name__ == '__main__':
    unittest.main(verbosity=2)
