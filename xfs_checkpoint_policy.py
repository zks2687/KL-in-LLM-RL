"""Bound XFS speculative EOF allocation for future checkpoint files only."""
import fcntl
import os
from pathlib import Path
import struct

GET = 0x801c581f
SET = 0x401c5820
FORMAT = '=5I8s'
INHERIT = 0x1000
HINT = 16 * 1024**2

def configure(directory, root):
    directory, root = Path(directory).absolute(), Path(root).absolute()
    assert directory.is_relative_to(root) and directory.resolve() == directory
    assert root.resolve() == root and directory.is_dir()
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        before = struct.unpack(FORMAT, fcntl.ioctl(fd, GET, bytes(28)))
        desired = list(before)
        desired[0] |= INHERIT
        desired[1] = HINT
        if tuple(desired) != before:
            fcntl.ioctl(fd, SET, struct.pack(FORMAT, *desired))
        after = struct.unpack(FORMAT, fcntl.ioctl(fd, GET, bytes(28)))
        assert after[0] == desired[0] and after[1] == HINT
        assert after[3:] == before[3:], 'Quota project and other attributes must survive'
        return dict(path=str(directory),before=list(before[:5]),after=list(after[:5]))
    finally:
        os.close(fd)

def configure_run(run, root):
    # Set existing directories too: inheritance only applies to newly created ones.
    run, root = Path(run), Path(root)
    records = [configure(root, root), configure(run, root)]
    for current, dirs, _ in os.walk(run, followlinks=False):
        for name in dirs:
            child = Path(current)/name
            assert not child.is_symlink()
            records.append(configure(child, root))
    return records
