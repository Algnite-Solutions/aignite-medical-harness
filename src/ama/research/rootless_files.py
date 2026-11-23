"""Grant a mapped non-root sandbox user access to its case's bind mounts."""

from pathlib import Path
import os
import stat
from struct import pack


def mapped_uid(pid, uid):
    for line in (Path('/proc') / str(pid) / 'uid_map').read_text().splitlines():
        inside, outside, length = map(int, line.split())
        if inside <= uid < inside + length:
            return outside + uid - inside
    raise ValueError('sandbox user is outside the Rootless Docker UID map')


def _acl(owner, users):
    # Linux POSIX ACL xattr v2. Keep the owning group and everyone else excluded.
    unnamed = 0xffffffff
    entries = [(1, owner, unnamed)]
    entries += [(2, permissions, uid) for uid, permissions in sorted(users.items())]
    entries += [(4, 0, unnamed), (16, max(users.values()), unnamed), (32, 0, unnamed)]
    return pack('<I', 2) + b''.join(pack('<HHI', *entry) for entry in entries)


class RootlessFiles:
    def __init__(self, daemon, user):
        self.sandbox_uid = mapped_uid(daemon, user)
        self.host_uid = os.getuid()
        if self.sandbox_uid == self.host_uid:
            raise ValueError('research sandbox requires a distinct mapped host user')

    def input(self, target):
        self._grant(target, writable=False)

    def workspace(self, target):
        self._grant(target, writable=True)

    def _grant(self, target, *, writable):
        fd = target if isinstance(target, int) else os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            mode = os.fstat(fd).st_mode
            directory = stat.S_ISDIR(mode)
            if not directory and not stat.S_ISREG(mode):
                raise ValueError('cannot grant sandbox access to a special file')
            permissions = (6 if writable else 4) + int(directory)
            os.setxattr(fd, 'system.posix_acl_access', _acl((mode >> 6) & 7, {self.sandbox_uid: permissions}))
            if directory and writable:
                os.setxattr(fd, 'system.posix_acl_default', _acl(7, {self.host_uid: 7, self.sandbox_uid: 7}))
        finally:
            if fd != target:
                os.close(fd)
