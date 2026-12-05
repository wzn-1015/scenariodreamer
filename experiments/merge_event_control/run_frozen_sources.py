"""Execute a round with verified archived module contents at their original paths."""

import importlib.abc
import importlib.util
from pathlib import Path
import sys


class FrozenSources(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, root, snapshots):
        self.root = root
        self.snapshots = snapshots

    def find_spec(self, fullname, path=None, target=None):
        original = self.root / (fullname + ".py")
        if original in self.snapshots:
            return importlib.util.spec_from_file_location(fullname, original, loader=self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        original = Path(module.__spec__.origin)
        source = self.snapshots[original].read_bytes()
        exec(compile(source, str(original), "exec"), vars(module))


def main():
    archive, names, entry, *args = sys.argv[1:]
    entry = Path(entry).resolve()
    snapshots = {entry.parent / name: Path(archive) / (name + ".snapshot") for name in names.split(",") if name}
    sys.argv = [str(entry), *args]
    sys.path.insert(0, str(entry.parent))
    sys.meta_path.insert(0, FrozenSources(entry.parent, snapshots))
    namespace = {"__file__": str(entry), "__name__": "__main__", "__package__": None}
    source = snapshots.get(entry, entry).read_bytes()
    exec(compile(source, str(entry), "exec"), namespace)


if __name__ == "__main__":
    main()
