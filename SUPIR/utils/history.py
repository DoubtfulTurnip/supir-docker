import os
import shutil


def prune_history(history_dir, max_entries):
    if max_entries <= 0 or not os.path.isdir(history_dir):
        return 0
    entries = []
    for a in os.listdir(history_dir):
        pa = os.path.join(history_dir, a)
        if os.path.isdir(pa):
            for b in os.listdir(pa):
                path = os.path.join(pa, b)
                if os.path.isdir(path):
                    entries.append((a + b, path))
    entries.sort()
    removed = entries[:-max_entries] if len(entries) > max_entries else []
    for _, path in removed:
        shutil.rmtree(path, ignore_errors=True)
    for a in os.listdir(history_dir):
        pa = os.path.join(history_dir, a)
        if os.path.isdir(pa) and not os.listdir(pa):
            os.rmdir(pa)
    return len(removed)
