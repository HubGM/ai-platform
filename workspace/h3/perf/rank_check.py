"""Verify H3 TP2 x Ulysses2 or an explicit TP2 or SP2 pair against nvidia-smi snapshots.

Run after startup with server.log, devices.csv (index,uuid,pci.bus_id) and
pids.csv (gpu_uuid,pid), both without headers. No CUDA context is required.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import tempfile


ANSI = re.compile(r"\x1b\[[0-9;]*m")
WORKER = re.compile(r"\(DiffusionWorker(?:_SP(\d+))?(?:_TP(\d+))?\s+pid=(\d+)\)")
SP = re.compile(r"SP group details for rank (\d+):\s*sp_group=(\[[\d, ]+\]),"
                r"\s*ulysses_group=(\[[\d, ]+\]),\s*ring_group=(\[[\d, ]+\])")
INIT = re.compile(r"\bWorker (\d+): Initialization complete")


def put_unique(table, key, value, label):
    if table.setdefault(key, value) != value:
        raise ValueError(f"Conflicting {label} for {key}")


def records(lines, width, filename):
    for i, row in enumerate(csv.reader(lines, skipinitialspace=True), 1):
        if not row:
            continue
        values = [cell.strip() for cell in row]
        if len(values) != width or not all(values):
            raise ValueError(f"Invalid {filename} row {i}")
        yield values


def verify_ranks(server_log, devices_csv, pids_csv, expected=None, tp_size=2):
    """Accept open files or iterables of lines. Return physical groups in rank order."""
    if expected is not None:
        expected = [int(i) for i in expected.split(",")] if isinstance(expected, str) else list(expected)
    size = 2 if expected is not None and len(expected) == 2 else 4
    if tp_size != 2 and (tp_size != 1 or size != 2):
        raise ValueError("TP1 requires an explicit pair")
    devices = {}
    for index, uuid, bus in records(devices_csv, 3, "devices.csv"):
        if not index.isdecimal() or not uuid.startswith("GPU-") or not re.fullmatch(
            r"(?:[0-9a-fA-F]{4,8}:)?[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", bus
        ):
            raise ValueError("Invalid GPU index, UUID or PCI address in devices.csv")
        put_unique(devices, uuid, (int(index), bus.upper()), "GPU identity")
    if any(len({device[i] for device in devices.values()}) != len(devices) for i in (0, 1)):
        raise ValueError("Duplicate GPU index or PCI address in devices.csv")

    processes = {}
    for uuid, pid in records(pids_csv, 2, "pids.csv"):
        if not pid.isdecimal():
            raise ValueError("Invalid PID in pids.csv")
        processes.setdefault(int(pid), set()).add(uuid)

    ranks, labels, starts = {}, {}, {}
    for raw in server_log:
        if "DiffusionWorker" not in raw:
            continue
        line = ANSI.sub("", raw)
        worker = WORKER.search(line)
        if not worker:
            continue
        pid = int(worker[3])
        if worker[1] is not None or worker[2] is not None:
            if (size > tp_size and worker[1] is None) or (tp_size > 1 and worker[2] is None):
                raise ValueError("Missing SP or TP label")
            put_unique(labels, pid, (int(worker[1] or 0), int(worker[2] or 0)), "SP/TP label")
        init = INIT.search(line)
        if init:
            put_unique(starts, pid, int(init[1]), "initialization rank")
        group = SP.search(line)
        if group:
            sp, ulysses, ring = (json.loads(group[j]) for j in (2, 3, 4))
            rank = int(group[1])
            if sp != ulysses or ring != [rank]:
                raise ValueError(f"Unexpected Ulysses or ring group for rank {rank}")
            put_unique(ranks, rank, (pid, sp), "worker mapping")

    if set(ranks) != set(range(size)):
        raise ValueError(f"Expected SP group details for {size} ranks in a single server run")
    rows = []
    for rank in range(size):
        pid, members = ranks[rank]
        if pid not in labels or starts.get(pid, rank) != rank:
            raise ValueError(f"Missing SP/TP label or conflicting rank for PID {pid}")
        sp_rank, tp_rank = labels[pid]
        if (sp_rank, tp_rank) != divmod(rank, tp_size) or members != list(range(tp_rank, size, tp_size)):
            raise ValueError(f"Inconsistent TP{tp_size} x Ulysses{size//tp_size} mapping at rank {rank}")
        uuids = processes.get(pid, set())
        if len(uuids) != 1:
            raise ValueError(f"PID {pid} maps to {len(uuids)} GPUs, expected exactly one")
        uuid = next(iter(uuids))
        if uuid not in devices:
            raise ValueError(f"No device identity found for PID {pid}")
        index, bus = devices[uuid]
        rows.append(dict(rank=rank, pid=pid, sp_rank=sp_rank, tp_rank=tp_rank,
                         index=index, uuid=uuid, pci_bus_id=bus))
    order = [w["index"] for w in rows]
    if len(set(order)) != size:
        raise ValueError("Workers must occupy distinct GPUs")
    if expected is not None:
        if order != expected:
            raise ValueError(f"Observed GPU order {order} differs from expected {expected}")
    sp_groups = [[w["index"] for w in rows if w["tp_rank"] == i] for i in range(tp_size)]
    tp_groups = [[w["index"] for w in rows if w["sp_rank"] == i] for i in range(size//tp_size)]
    return dict(ok=True, order=order, sp_groups=sp_groups, tp_groups=tp_groups, workers=rows)


def check_directory(folder, expected=None, tp_size=2):
    folder = Path(folder)
    with (folder / "server.log").open(errors="replace") as server, \
            (folder / "devices.csv").open() as devices, (folder / "pids.csv").open() as pids:
        return verify_ranks(server, devices, pids, expected, tp_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expect", help="expected physical GPU order, for example 5,8,6,9")
    parser.add_argument("--tp-size", type=int, choices=(1,2), default=2)
    args = parser.parse_args()
    try:
        result = check_directory(args.folder, args.expect, args.tp_size)
    except (ValueError, OSError, csv.Error) as error:
        result = dict(ok=False, error=str(error))
    os.umask(0o077)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.folder, delete=False) as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    os.replace(out.name, args.folder / "rank.json")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
