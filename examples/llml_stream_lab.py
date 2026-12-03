"""Consume already-tokenized events in chunks and reuse two aligned channels."""
import re
from pathlib import Path

import torch

from examples.llml_state_lab import CompiledCell, Program

ALPHABET = ("QUOTE", "MATCH", "OTHER")
SCOPE = Program(ALPHABET, {"outside": ("inside", "outside", "outside"),
                           "inside": ("outside", "inside", "inside")}, "outside", {"inside"})


@torch.inference_mode()
def scan(cell, chunks):
    token_chunks = (torch.tensor(list(chunk), device=cell.initial.device,
                                 dtype=torch.long).reshape(1, -1) for chunk in chunks)
    return tuple(scan_batch(cell, token_chunks, 1)[0].tolist())


def scan_batch(cell, chunks, batch_size):
    state = cell.initial.expand(batch_size, -1)
    found = torch.zeros((batch_size, 2), dtype=torch.bool, device=state.device)
    for chunk in chunks:
        if ((chunk < 0) | (chunk >= len(ALPHABET))).any():
            raise ValueError("Unknown event ID")
        for token in chunk.unbind(1):
            state = cell.step(state, token)
            inside = (state @ cell.readout).bool()
            match = token == ALPHABET.index("MATCH")
            found[:, 0] |= match & inside
            found[:, 1] |= match & ~inside
    return found


def events(text):
    for match in re.finditer(r'"|\w+', text.casefold()):
        word = match.group()
        yield 0 if word == '"' else 1 if word == "film" else 2


def review_scan(path, batch_size=64):
    import pyarrow.parquet as pq

    cell = CompiledCell(SCOPE).cuda()
    counts = {"records": 0, "quoted": 0, "unquoted": 0}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=["sentence"]):
        for sentence in batch.column(0).to_pylist():
            quoted, unquoted = scan(cell, [events(sentence)])
            counts["records"] += 1
            counts["quoted"] += quoted
            counts["unquoted"] += unquoted
    return counts


if __name__ == "__main__":
    from itertools import product
    from examples.llml_state_lab import interpret, MENTION

    cell = CompiledCell(SCOPE).cuda()
    # Batch exhaustive streams by length. Carry the same tensor state over a split.
    for n in range(9):
        streams = list(product(range(3), repeat=n))
        ids = torch.tensor(streams, dtype=torch.long, device="cuda")
        found = scan_batch(cell, ids.split(max(1,n//2), dim=1), len(streams))
        assert found[:,1].tolist() == [interpret(MENTION,x) for x in streams]
    for cut in range(5):
        s = (0,1,0,1)
        assert scan(cell, [s[:cut], (), s[cut:]]) == (True, True)
    print("9841 unquoted decisions matched. Both flags survived every split of QUOTE MATCH QUOTE MATCH.")
    print(review_scan(Path("artifacts/sst2/data/validation-00000-of-00001.parquet")))
