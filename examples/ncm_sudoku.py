"""Authored constraint channels on NCM's released 9x9 Sudoku benchmarks."""
import argparse
import hashlib
import json
import pickle
import pickletools
from pathlib import Path

import numpy as np


def load_boards(path):
    raw=path.read_bytes()
    allowed={"PROTO","FRAME","EMPTY_LIST","MEMOIZE","MARK","BININT1","APPENDS","STOP"}
    if any(op.name not in allowed for op,_,_ in pickletools.genops(raw)):
        raise ValueError("Expected lists of small integers")
    values=np.asarray(pickle.loads(raw),dtype=np.int16)
    if path.stem=="puzzles":
        assert (values[:,[0,-1]]==11).all()
        values=values[:,1:-1]
    assert values.shape[1]==89 and (values[:,9::10]==10).all()
    boards=values[:,np.arange(89)%10!=9]
    assert np.all((boards>=0)&(boards<=9))
    return boards,hashlib.sha256(raw).hexdigest()


def incidence():
    cells=np.arange(81)
    row,col=cells//9,cells%9
    weights=np.zeros((27,81),dtype=np.float32)
    for group in (row,9+col,18+3*(row//3)+col//3):
        weights[group,cells]=1
    return weights


def propagate(puzzles,weights,hidden):
    board=puzzles.copy()
    digits=np.arange(1,10)
    for _ in range(82):
        placed=(board[:,:,None]==digits).astype(np.float32)
        occupied=weights@placed
        legal=(board[:,:,None]==0)&((weights.T@occupied)==0)
        forced=legal&(legal.sum(2,keepdims=True)==1)
        if hidden:
            sole=(weights@legal.astype(np.float32))==1
            forced|=legal&((weights.T@sole.astype(np.float32))>0)
        assert (forced.sum(2)<=1).all()
        if not forced.any():
            return board
        board+=np.sum(forced*digits,axis=2).astype(board.dtype)
    raise RuntimeError("Propagation exceeded number of cells")


def backtrack(puzzle):
    board=puzzle.tolist()
    masks=[0]*27
    groups=[(i//9,9+i%9,18+3*(i//27)+(i%9)//3) for i in range(81)]
    for i,d in enumerate(board):
        if d:
            for g in groups[i]:
                masks[g]|=1<<(d-1)
    def solve():
        best=-1
        bits=0
        for i,d in enumerate(board):
            if d:
                continue
            r,c,b=groups[i]
            legal=511 & ~(masks[r]|masks[c]|masks[b])
            if legal==0:
                return False
            if best<0 or legal.bit_count()<bits.bit_count():
                best,bits=i,legal
                if legal.bit_count()==1:
                    break
        if best<0:
            return True
        while bits:
            bit=bits & -bits
            bits-=bit
            board[best]=bit.bit_length()
            for g in groups[best]:
                masks[g]|=bit
            if solve():
                return True
            for g in groups[best]:
                masks[g]^=bit
            board[best]=0
        return False
    assert solve()
    return board


def run(root,out):
    weights=incidence()
    report=dict(revision="6580ba41a4b0a976dde876fbe84d25327617b0e6",splits={})
    for difficulty in ("easy","medium","hard"):
        base=root/"sudoku"/difficulty
        x,hx=load_boards(base/"puzzles.pickle")
        y,hy=load_boards(base/"solutions.pickle")
        assert x.shape==y.shape and np.all((x==0)|(x==y))
        assert (weights@(y[:,:,None]==np.arange(1,10)).astype(np.float32)==1).all()
        arms={}
        for name in ("cell_single","both_channels","search"):
            if name=="search":
                pred=np.array([backtrack(p) for p in x])
            else:
                pred=np.concatenate([propagate(x[i:i+100],weights,name=="both_channels") for i in range(0,len(x),100)])
            assert np.all((x==0)|(pred==x))
            exact=(pred==y).all(1)
            valid=(weights@(pred[:,:,None]==np.arange(1,10)).astype(np.float32)==1).all((1,2))
            arms[name]=dict(exact=int(exact.sum()),valid=int(valid.sum()),cell_accuracy=float((pred==y).mean()),
                            blank_accuracy=float((pred[x==0]==y[x==0]).mean()),
                            wrong_filled=int(((pred!=0)&(pred!=y)).sum()),solved_mask=np.packbits(exact).tobytes().hex())
        report["splits"][difficulty]=dict(boards=len(x),puzzles_sha256=hx,solutions_sha256=hy,arms=arms)
        print(difficulty,[(k,v["exact"]) for k,v in arms.items()],flush=True)
    out.mkdir(exist_ok=True,parents=True)
    np.save(out/"incidence.npy",weights)
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("artifacts/ncm-data"))
    p.add_argument("--out",type=Path,default=Path("results/ncm_sudoku"))
    run(**vars(p.parse_args()))
