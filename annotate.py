"""Propose a missing sheet profile from two annotated flanks of a local CT slice."""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import re
from pathlib import Path
import numpy as np
from refine import restore

MIB=1<<20
MAX_NPY=128*(1<<30)
MAX_JSON=128*1024
MAX_CHUNK=32*MIB
MAX_IO=512*MIB
MAX_CHUNKS=4096

def require(ok,reason):
    if not ok:raise ValueError(reason)

def local(path):
    """Explicit filesystem paths only. No URL, UNC, or mapped Windows drive."""
    raw=os.fspath(path)
    require(isinstance(raw,str) and raw and not raw.lstrip().startswith(("//","\\\\","\\/","/\\")),
            "a local filesystem path is required")
    if os.name=="nt":
        import ctypes
        drive,tail=os.path.splitdrive(os.path.abspath(raw))
        require(re.fullmatch("[A-Za-z]:",drive) and ":" not in tail and
                ctypes.windll.kernel32.GetDriveTypeW(drive+"\\") in (2,3,6),
                "use a local drive")
    else:require(not re.match(r"^[A-Za-z][\w+.-]*:",raw),"URLs are not supported")
    p=Path(os.path.abspath(raw))
    for part in [*reversed(p.parents),p]:
        require(not part.is_symlink() and not getattr(part,"is_junction",lambda:False)(),
                "links and junctions are not supported")
    return p

def small_json(path):
    require(path.is_file() and path.stat().st_size<=MAX_JSON,"missing or oversize JSON")
    with path.open("rb") as src:data=src.read(MAX_JSON+1)
    require(len(data)<=MAX_JSON,"oversize JSON")
    def unique(items):
        require(len(dict(items))==len(items),"duplicate JSON key")
        return dict(items)
    return json.loads(data.decode("utf-8-sig"),object_pairs_hook=unique)

def open_array(path):
    path=local(path)
    if path.is_dir():
        # An OME group is intentionally not traversed. Choose its exact level.
        candidates=[local(path/name) for name in (".zarray","zarr.json")]
        found=[p for p in candidates if p.is_file()]
        require(len(found)==1,"point directly at one Zarr array or one OME level")
        header=small_json(found[0])
        require(type(header) is dict and header.get("node_type","array")=="array",
                "select an array, not a group")
        for name in [".zattrs",".zgroup"]:
            extra=local(path/name)
            if extra.exists():small_json(extra)
        try:
            import zarr
            from zarr.storage import LocalStore
        except ImportError as exc:raise ValueError("install zarr 3.5.0 for local Zarr input") from exc
        class WindowStore(LocalStore):
            # Check only keys selected by Zarr, including nested chunk paths.
            def check_key(self,key):
                require(re.fullmatch(r"[a-zA-Z0-9_./-]+",key) and not key.startswith("/")
                        and ".." not in key.split("/"),"invalid local key")
                file=local(self.root/key)
                require(file.is_relative_to(self.root),"array key outside its root")
                if file.is_file():
                    limit=MAX_JSON if file.name in {".zattrs",".zarray","zarr.json",".zgroup"} else 64*MIB
                    require(file.stat().st_size<=limit,"encoded Zarr item exceeds its limit")
            async def get(self,key,prototype=None,byte_range=None):
                self.check_key(key)
                return await super().get(key,prototype,byte_range)
            async def get_partial_values(self,prototype,key_ranges):
                pairs=list(key_ranges)
                for key,_ in pairs:self.check_key(key)
                return await super().get_partial_values(prototype,pairs)
        arr=zarr.open_array(store=WindowStore(path,read_only=True),mode="r")
        chunk=tuple(arr.shards or arr.chunks)
    else:
        require(path.is_file() and path.suffix.lower()==".npy" and path.stat().st_size<=MAX_NPY,
                "expected a local .npy file up to 128 GiB or a local Zarr array")
        with path.open("rb") as src:
            require(src.read(6)==b"\x93NUMPY","expected an NPY header")
        arr=np.load(path,mmap_mode="r",allow_pickle=False,max_header_size=16384)
        chunk=None
    dtype=np.dtype(arr.dtype)
    require(dtype.kind in "iuf" and dtype.itemsize<=8 and arr.ndim in (2,3),
            "only two- or three-dimensional real numeric arrays are supported")
    return arr,chunk

def flanks(path,roi):
    r0,c0,r1,c1=roi
    spec=small_json(local(path))
    require(type(spec) is dict and set(spec)=={"left","right"},"supply only left and right")
    def read(points,is_left):
        require(type(points) is list and 5<=len(points)<=c1-c0,"at least five points on each flank")
        start=c0 if is_left else c1-len(points)
        rows=[]
        for offset,pair in enumerate(points):
            require(type(pair) is list and len(pair)==2 and type(pair[0]) is int and
                    pair[0]==start+offset and type(pair[1]) in (int,float) and r0<=pair[1]<=r1-1,
                    "flanks need consecutive [column,row] pairs at the ROI edges")
            rows.append(pair[1]-r0)
        return np.asarray(rows,dtype=float)
    left,right=read(spec["left"],True),read(spec["right"],False)
    require(2<=c1-c0-len(left)-len(right)<=256,"gap must cover 2..256 columns")
    return left,right

def window(arr,chunks,axes,plane,index,roi):
    axes=axes or ("yx" if arr.ndim==2 else "zyx")
    require(len(axes)==arr.ndim and len(set(axes))==arr.ndim and set(axes)<=set("zyx"),
            "axes must name each array dimension once")
    require(len(plane)==2 and len(set(plane))==2 and set(plane)<=set(axes),"invalid row/column plane")
    require((arr.ndim==2 and index is None) or (arr.ndim==3 and type(index) is int),
            "provide --index only for 3D data")
    r0,c0,r1,c1=roi
    require(24<=r1-r0<=512 and 12<=c1-c0<=1024,"ROI height 24..512 and width 12..1024 required")
    limits={plane[0]:(r0,r1),plane[1]:(c0,c1)}
    key=[]
    touch=1
    for k,(axis,n) in enumerate(zip(axes,arr.shape,strict=True)):
        if axis in plane:
            start,stop=limits[axis]
            key.append(slice(start,stop))
        else:
            start,stop=index,index+1
            key.append(index)
        require(0<=start<stop<=n,"slice or ROI out of range")
        if chunks:
            step=int(chunks[k])
            require(step>0,"invalid chunk size")
            touch*=(stop-1)//step-start//step+1
    if chunks:
        size=math.prod(map(int,chunks))*np.dtype(arr.dtype).itemsize
        require(size<=MAX_CHUNK and touch<=MAX_CHUNKS and touch*size<=MAX_IO,
                "Zarr selection exceeds the chunk or read budget")
    block=np.asarray(arr[tuple(key)])
    if "".join(a for a in axes if a in plane)!=plane:block=block.T
    require(block.shape==(r1-r0,c1-c0),"array window dimensions changed")
    return block,axes

def propose(source,marks,output,*,roi,axes=None,plane="yx",index=None):
    target=local(output)
    require(target.suffix.lower()==".csv","output must be a CSV")
    if target.exists():raise FileExistsError("output already exists")
    require(not target.is_relative_to(local(source)),"output cannot be inside the input array")
    require(len(roi)==4 and all(type(x) is int for x in roi),"four integer ROI limits required")
    left,right=flanks(marks,roi)
    arr,chunks=open_array(source)
    image,axes=window(arr,chunks,axes,plane,index,roi)
    result=restore(image,left,right)
    r0,c0,r1,c1=roi
    rows=[]
    for j,y in enumerate(result.y):
        coords={plane[0]:float(y)+r0,plane[1]:c0+len(left)+j}
        numeric=[coords.get(axis,index) for axis in axes]
        require(r0<=coords[plane[0]]<=r1-1 and np.isfinite(result.affinity[j])
                and np.isfinite(result.alternatives[j]),"nonfinite or out-of-range proposal")
        advice=("manual_no_contrast" if result.state=="no contrast" else
                "inspect_sheet" if result.review[j] else "verify")
        rows.append([*numeric,float(result.affinity[j]),float(result.alternatives[j]),
                     int(result.review[j]),advice])
    require(len(rows)==c1-c0-len(left)-len(right),"incomplete curve")
    with target.open("x",encoding="utf-8",newline="") as dst:
        writer=csv.writer(dst)
        writer.writerow([*axes,"affinity","alternative_drift_px","review","advice"])
        writer.writerows(rows)
    return len(rows),int(result.review.sum()),result.state

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",help="local NPY or exact Zarr array directory")
    p.add_argument("marks",help="JSON left and right [column,row] pairs in section coordinates")
    p.add_argument("output",help="new CSV, in storage axis order")
    p.add_argument("--axes",help="storage axis labels, default yx or zyx")
    p.add_argument("--plane",default="yx",help="vertical then horizontal axis, default yx")
    p.add_argument("--index",type=int,help="3D section on the remaining axis")
    p.add_argument("--roi",type=int,nargs=4,required=True,metavar=("R0","C0","R1","C1"),
                   help="half-open bounds in section coordinates")
    a=p.parse_args(argv)
    try:
        n,flagged,state=propose(**vars(a))
    except (ValueError,OSError,TypeError,OverflowError,RuntimeError,KeyError,IndexError,RecursionError) as exc:
        p.error(str(exc))
    print(f"{state} | {n} gap points | inspect {flagged} flagged points and verify the full path")
    return 0

if __name__=="__main__":raise SystemExit(main())
