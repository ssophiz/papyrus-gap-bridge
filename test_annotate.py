"""Arithmetic arrays only. No scans, labels, or internet required."""
import csv
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import annotate as cli
from refine import restore
try:
    import zarr
except ImportError:zarr=None

class TestCLI(unittest.TestCase):
    def setUp(self):
        box=TemporaryDirectory()
        self.addCleanup(box.cleanup)
        self.root=Path(box.name)
        self.src=self.root/"image.npy"
        self.anno=self.root/"marks.json"
        self.out=self.root/"path.csv"
        self.roi=(7,9,51,43)
        y,x=np.indices((61,54))
        self.image=(1000*np.exp(-((y-26-1.4*np.sin(.14*x))**2)/3)).astype(np.uint16)
        np.save(self.src,self.image)
        self.marks={"left":[[j,27.25] for j in range(9,15)],
                    "right":[[j,25.25] for j in range(38,43)]}
        self.anno.write_text(json.dumps(self.marks))
        self.ref=restore(self.image[7:51,9:43],[20.25]*6,[18.25]*5)

    def verify(self,axes="yx",plane="yx",source=None):
        output=self.root/(axes+"_"+plane+".csv")
        idx=1 if len(axes)==3 else None
        ans=cli.propose(source or self.src,self.anno,output,roi=self.roi,axes=axes,plane=plane,index=idx)
        self.assertEqual(ans,(23,int(self.ref.review.sum()),self.ref.state))
        with output.open() as src:
            rows=list(csv.DictReader(src))
        self.assertEqual(list(rows[0])[:len(axes)],list(axes))
        self.assertEqual(len(rows),23)
        for j,row in enumerate(rows):
            coords={plane[0]:self.ref.y[j]+7,plane[1]:j+15}
            for key in axes:self.assertEqual(float(row[key]),coords.get(key,1))
            self.assertEqual(int(row["review"]),self.ref.review[j])
            self.assertEqual(float(row["affinity"]),self.ref.affinity[j])
            self.assertEqual(float(row["alternative_drift_px"]),self.ref.alternatives[j])

    def stack(self,axes,plane):
        src=np.stack([self.image*0,self.image,self.image*0])
        source=next(x for x in axes if x not in plane)+plane
        return src.transpose([source.index(c) for c in axes])

    def test_npy_2d_and_transposed(self):
        self.verify()
        np.save(self.src,self.image.T)
        self.verify("xy")

    def test_all_3d_planes_and_permutations(self):
        for axes in map("".join,itertools.permutations("zyx")):
            for plane in map("".join,itertools.permutations("zyx",2)):
                np.save(self.src,self.stack(axes,plane))
                self.verify(axes,plane)

    @unittest.skipIf(zarr is None,"requires Zarr 3")
    def test_ome_zarr_v2_v3(self):
        for v,axes,plane in [(2,"zyx","yx"),(3,"xzy","zx")]:
            folder=self.root/f"scan{v}.ome.zarr"
            group=zarr.open_group(str(folder),mode="w",zarr_format=v)
            group.create_array("0",data=self.stack(axes,plane),chunks=(3,15,21))
            self.verify(axes,plane,folder/"0")
            with self.assertRaises(ValueError):cli.open_array(folder)

    def test_only_slice_requested(self):
        class Fake:
            ndim=3
            dtype=np.dtype("uint16")
            shape=(100000,100000,100000)
            calls=[]
            def __getitem__(self,key):
                self.calls.append(key)
                return np.zeros((44,34))
        f=Fake()
        cli.window(f,(1,32,32),"zyx","yx",3,self.roi)
        self.assertEqual(f.calls,[(3,slice(7,51),slice(9,43))])
        for chunks in [(1,32000,32000),(1,1,1)]:
            with self.assertRaises(ValueError):
                cli.window(f,chunks,"zyx","yx",3,(1,3,512,512))
        self.assertEqual(len(f.calls),1)

    def test_cli_no_contrast(self):
        np.save(self.src,np.zeros((3,61,54)))
        proc=subprocess.run([sys.executable,"-B",str(Path(cli.__file__).resolve()),str(self.src),str(self.anno),
            str(self.out),"--roi","7","9","51","43","--index","1"],capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertIn("no contrast",proc.stdout)
        self.assertEqual(self.out.read_text().count("manual_no_contrast"),23)

    def test_no_overwrite(self):
        self.out.write_text("preserve")
        with self.assertRaises(FileExistsError):
            cli.propose(self.src,self.anno,self.out,roi=self.roi)
        self.assertEqual(self.out.read_text(),"preserve")

    def test_invalid_geometry_and_non_numeric(self):
        for extra in [{"plane":"xx"},{"index":0},{"axes":"zyx"},{"plane":"zx"}]:
            with self.assertRaises(ValueError):
                cli.propose(self.src,self.anno,self.out,roi=self.roi,**extra)
        for shape in [(7,9,70,43),(7,9,14,43),(7,9,530,43),(7,9,51,20)]:
            with self.assertRaises(ValueError):cli.propose(self.src,self.anno,self.out,roi=shape)
        for a in [np.array(["bad"]),np.zeros((10,12),complex),np.array([None],object),self.image*np.nan]:
            np.save(self.src,a)
            with self.assertRaises(ValueError):cli.propose(self.src,self.anno,self.out,roi=self.roi)
        self.assertFalse(self.out.exists())

    def test_bad_marks_and_size_limits(self):
        with patch.object(cli,"MAX_NPY",100):
            with self.assertRaises(ValueError):cli.open_array(self.src)
        bad=[dict(self.marks,truth=[]),dict(self.marks,left=self.marks["left"][:4]),
             dict(self.marks,left=self.marks["left"][::-1]),dict(self.marks,right=[[38,np.nan]]*5)]
        for s in [*(json.dumps(o) for o in bad)," "*132000,'{"left":[],"left":[],"right":[]}']:
            self.anno.write_text(s)
            with self.assertRaises(ValueError):cli.propose(self.src,self.anno,self.out,roi=self.roi)
        self.assertFalse(self.out.exists())

    def test_no_network_uris(self):
        for p in ["https://example.invalid/file.npy","s3://bucket","//host/share","\\\\host\\share"]:
            with self.assertRaises(ValueError):cli.local(p)

if __name__=="__main__":unittest.main()
