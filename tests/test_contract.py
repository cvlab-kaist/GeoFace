"""Small synthetic checks; no licensed assets or checkpoints are required."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
import torch
from geoface.data import GeoFaceDataset, load_cameras
from geoface.alignment import alignment_loss
from geoface.uv_correspondence import project_uv_to_latent

class Contracts(unittest.TestCase):

    def test_delta_and_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            Image.new('RGB', (8, 4), (255, 0, 0)).save(p / 'image.png')
            template = np.ones((4, 4, 3), np.float32) * 0.2
            absolute = template + 3
            absolute[0, 0] = 0
            np.save(p / 'template.npy', template)
            np.save(p / 'uv.npy', absolute)
            camera = {'K': [[8, 0, 4], [0, 8, 2], [0, 0, 1]], 'RT': np.eye(4).tolist()}
            cal = {'coordinate_system': 'canonical_mesh', 'extrinsic_convention': 'world_to_camera', 'image_size': [8, 4], 'cameras': {'ref': camera, 'other': camera}}
            (p / 'cameras.json').write_text(json.dumps(cal))
            rec = {'id': 'sample', 'reference': 'ref', 'cameras': 'cameras.json', 'uv_position_map': 'uv.npy', 'views': [{'name': 'other', 'image': 'image.png'}, {'name': 'ref', 'image': 'image.png'}]}
            (p / 'sample.json').write_text(json.dumps(rec))
            ds = GeoFaceDataset(p / 'sample.json', p / 'template.npy', num_targets=1, image_size=4, random_targets=False)
            item = ds[0]
            self.assertTrue(torch.equal(item['delta_uv_position_map'], item['uv_position_map'] - ds.template))
            self.assertAlmostEqual(item['delta_uv_position_map'][0, 0, 0].item(), -0.2, places=6)
            self.assertGreater(item['delta_uv_position_map'].max(), 1)
            self.assertEqual(item['image'].shape, (2, 3, 4, 4))
            self.assertEqual(item['intrinsic'][0, 0, 0], 4)
            self.assertEqual(item['intrinsic'][0, 1, 1], 8)
            cal['coordinate_system'] = 'unknown'
            (p / 'cameras.json').write_text(json.dumps(cal))
            with self.assertRaises(ValueError):
                load_cameras(p / 'cameras.json')

    def test_alignment_backward(self):
        y, x = torch.meshgrid(torch.linspace(-0.3, 0.3, 8), torch.linspace(-0.3, 0.3, 8), indexing='ij')
        uv = torch.stack([x, y, torch.ones_like(x)])[None]
        k = torch.tensor([[8.0, 0, 4], [0, 8, 4], [0, 0, 1]])[None, None].expand(1, 2, 3, 3)
        rt = torch.eye(4)[None, None].expand(1, 2, 4, 4)
        q = torch.randn(1, 2, 12, 4, requires_grad=True)
        key = torch.randn_like(q, requires_grad=True)
        losses = alignment_loss({'q': q, 'k': key}, uv, k, rt, image_size=8, threshold=1.0)
        self.assertTrue(all((torch.isfinite(v) and v > 0 for v in losses)))
        sum(losses).backward()
        self.assertGreater(q.grad.abs().sum(), 0)
        self.assertGreater(key.grad.abs().sum(), 0)

    def test_ba_camera_conversion_preserves_projection(self):
        import subprocess, sys
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            theta = 0.3
            a = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]])
            scale = 1.7
            b = np.array([0.2, -0.1, 0.3])
            old = np.repeat(np.eye(4)[None, :3, :], 3, axis=0)
            old[:, :, 3] = [[0, 0, 2], [1, 0, 2], [0, 1, 2]]
            new = old.copy()
            new[:, :, :3] = old[:, :, :3] @ a.T
            new[:, :, 3] = scale * old[:, :, 3] - new[:, :, :3] @ b
            names = np.array(['v0.png', 'v1.png', 'v2.png'])
            k = np.repeat(np.eye(3)[None], 3, axis=0)
            np.savez(root / 'cameras_ba.npz', extrinsic=old, filenames=names)
            np.savez(root / 'cameras_all.npz', extrinsic=new, filenames=names)
            optimized = old.copy()
            optimized[:, 0, 3] += 0.02
            np.savez(root / 'cameras.npz', extrinsic=optimized, intrinsic=k, filenames=names)
            subprocess.run([sys.executable, 'scripts/export_ba_cameras.py', '--sample', str(root), '--output', str(root / 'out.json')], check=True, capture_output=True)
            cal = load_cameras(root / 'out.json')
            x = np.array([0.2, 0.4, 0.8])
            transformed = scale * a @ x + b
            for i in range(3):
                rt = np.array(cal['cameras'][f'v{i}']['RT'])
                before = optimized[i, :, :3] @ x + optimized[i, :, 3]
                after = rt[:3, :3] @ transformed + rt[:3, 3]
                np.testing.assert_allclose(before / before[2], after / after[2], atol=1e-07)

    def test_negative_projection_is_outside(self):
        uv = torch.tensor([[[-0.01]], [[0.2]], [[1.0]]])
        normals = torch.tensor([[[0.0]], [[0.0]], [[-1.0]]])
        _, fg = project_uv_to_latent(uv, torch.eye(3), torch.eye(4), 8, 2, 2, normals)
        self.assertFalse(fg.any())


class MeshContracts(unittest.TestCase):
    def test_texel_center_coordinates_and_masked_boundary(self):
        from geoface.mesh import sample_vertices
        y,x=np.mgrid[:8,:8]
        field=np.stack([x,y,np.ones_like(x)],-1).astype(float)
        vertices,snapped=sample_vertices(field,np.array([[.5,.5],[.25,.75]]),field)
        np.testing.assert_allclose(vertices,[[3.5,3.5,1],[1.5,5.5,1]])
        self.assertEqual(snapped,0)
        template=field.copy();template[:,0]=0
        vertices,_=sample_vertices(field,np.array([[1/8,.5]]),template)
        np.testing.assert_allclose(vertices,[[1,3.5,1]])

    def test_mesh_topology_and_invalid_map(self):
        from geoface.mesh import export_mesh
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);uv=np.array([[.25,.25],[.75,.25],[.5,.75]])
            np.savez(p/'topology.npz',uv=uv,faces=np.array([[0,1,2]]),position_map_v_axis='down')
            field=np.ones((8,8,3),dtype=float)
            info=export_mesh(field,field,p/'topology.npz',p/'face.ply')
            self.assertEqual(info['vertices'],3)
            self.assertEqual(info['triangles'],1)
            self.assertIn('element face 1',(p/'face.ply').read_text())
            bad=field.copy();bad[0,0,0]=np.nan
            with self.assertRaises(ValueError):export_mesh(bad,field,p/'topology.npz',p/'bad.ply')

if __name__ == '__main__':
    unittest.main()
