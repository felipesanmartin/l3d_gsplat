import json
import os
from typing import Any, Dict, List, Optional

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from plyfile import PlyData

C0 = 0.28209479177387814


def fetchPly(path):
    plydata = PlyData.read(path)
    # print(plydata)
    vertices = plydata["vertex"]
    positions = np.vstack([vertices["x"], vertices["y"], vertices["z"]]).T
    colors = np.vstack([vertices["f_dc_2"], vertices["f_dc_1"], vertices["f_dc_0"]]).T
    colors = 0.5 + C0 * colors
    try:
        normals = np.vstack([vertices["nx"], vertices["ny"], vertices["nz"]]).T
    except:
        normals = np.zeros_like(positions)
    return positions, colors, normals


class Parser:
    """Custom parser."""

    def __init__(
        self,
        data_dir: str,
        factor: int = 1,
        normalize: bool = False,
        test_every: int = 8,
        train_cams: Optional[List[str]] = None,
        verbose: bool = True,
    ):
        self.data_dir = data_dir
        self.factor = factor
        self.normalize = normalize
        self.test_every = test_every
        self.train_cams_config = train_cams

        # Extract extrinsic matrices in world-to-camera format.

        # Up 1 directory from the data_path to find the camera file
        camera_path = os.path.join(
            os.path.dirname(data_dir),
            "plush_360_camera_params.json",
        )
        cam_params = json.load(open(camera_path))

        K = np.array(cam_params["intrinsics"])

        w2c_mats = []
        camera_ids = []
        Ks_dict = dict()
        imsize_dict = dict()  # width, height
        image_dict = dict()
        mask_dict = dict()

        cap = cv2.VideoCapture(data_dir)

        frame_id = 0
        while True:
            success, image = cap.read()
            if not success:
                break

            camera_id = f"{2 * frame_id:03d}"
            camera_ids.append(camera_id)

            w2c = np.array(cam_params["world_2_cam"][camera_id])
            w2c_mats.append(w2c)

            Ks_dict[camera_id] = K
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_dict[camera_id] = image.astype(np.float32)
            imsize_dict[camera_id] = (image.shape[1], image.shape[0])  # width, height

            # Get mask as pixel values where image is not white
            mask = np.any(image < 235, axis=-1).astype(np.float32)
            mask_dict[camera_id] = mask
            frame_id += 1

        if verbose:
            print(
                f"[Parser] {len(w2c_mats)} images, taken by {len(set(camera_ids))} cameras."
            )

        w2c_mats = np.stack(w2c_mats, axis=0)

        # Convert extrinsics to camera-to-world.
        camtoworlds = np.linalg.inv(w2c_mats)

        image_names = camera_ids.copy()

        # Previous Nerf results were generated with images sorted by filename,
        # ensure metrics are reported on the same test set.
        inds = np.argsort(image_names)
        image_names = [image_names[i] for i in inds]
        camtoworlds = camtoworlds[inds]
        camera_ids = [camera_ids[i] for i in inds]

        # Read visual hull points.
        points_path = os.path.join(os.path.dirname(data_dir), "plush.ply")
        if os.path.isfile(points_path):
            points, colors, _ = fetchPly(points_path)
            colors = colors.astype(np.float32) * 255.0
            if verbose:
                print(f"[Parser] Loaded {points.shape[0]} visual hull points.")
        else:
            if verbose:
                print(f"[Parser] No visual hull points found.")
            points = None
            colors = None

        self.image_names = image_names  # List[str], (num_images,)
        self.camtoworlds = camtoworlds  # np.ndarray, (num_images, 4, 4)
        self.camera_ids = camera_ids  # List[int], (num_images,)
        self.Ks_dict = Ks_dict  # Dict of camera_id -> K
        self.imsize_dict = imsize_dict  # Dict of camera_id -> (width, height)
        self.mask_dict = mask_dict  # Dict of camera_id -> mask
        self.points = points  # np.ndarray, (num_points, 3)
        self.points_rgb = colors  # np.ndarray, (num_points, 3)
        self.image_dict = image_dict  # Dict of camera_id -> image

        # size of the scene measured by cameras
        camera_locations = camtoworlds[:, :3, 3]
        scene_center = np.mean(camera_locations, axis=0)
        dists = np.linalg.norm(camera_locations - scene_center, axis=1)
        self.scene_scale = np.max(dists)

        if verbose:
            print(f"Scene center: {scene_center}, scale: {self.scene_scale}")

        indices = np.arange(len(self.image_names))
        if self.train_cams_config is None:
            self.train_cams = indices[indices % self.test_every != 0]
            self.val_cams = indices[indices % self.test_every == 0]
            if verbose:
                print(f"Using {len(self.train_cams)} training cameras by default.")
        elif self.train_cams_config[0] == "rand":
            N = (
                int(self.train_cams_config[1])
                if len(self.train_cams_config) > 1
                else len(indices) // 2
            )
            if N > len(indices):
                print(
                    f"Warning: Requested {N} training cameras, but only {len(indices)} available."
                )
                N = len(indices)
            self.train_cams = np.random.choice(indices, size=N, replace=False).tolist()
            if verbose:
                print(f"Randomly selected {N} training cameras.")
            self.val_cams = list(set(indices) - set(self.train_cams))
        elif self.train_cams_config[0] == "all":
            self.train_cams = indices
            self.val_cams = indices
            if verbose:
                print(f"Using all {len(self.train_cams)} cameras for training.")
        else:
            self.train_cams = []
            for i, cam in enumerate(self.camera_ids):
                if cam[-2:] in self.train_cams_config:
                    self.train_cams.append(i)
            self.val_cams = [i for i in indices if i not in self.train_cams]
            if verbose:
                print(f"Using {len(self.train_cams)} training cameras from config.")
        # DEBUG
        # self.val_cams = indices


class Dataset:
    """A simple dataset class."""

    def __init__(
        self,
        parser: Parser,
        split: str = "train",
        patch_size: Optional[int] = None,
        load_depths: bool = False,
    ):
        self.parser = parser
        self.split = split
        self.patch_size = patch_size
        self.load_depths = load_depths

        if split == "train":
            self.indices = self.parser.train_cams
        else:
            self.indices = self.parser.val_cams

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, Any]:
        index = self.indices[item]
        camera_id = self.parser.camera_ids[index]
        K = self.parser.Ks_dict[camera_id].copy()  # undistorted K
        camtoworlds = self.parser.camtoworlds[index]
        image = self.parser.image_dict[camera_id]  # (H, W, 3), float32
        mask = self.parser.mask_dict[camera_id]  # (H, W), float32

        if self.patch_size is not None:
            # Random crop.
            h, w = image.shape[:2]
            x = np.random.randint(0, max(w - self.patch_size, 1))
            y = np.random.randint(0, max(h - self.patch_size, 1))
            image = image[y : y + self.patch_size, x : x + self.patch_size]
            K[0, 2] -= x
            K[1, 2] -= y

        data = {
            "K": torch.from_numpy(K).float(),
            "camtoworld": torch.from_numpy(camtoworlds).float(),
            "image": torch.from_numpy(image).float(),
            "image_id": item,  # the index of the image in the dataset
        }
        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()

        return data
