# InvRGB+L: Inverse Rendering of Complex Scenes with Unified Color and LiDAR Reflectance Modeling

ICCV 2025.

A 3DGS-based inverse rendering framework for both RGB and LiDAR simulation!
</p>

<p align="center">
    <!-- project -->
    <a href="https://github.com/cxx226/InvRGBL"><img src="https://img.shields.io/badge/Project-Page-FFFACD" height="28"/></a>
    <!-- paper -->
    <a href="https://arxiv.org/pdf/2507.17613">
        <img src='https://img.shields.io/badge/arXiv-Paper-E6E6FA' height="28"/>
    </a>
</p>

<p align="center">
  <img src="docs/imgs/teaser.png" width="100%" style="max-width: 100%; height: auto;" />
</p>

## About

We present InvRGB+L, a novel inverse rendering model that reconstructs large, relightable, and dynamic scenes from a single RGB+LiDAR sequence. 
Conventional inverse graphics methods rely primarily on RGB observations and use LiDAR mainly for geometric information, often resulting in suboptimal material estimates due to visible light interference. 
We find that LiDAR’s intensity values—captured with active illumination in a different spectral range—offer complementary cues for robust material estimation under variable lighting. 
Inspired by this, InvRGB+L~leverages LiDAR intensity cues to overcome challenges inherent in RGB-centric inverse graphics through two key innovations: (1) a novel physics-based LiDAR shading model and (2) RGB–LiDAR material consistency losses. 
The model produces novel-view RGB and LiDAR renderings of urban and indoor scenes and supports relighting, night simulations, and dynamic object insertions—achieving results that surpass current state-of-the-art methods in both scene-level urban inverse rendering and LiDAR simulation.

## 🔄 Update

- [ ] Training code release
- [ ] Data preparation instructions


## 🔨 Installation

Run the following commands to set up the environment:

```shell
# Clone the repository
git clone https://github.com/cxx226/InvRGBL
cd InvRGBL

# Create the environment
conda create -n InvRGBL python=3.9 -y
conda activate InvRGBL
pip install -r requirements.txt
pip install git+https://github.com/nerfstudio-project/gsplat.git@v1.3.0
pip install git+https://github.com/facebookresearch/pytorch3d.git
pip install git+https://github.com/NVlabs/nvdiffrast
pip install ./bvh
```

## 📊 Prepare Data
We conduct our experiments on the Waymo dataset, and the data preparation process is detailed in the following document:

- Waymo: [Data Process Instruction](docs/Waymo.md)


## 🚀 Running
### Training

Dynamic scene:

```shell
export PYTHONPATH=$(pwd)
start_timestep=0 # start frame index for training
end_timestep=50 # end frame index, -1 for the last frame

python tools/train.py \
    --config_file configs/invrgbl.yaml \
    --output_root $output_root \
    --project $project \
    --run_name $expname \
    dataset=waymo/1cams \ #camera number
    data.scene_idx=$scene_idx \
    data.start_timestep=$start_timestep \
    data.end_timestep=$end_timestep
```

Static scene:

```shell
export PYTHONPATH=$(pwd)
start_timestep=0 # start frame index for training
end_timestep=50 # end frame index, -1 for the last frame

python tools/train.py \
    --config_file configs/invrgbl_static.yaml \
    --output_root $output_root \
    --project $project \
    --run_name $expname \
    dataset=waymo/1cams \ #camera number
    data.scene_idx=$scene_idx \
    data.start_timestep=$start_timestep \
    data.end_timestep=$end_timestep
```



## 🙏 Acknowledgments

This repository is built upon [DriveStudio](https://github.com/ziyc/drivestudio).  
We gratefully thank the authors for sharing their excellent codebase.  

## Citation
```
@article{chen2025invrgb+,
  title={InvRGB+L: Inverse Rendering of Complex Scenes with Unified Color and LiDAR Reflectance Modeling},
  author={Chen, Xiaoxue and Chandaka, Bhargav and Lin, Chih-Hao and Zhang, Ya-Qin and Forsyth, David and Zhao, Hao and Wang, Shenlong},
  journal={arXiv preprint arXiv:2507.17613},
  year={2025}
}
```


---

## Innovation Project II — Relightable 3D Gaussian Splatting

We used [InvRGB+L](https://github.com/cxx226/InvRGBL) to reconstruct and relight driving scenes from Waymo data. Our geometry experiments asked whether normals computed from the renderer's own depth could help keep learned Gaussian normals consistent with the reconstructed surface. We adapted the depth-normal objective from [GI-GS](https://arxiv.org/html/2410.02619) and kept the existing GeoWizard prior active.

### Repository and experiment records

The university checkout is on `A100-server1` at `~/y3_sem2/project2/3dgs-relighting`. On December 9, 2026, the two live [GitHub fork](https://github.com/chromics/3dgs-relighting) branches matched the server's committed branch tips. GitHub `main` and server `main` were at `fe33bf5`, which merged the initial pseudo-normal prototype. The server had `experiments/pseudo-normal` checked out at `5b75e2a`, the same commit as that GitHub branch.

The server's working tree also had uncommitted changes in `configs/invrgbl.yaml`, `models/trainers/base.py`, and `models/trainers/pbr.py`. The later fixes and experiment evidence survive in those edits, `train.log`, and the untracked `work_dirs/` tree. Preserve the Git history, working-tree diff, and the run directories before server access ends. For a compact archive, prioritize each run's `config.yaml`, `configs_bk/`, `backup/`, `logs/`, `metrics.json`, `metrics/`, and representative normal, depth, and RGB renders. Keep final checkpoints and videos if you need to inspect or rerender the results. Experiment 2 reused its run directory, so preserve both timestamped logs and evaluation files.

### What we tried

The geometry-stage trainer unprojects rendered depth with the camera intrinsics, computes local surface normals from the cross product of horizontal and vertical tangents, and uses those normals as a detached target. We added an opacity-weighted L1 alignment term and RGB edge-aware total variation (TV). The latter smooths neighboring normals more strongly where pixel colors are similar. The experiments used Waymo scene 023, one camera, a 30,000-step training budget, and a 15,000-step geometry cutoff.

| Run | Change | Cosine near 15k | Full-set PSNR / SSIM / LPIPS |
|---|---|---:|---:|
| PBR reference | Existing pipeline without the pseudo-normal objective | — | 27.787 / 0.9524 / 0.1101 |
| Experiment 1 | Camera-space target with positive Z and TV coefficient 5 | −0.748 | 27.233 / 0.9217 / 0.1969 |
| Experiment 2, May 9 | First completed run under this name. Exact source snapshot unavailable. | −0.765 | 27.181 / 0.9175 / 0.2164 |
| Experiment 2, May 12 | Rotated targets into world space. Kept positive Z and TV coefficient 5. | −0.723 | 27.115 / 0.9177 / 0.2128 |
| Experiment 3 | Kept the world-space rotation, flipped the target to nonpositive camera Z, and reduced the effective TV coefficient to 0.5. | −0.740 | 27.098 / 0.9145 / 0.2178 |

Experiment 3 reached 30,000 steps and produced a final checkpoint, full-set evaluation, and novel-view video. Normal alignment stayed negative after the frame and sign corrections. All pseudo-normal runs scored below the reference on the reported full-set image metrics. The reference and Experiment 1 also differed in LiDAR initialization and the dynamic-region loss schedule, which limits the comparison. The cosine printed at step 30,000 is a retained geometry-stage statistic.

We also had a checkpoint-based nighttime mode in `tools/relight.py` that dims the learned sky and changes the sun direction. The archived runs do not establish spotlight results or whether a local-light implementation made it into the final demonstration.

### Problems we encountered

- The committed prototype applied a cropped mask to a full-resolution normal map, then added a redundant border pad. It also used float opacity in a Boolean operation. The completed experiment snapshots contain fixes for both issues.
- The first implementation compared camera-space pseudo normals with world-space rendered normals. The later snapshots applied camera-to-world rotation and then changed the sign convention. Experiment 3 changed sign and TV together, so its result cannot isolate either effect.
- The trainer added signed cosine and normal variance to the dictionary summed for backpropagation. This can reward anti-alignment and low variance. Its contribution to the observed behavior remains unmeasured.
- The depth target mask uses opacity and pixel validity. It can still admit invalid depth neighbors or span depth discontinuities. The logged normal variance also includes all visible non-sky regions, so it is a coarse diagnostic for collapse.

### Next investigations

1. Move signed cosine and normal variance into logging and check that neither contributes gradients. Run a short matched comparison with and without pseudo-normal supervision.
2. Validate the depth, rotation, and sign conventions on a fronto-parallel plane and a tilted plane at several camera poses. Compare with the pose actually passed into the renderer, including any pose refinement.
3. Filter invalid depth and reject neighborhoods that cross depth discontinuities. Visualize both normal maps and their disagreement before training and near the geometry cutoff.
4. Match initialization, seed, scene, and training schedule across runs. Change rotation/sign, TV weight, and GeoWizard supervision one at a time. Evaluate normals and relighting alongside RGB metrics, then repeat on additional scenes.
