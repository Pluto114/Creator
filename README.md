# Creator — Thin-Structure 3D Reconstruction & Local Rod Refinement

**Recovering slender 3D structures (chair legs, wires, metal stands) that modern 3D vision models miss or fracture — with an *"abstain when unsure"* safety gate and a non-destructive Blender workbench.**

[![Download v0.4.0 Add-on](https://img.shields.io/badge/Download_Blender_Add--on-v0.4.0_(.zip)-0D9488?style=for-the-badge&logo=blender&logoColor=white)](https://github.com/Pluto114/Creator/releases/tag/v0.4.0)
[![Project Website](https://img.shields.io/badge/Project_Website-jieruispace.com-0F172A?style=for-the-badge)](https://jieruispace.com)
[![Release Candidate Checks](https://img.shields.io/github/actions/workflow/status/Pluto114/Creator/ci.yml?branch=main&style=for-the-badge&label=CI%20%282%2C763%20Tests%29)](https://github.com/Pluto114/Creator/actions/workflows/ci.yml)

**English** · [简体中文](README.zh-CN.md) · [Download Installer (Releases)](https://github.com/Pluto114/Creator/releases/tag/v0.4.0) · [Reproduce from Scratch](docs/REPRODUCE.md) · [150 Experiment Reports](docs/RESEARCH-INDEX.md)

![Creator Visual Overview](docs/assets/showcase/hero-overview.png)

<sub>**All plots above render unmodified, SHA-256–frozen 3D coordinates** (`plantstand01` & `coatstand01`, default `504` resolution, repeat 0). **Left:** Multi-view calibrated input where slender legs span only ~2–3 pixels. **Center:** Foundation model fracture (`15.8 mm` gap) vs. Creator's continuous recovery. **Right:** Explicit safety abstention on ambiguous multi-rod geometry (`0` fake lines hallucinated) and the interactive Blender 5.2 workbench. ([Raw orthographic control plot](docs/assets/showcase/comparison.png) · [Data provenance](docs/evidence/showcase-source-manifest.json))</sub>

---

## The Core Idea in 30 Seconds

1. **The Blind Spot of 3D Foundation Models:** Modern neural 3D models (such as *Depth Anything 3*) capture coarse room and object layouts impressively from a few photos. However, because images are downsampled for inference, **thin, textureless structures (~1–3 pixels wide) routinely vanish, break into disconnected fragments, or bleed into background walls.**
2. **High-Resolution Local Geometry Recovery:** Rather than retraining a heavyweight network, Creator pairs the foundation model's coarse 3D prediction with **high-resolution RGB edge bands** across calibrated views—associating multi-view observations and screening them with 3D cylinder-contour consistency to recover clean 3D centerlines.
3. **Key Scientific Insight — *"Geometric Consistency ≠ Physical Target Identity"*:** Counterexample experiments revealed a critical trap: **specular highlights and repeating background edges can intersect across views into a mathematically self-consistent *false* 3D line.** To prevent hallucinated geometry, Creator audits every candidate back against its source image bands (*Source-Aware Admission*):
   - **Clear multi-view support** → Repairs the fractured rod and records full cryptographic provenance.
   - **Ambiguous or conflicting views** → **Explicitly abstains** and preserves the unmodified base model output (**zero hallucinated rods**).

---

## Try It Yourself in 60 Seconds (No GPU or Python Setup Needed)

You do **not** need a CUDA GPU, 1.6 GB model weights, or a Python virtual environment to test Creator. The **69 KB Blender Add-on installer** bundles the complete 3D Workbench UI together with **all 32 pre-computed 3D benchmark comparison cases**.

### Downloadable Packages ([GitHub Release `v0.4.0`](https://github.com/Pluto114/Creator/releases/tag/v0.4.0))

| Package | Size | Who It Is For | What Is Inside |
| :--- | :---: | :--- | :--- |
| **[`creator_recon-0.4.0.zip`](https://github.com/Pluto114/Creator/releases/download/v0.4.0/creator_recon-0.4.0.zip)** | **69 KB** | **Everyone (1-minute instant trial)** | Plug-and-play **Blender 5.2 LTS Add-on** + **32 built-in 3D comparison scenes** (*Plant Stand* & *Coat Stand*) |
| **[`reproduction-inputs.zip`](https://github.com/Pluto114/Creator/releases/download/v0.4.0/reproduction-inputs.zip)** | **2.2 MB** | Researchers running full GPU pipeline | Calibrated 5-view `640×480` RGB images, ArUco CAD reference, target click manifests & frozen source increment |

### 3 Steps in Blender

1. **Install the ZIP:** Download **[`creator_recon-0.4.0.zip`](https://github.com/Pluto114/Creator/releases/download/v0.4.0/creator_recon-0.4.0.zip)**. Open **Blender 5.2 LTS** → `Edit` → `Preferences` → `Add-ons` → top-right menu `Install from Disk...` → select the ZIP and check the box to enable **Creator: Thin Structure Reconstruction**.
2. **Import a Built-in 3D Case:** In the 3D Viewport, press `N` to open the right sidebar → click the **Creator** tab → select `plantstand01 / 504 / fine / common / vs base` → click **Import selected example**.
3. **Compare, Keep, or Revert Non-Destructively:**
   - Toggle **Both / Candidate / Control** to inspect the fractured foundation-model output against Creator's repaired 3D centerline from any camera angle.
   - Click **Keep candidate copy** to snapshot the candidate into an independent, editable Blender mesh.
   - Click **Withdraw saved comparison** to cleanly remove the review overlay—any object you manually edited is automatically detected and preserved.
   - *(Tip: Try importing `coatstand01 / 504 / fine / native / vs ransac` as well—its `0`-segment candidate is not a bug, but a live example of Creator's **explicit abstention** on an ambiguous multi-rod target!)*

---

## How It Works Under the Hood

```mermaid
flowchart LR
    A["1. Calibrated Multi-View Input<br/>5 RGB Photos + ArUco Reference<br/>+ 6 Foreground Target Clicks"] --> B["2. Coarse 3D + High-Res Edges<br/>Depth Anything 3 Base Prediction<br/>+ Multi-View RGB Edge & Cylinder Screen"]
    B --> C{"3. Source-Aware Safety Gate<br/>Re-project & Audit Image Bands<br/>(unified_seed_axis)"}
    C -- "Clear Support" --> D["Refined 3D Centerline<br/>+ SHA-256 Provenance Receipt"]
    C -- "Ambiguous / Conflict" --> E["Explicit Abstention<br/>Preserve Original Base (0 Fake Lines)"]
    D --> F["4. Dual-Track Audit & Blender 5.2<br/>Side-by-Side Toggle · Editable Copy<br/>Non-Destructive Withdrawal"]
    E --> F
```

- **Metric Camera Calibration & Minimal Target Hints:** Foundation-model camera poses drift by several centimeters—fatal for millimeter-thin rods. Creator calibrates shared intrinsics and poses from known two-plane ArUco boards (with pre-split training/validation markers) and uses **6 quick clicks across 2 views** (3 points per view) to specify *which* rod the user wants to refine.
- **Multi-View Association & Cylinder-Contour Screening:** 2D edge-band candidates are matched across views (*all-assignment* → *fixed-point* → *joint raw association*) and filtered by physical 3D cylinder-radius consistency across viewing rays.
- **Dual-Track Fair Evaluation (*Anti-Confirmation-Bias Design*):** Comparing dense point clouds against 3D line segments can easily bias metrics. Creator evaluates every output on two separate tracks simultaneously:
  1. **Common Readout Track (`BracketedOccupancyReadout`):** Measures foundation-model point clouds, Creator outputs, and classical *TLS / RANSAC* baselines with the exact same voxel occupancy ruler (`0.0025` fine and `0.005` coarse camera-span scales).
  2. **Native Segment Track:** Audits raw emitted 3D line segments directly for fragment count, missing length, and exact endpoint error in millimeters—so a smooth common readout can never hide a split native segment.

---

## Key Results & Honest Scientific Boundaries

To prevent data leakage or cherry-picking, all **294 method source files and thresholds were SHA-256–frozen** *before* generating unseen synthetic test objects (*Plant Stand* and *Coat Stand*), with ground truth physically isolated from inference workers.

| Dimension | Verified Result | Transparent Boundary / Limitation |
| :--- | :--- | :--- |
| **Determinism & Repeatability** | **48 / 48 bit-identical outputs** across independent `504`-resolution runs (`0` execution errors) | Strict byte equality holds for frozen geometry outputs; worker timing/context logs naturally differ across runs |
| **Local Fracture Recovery** | Closes local thin-leg fracture on *Plant Stand* (`+0.0904` percentage points recall in fine common readout; `100%` within-25 mm precision) | Classical **TLS / RANSAC** baselines on the same candidate pool achieve the same common recall and remain 1-segment continuous in native space |
| **Hallucination Prevention** | **0 false positive rods** across negative controls and ambiguous radial symmetry (*Coat Stand*) | When Creator abstains on *Coat Stand*, native output is empty (`unresolved`) and common output safely falls back to the base model |
| **Endpoint & Resolution Limits** | Full dual-track metrics reported across `144` configurations (`504` × 2 repeats + `756` sensitivity batch) | Partially observed outer leg tips retain **~89 mm endpoint residuals**; `756` resolution causes **12 recall regressions** vs. strong controls, so `504` remains the locked default |
| ** Generalization Scope** | End-to-end photo manifest → supervised GPU worker → Blender import, cancel & crash-safe session restore verified | Validated on controlled synthetic straight rods with calibration boards; **uncalibrated in-the-wild photos and curved/branching topologies are not yet claimed** |

---

## System Architecture & Engineering Scale

Creator is architected as four strictly isolated environments so heavy deep-learning dependencies never pollute Blender's embedded Python and evaluation ground truth never leaks into inference:

```text
Creator/
├── reconstruction/               # 5-layer Python core (contracts → domain → refinement → application → infrastructure)
│                                 # Content-addressed immutable point snapshots, curve patches & Windows Job Object supervisor
├── backends/da3/                 # Isolated Depth Anything 3 (DA3-LARGE-1.1) CUDA inference adapter
├── experiments/                  # Multi-view geometry algorithms, cylinder screening & dual-track evaluation engine
├── blender_addon_versions/0.4.0/ # Blender 5.2 LTS thin-host workbench (manifest prep, live compare, keep copy, withdraw)
├── examples/acceptance/          # 32 SHA-256–bound 3D centerline comparison payloads bundled into the add-on
├── scripts/ & tests/             # Reproducible CLI runners, canonical ZIP builders & 283 automated test suites
└── docs/                         # 150 experiment reports, 21 Architecture Decision Records (ADRs) & reproduction guides
```

- **Automated Verification:** **2,763 automated tests** (`0` failures, `0` skips across 297 release-candidate check stages), unified `ruff` lint + AST verification across all `620` Python source files, and bit-reproducible canonical add-on packaging.
- **Full Research Trail:** Every failed hypothesis—from highlight-induced false axes to mixed point/line readout bias—is preserved in [**150 chronological experiment reports**](docs/RESEARCH-INDEX.md) and [**21 ADRs**](docs/README.md).
- **Project Heritage (`Creator v1`):** Earlier Git history ([commit `353d885`](https://github.com/Pluto114/Creator/tree/353d885)) preserves *Creator v1*, a four-layer **C++17 / OpenGL / GLSL** real-time 3D scene compiler and editor (PBR/IBL rendering, natural-language Scene IR spatial constraint solver, and asynchronous GPU asset pipeline) from which this 3D visual computing research evolved.

---

## Running the Full Python & GPU Pipeline (Optional)

If you want to run CLI checks or recompute tasks from raw inputs locally (Windows + Python 3.11 + `uv` + NVIDIA GPU for DA3 inference):

```powershell
# 1. Load project-isolated cache paths and sync the core package
. .\scripts\Enter-CreatorEnvironment.ps1
uv sync --project reconstruction --locked
uv run --project reconstruction --locked creator status

# 2. Sync the evaluation engine and (optionally) the isolated Depth Anything 3 backend
uv sync --project experiments --locked
uv sync --project backends/da3 --locked --extra inference

# 3. Rebuild the bit-identical Blender 5.2 add-on ZIP from source
python scripts/build_g3_addon_canonical.py --examples examples/acceptance --output dist/creator_recon-0.4.0.zip --version 0.4.0
```

See [**Environment Setup**](docs/environment.md) and [**Full Reproduction Guide**](docs/REPRODUCE.md) for locked dependency hashes and step-by-step photo-task execution.
