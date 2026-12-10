# Additional BirdGaze FD baselines

HRVMamba-Base, RTMPose-L and HRFormer-B use the existing BirdGaze MMEngine
launcher, signed-scale crop transforms, epoch-aligned sample-weighted
gradient accumulation, validation metric and checkpoint hooks. Each baseline
has a dedicated directory under
BIRD_HKE_TRAINED_MODELS_ROOT/External_Baselines/<Model>/FD/seed_2026.
The profiler, video dashboard and earlier experimental recipes are separate
from these training runs.

## Shared experimental conditions

- FD source and COCO export each contain 77,740 training images and 8,821
  validation images. The classes are crown, left eye, right eye and beak tip
  with horizontal permutation [0, 2, 1, 3]. COCO flag 0 masks a missing point
  and flags 1 and 2 both retain training supervision. The local FD exports
  contain zero flag-1 landmarks, so smoke tests cover flag 1 with a controlled
  codec case and real FD missing, zero-scale and negative-scale samples.
- Train from scratch for 100 epochs with seed 2026, RGB 256 × 256 crops,
  physical batch 32 on one GPU as the default and effective batch 64. Lower
  the physical batch before training using BIRD_HKE_FD_MICROBATCH if the
  selected GPU requires it. The allowed options are 32, 16, 8, 4, 2 and 1.
  The launcher records it in the strict resume manifest.
- The BirdGaze crop, flip, scale and rotation transforms match the existing
  RTMPose-M FD adapter. Per-epoch PCK at 0.05 uses the existing bbox
  normalization and selects the best checkpoint. Earlier archived RTMPose-M
  runs evaluated every ten epochs. The current BirdGaze FD config validates
  every epoch. Existing ViTPose-B and PoseBH-B use smaller physical batches
  and their recorded BGR preprocessing. The additional baselines use their
  authors' RGB normalization as requested.
- The MMEngine AMP wrapper retains the existing epoch-boundary accumulation
  rule. SimCC supplies a sample sum and the heatmap loss supplies a batch mean.
  The new wrapper converts the latter to a sample sum before dividing by the
  actual group size. The CUDA checkpoint hook restores CPU byte RNG tensors
  after MMEngine maps the checkpoint to the GPU.
- Baseline smoke runs use real subsets of the existing splits and the normal
  MMEngine training loop. Scored PCK comes from a small subset and is a
  decode/metric check. The disposable runs save an epoch checkpoint and resume
  from it. Definitive training is a separate command.

## Authors' configs and BirdGaze adaptations

| Setting | HRVMamba-Base | RTMPose-L | HRFormer-B |
|---|---|---|---|
| Source | Official HRVMamba COCO 256 × 192 config | Official MMPose RTMPose-L COCO 256 × 192 project config | Official HRFormer-B COCO 256 × 192 pose config |
| Backbone and head | Widths 80/160/320/640, stage modules 1/4/2, two DVSS blocks per branch, ESInB, DSS2D v05_noz using DCNv4 and OFlex, 80-channel heatmap head | CSPNeXt-P5 depth/width 1.0, 1,024 channels, stride 32, 7 × 7 RTMCC kernel, GAU hidden size 256, s 128 and expansion 2 | Widths 78/156/312/624 and heads 2/4/8/16, stage modules 1/4/2, two blocks per branch, 7 × 7 padded windows, convolutional FFN and a 78-channel 1 × 1 heatmap head |
| Representation and decode | MSRA Gaussian heatmaps with sigma 2, masked MSE and the original flip-shift and quarter-pixel decode | Raw Gaussian SimCC with sigma (4.9, 5.66), split 2, KL beta 10, label softmax, original SimCC flip and decode | MSRA Gaussian heatmaps with sigma 2, masked MSE and the original flip-shift and quarter-pixel decode. The current weighted MMPose loss equals the legacy loss for binary masks |
| Square BirdGaze adaptation | Four 64 × 64 heatmaps | An 8 × 8 feature grid and 512 bins per axis for four landmarks | Four 64 × 64 heatmaps with upstream window padding |
| Optimizer | AdamW, betas (0.9, 0.999), WD 0.01, relative-position bias excluded from decay when present | AdamW, WD 0.05, norm and bias decay exemptions, gradient clip 35, EMA momentum 0.0002 with buffers | AdamW, betas (0.9, 0.999), WD 0.01, relative-position bias excluded from decay |
| Learning rate | Official 5e-4, explicitly scaled 64/256 to 1.25e-4 using its declared reference batch | Official 4e-3, explicitly scaled 64/1024 to 2.5e-4 using the declared reference batch | Official 5e-4, scaled 64/256 to 1.25e-4 using a documented comparison assumption of eight GPUs at the upstream 32 images per GPU |
| Duration and warm-up | 210 → 100 epochs, 500 warm-up updates from 0.001×, milestone epochs 170/200 → 81/95 | 420 → 100 epochs, 1,000 warm-up updates from 1e-5×, half-run cosine from epoch 50 to 100, floor 0.05× | 210 → 100 epochs, 500 warm-up updates from 0.001×, milestone epochs 170/200 → 81/95 |
| Regularization | Official 0.2 drop path and dynamic FP16 scaling | Official HSV, blur, median blur and coarse dropout. The last 30/420 epochs become the last seven of 100, with coarse-dropout probability falling from 1.0 to 0.5. Both stages keep the shared BirdGaze geometric augmentation | Official 0.2 drop path and dynamic FP16 scaling |
| Initialization | Remove the ImageNet checkpoint override and use the upstream constructor's scratch initialization | Remove pretrained CSPNeXt initialization, use single-GPU BN instead of SyncBN and keep the MMPose CSPNeXt implementation | Use the official HRT scratch initializer and the equivalent MMPose heatmap head without deconvolution |

The upstream HRVMamba config label says 8×32 and declares auto-scale reference
256, although the checked-in loader value is 64 per worker. The BirdGaze
learning rate uses the declared reference batch. The RTMPose-L config
similarly declares reference batch 1,024 while its loader value is 256 per
worker. Linear scaling uses the declared base and is applied once to the
effective batch. MMEngine's per-iteration warm-up uses the number of
microbatches per optimizer update to set the corresponding duration.
Person-specific half-body augmentation and COCO detection boxes are replaced
by the shared BirdGaze geometric protocol.

Pinned upstream sources and their license notices stay in the local
external checkouts. The compatibility adapters leave the upstream model math
and CUDA implementation intact. The released HRVMamba pose module supplies
NHWC to the released DCNv4 wrapper, whose implementation accepts flattened
spatial tokens. The adapter reshapes at that interface and back to NHWC
with the same height and width. A packaging adapter also removes the
unused FlashDeformAttn import, which rejects newer GPU capabilities
before DCNv4 can load. For the 40-group stage, the unmodified backward
selector requested 1,280 threads in a CUDA block. The setup adapter chooses
a supported per-thread vector width when that one-point launch exceeds the
CUDA limit. The compiled DCNv4 forward and backward kernels are unchanged.

- [HRVMamba COCO source at 7222bc4](https://github.com/zhanghao5201/HRVMamba/blob/7222bc4ffab5541f3fe3d95b03e300ba4ff6dab2/pose_estimation/configs/cocofinal/td-hm_hrvmamba_base_8xb32-210e_coco-256x192.py)
- [VMamba OFlex build source at 2ed52ea](https://github.com/MzeroMiko/VMamba/tree/2ed52ead062a51a64521ed3871d52914bf532876/kernels/selective_scan)
- [RTMPose-L COCO source at 759b39c](https://github.com/open-mmlab/mmpose/blob/759b39c13fea6ba094afc1fa932f51dc1b11cbf9/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-l_8xb256-420e_coco-256x192.py)
- [HRFormer-B COCO source at 1245b88](https://github.com/HRNet/HRFormer/blob/1245b88b5824fbd8cdb358b5ee909a4e537a2ef5/pose/configs/top_down/hrt/coco/hrt_base_coco_256x192.py)

## Training readiness

The local smoke environment used WSL, an RTX 5060, PyTorch 2.7.0+cu128,
CUDA 12.8, MMCV 2.2.0 and MMEngine 0.10.7.

| Item | HRVMamba-Base | RTMPose-L | HRFormer-B |
|---|---|---|---|
| Official architecture and four-keypoint 256 � 256 path | Verified | Verified | Verified |
| Official training recipe adapted | Yes | Yes | Yes |
| Dependencies verified locally | DCNv4, Triton and OFlex | Existing MMPose plus isolated Albumentations 1.3.1 | Existing MMPose and upstream HRT |
| Actual-FD training smoke | Passed, three optimizer updates | Passed, three optimizer updates | Passed, three optimizer updates |
| Validation and PCK | Passed | Passed | Passed |
| Epoch checkpoint and resume | Passed | Passed | Passed |
| FP16 AMP | Passed, including finite gradients through DCNv4 and OFlex | Passed | Passed |
| Physical batch tested locally | 2 | 4 | 2 |
| Configured accumulation at tested batch | 32 | 16 | 32 |
| Default physical batch and accumulation | 32 � 2 | 32 � 2 | 32 � 2 |
| Ready for Cluster 2 training | Target-GPU install and smoke pending | Target-GPU smoke pending | Target-GPU smoke pending |

The local subsets exercise epoch-tail accumulation. At the configured
physical batch of 32 the cluster smoke uses 65 training examples to exercise
both a full 64-image group and a one-image tail. HRVMamba's independent
OFlex test also verified nonzero backward gradients for every scan input in
FP16. Zero-initialized DCNv4 modulation can produce a finite zero state
gradient in the first scratch updates. The training probe checks that the
scan state gradient is present and finite.

RTMPose-M passed a real-FD forward/backward regression with its original
768-channel FP32 configuration. The focused regression suite passed 49
tests. Two pre-existing repository assertions were reproduced from the
parent commit and excluded from that count. They concern the number of
native experiment YAMLs and the presence of the RTMPose video adapter's
existing import. The three new training preflights and launcher dry runs
created no definitive training runs.

## CERENA Cluster 2

The last recorded repository is ~/pose_estimation_clean/Bird_HKE and the
last recorded tmux session is birdhke-train. Local DNS did not resolve
cerena-cluster2, so the current checkout, environment paths and GPU
occupancy require a check on Cluster 2. Use a checkout containing the
additional-baselines commit and inspect the GPU process list before choosing
device IDs. Install HRVMamba's CUDA extensions on the intended GPU
architecture, using the matching CUDA 12.8 compiler. RTMPose-L and HRVMamba
install their extra packages into separate child environments of the
verified RTMPose-compatible environment. HRFormer reuses that environment.

### Prepare and test

~~~bash
cd ~/pose_estimation_clean/Bird_HKE
git log -1 --oneline
tmux list-sessions
conda env list
nvidia-smi --query-gpu=index,name,memory.free --format=csv
nvidia-smi

conda activate bird_hke-cu128  # use the verified RTMPose-compatible prefix on Cluster 2
export BIRD_HKE_BASE_PYTHON="$(command -v python)"
export COMPARISON_CLI_PYTHON="$BIRD_HKE_BASE_PYTHON"
export BIRD_HKE_TRAINED_MODELS_ROOT=/path/to/updated_trained_models
export BIRDGAZE_DATASET_ROOT="$PWD/BirdGaze_v2/BirdGaze_Full_Dataset"
test -f "$BIRDGAZE_DATASET_ROOT/annot/train.json"
test -f "$BIRDGAZE_DATASET_ROOT/annot/val.json"
test -f comparison_models/generated/FD/train_coco.json
test -f comparison_models/generated/FD/val_coco.json
~~~

If the FD export is missing, generate it using the existing converter and
the above dataset root.

~~~bash
python -m comparison_models.common.birdgaze.conversion --scenario FD \
    --dataset-root "$BIRDGAZE_DATASET_ROOT"
~~~

Enter the free GPU indices from the inventory. RTMPose-L can be installed
and tested independently of HRVMamba. HRFormer should be queued after one
of the priority runs completes.

~~~bash
read -rp 'Free GPU for HRVMamba: ' HRVM_GPU
read -rp 'Free GPU for RTMPose-L: ' RTML_GPU
test "$HRVM_GPU" != "$RTML_GPU"

bash comparison_models/scripts/setup_rtmpose_l.sh
CUDA_VISIBLE_DEVICES="$RTML_GPU" BIRD_HKE_FD_MICROBATCH=32 \
    python -m comparison_models.cli test --model rtmpose-l --scenario FD

CUDA_VISIBLE_DEVICES="$HRVM_GPU" bash comparison_models/scripts/setup_hrvmamba.sh
CUDA_VISIBLE_DEVICES="$HRVM_GPU" BIRD_HKE_FD_MICROBATCH=32 \
    python -m comparison_models.cli test --model hrvmamba-base --scenario FD
~~~

If a physical batch 32 preflight exceeds available memory, rerun it with
16, 8, 4 or 2. Use that same model-specific value for its definitive run and
subsequent resumes. Each launcher preflight uses the physical batch you
provide and a small set of real examples.

### Start or resume after passing the cluster smoke

~~~bash
export BIRD_HKE_FD_MICROBATCH=32
bash comparison_models/scripts/run_definitive_training.sh --dry-run \
    "$HRVM_GPU=hrvmamba-base:FD" "$RTML_GPU=rtmpose-l:FD"
bash comparison_models/scripts/run_definitive_training.sh --session birdhke-train \
    "$HRVM_GPU=hrvmamba-base:FD" "$RTML_GPU=rtmpose-l:FD"
~~~

For different physical batches, open separate tmux windows and use each
model's selected batch and GPU. These are the individual start commands.

~~~bash
CUDA_VISIBLE_DEVICES="$HRVM_GPU" BIRD_HKE_FD_MICROBATCH=32 \
    python -m comparison_models.cli train --model hrvmamba-base --scenario FD
CUDA_VISIBLE_DEVICES="$RTML_GPU" BIRD_HKE_FD_MICROBATCH=32 \
    python -m comparison_models.cli train --model rtmpose-l --scenario FD
~~~

Once one of the priority jobs has finished:

~~~bash
read -rp 'Now free GPU for HRFormer: ' HRF_GPU
bash comparison_models/scripts/setup_hrformer.sh
CUDA_VISIBLE_DEVICES="$HRF_GPU" BIRD_HKE_FD_MICROBATCH=32 \
    python -m comparison_models.cli test --model hrformer-b --scenario FD
bash comparison_models/scripts/run_definitive_training.sh --session birdhke-train \
    "$HRF_GPU=hrformer-b:FD"
~~~

To resume an interrupted model, use only its corresponding command and
substitute the physical batch recorded by its original start:

~~~bash
CUDA_VISIBLE_DEVICES="$HRVM_GPU" BIRD_HKE_FD_MICROBATCH=32 \
    python -m comparison_models.cli resume --model hrvmamba-base --scenario FD
CUDA_VISIBLE_DEVICES="$RTML_GPU" BIRD_HKE_FD_MICROBATCH=32 \
    python -m comparison_models.cli resume --model rtmpose-l --scenario FD
CUDA_VISIBLE_DEVICES="$HRF_GPU" BIRD_HKE_FD_MICROBATCH=32 \
    python -m comparison_models.cli resume --model hrformer-b --scenario FD
~~~

The latest epoch checkpoint includes optimizer, scheduler, scaler and RNG
state. Use the existing selection under best_birdgaze_PCK_epoch_*.pth for
inference and the existing last_checkpoint pointer for resume. The
load_inference_model function in comparison_models.additional_baselines
loads this model state strictly in its own runtime. The resulting MMPose
estimator accepts the same cropped pose inputs and landmark metadata used
by the training validation path.
