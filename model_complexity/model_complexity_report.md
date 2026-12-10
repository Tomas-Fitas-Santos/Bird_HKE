# Bird_HKE model complexity

## Measurement

The inputs are one FP32 tensor with shape [1, 3, 256, 256] for four bird-head
landmarks. The measured call uses evaluation mode with gradients, autocast,
and TF32 disabled. Input geometry comes from each saved video-evaluation
configuration. Uncertainty heads are disabled for all counts. VHR-BirdPose
FD was originally evaluated with its uncertainty branch enabled. The table
uses its pose-only graph, as requested, which matches the OS/CS settings.
Other included architectures already evaluate with uncertainty disabled.
Values in the table are for one network forward. The
verification JSON also gives the sum of network forwards per video crop
under the evaluated protocol, excluding flip averaging and decoding.
Structured models and RTMPose-M execute original and flipped branches.
The native HRNet-W32 and VHR-BirdPose video path calls the network once
even though the YAML enables flip test for image validation. The external
ViTPose-B and PoseBH-B video paths also execute once. Input channel order
has the same complexity for the evaluated RGB and BGR preprocessing paths.

The scope ends at raw pose-network outputs. It excludes detection, image
preprocessing, crop extraction, coordinate decoding, temporal filtering,
visualization and evaluation metrics. The evaluation graph of PoseBH-B
executes its prototype embedding branch even when video inference reads
only the heatmaps. Its branch compute is included and its prototype
buffer is excluded from parameter totals. Structured auxiliary heads are
kept in the constructed model for strict checkpoint loading and exact
training parameter counts. Forward hooks verify they did not execute.
Frozen parameters come from the model constructors and training recipes.
Each parameter object is counted once, with buffers excluded.

## Counting convention

GMAC and GFLOP use decimal billions. A dense dot-product or recurrence
multiply-accumulate is one MAC and two FLOPs, including the first
accumulate from zero. FLOPs also include estimated scalar arithmetic,
one unit for each listed elementary function or comparison. The scalar
estimates describe reference algorithms. GPU instructions, boundary
optimizations, quantization, kernel padding, memory traffic and latency
are outside this convention.

- Convolution and functional grouped convolution use output elements
  times the product of the weight dimensions after the output channel.
  The dense filter convention includes the nominal padded taps.
  Transposed convolution uses input elements times output channels per
  group times the kernel volume, including scatter taps at the boundary.
  Biases are separate scalar additions. Matrix contractions use the
  observed output elements and contracted dimension. Scalar adds, multiplies
  and reductions are also included when fusion is expressed elementwise.
- Unmasked fused scaled dot-product attention includes QK and AV products,
  one score scaling operation per score, and the stable softmax formula.
  Unfused attention and GAU are observed as their executed tensor operators,
  including the squared-ReLU GAU kernel, residuals and SimCC projections.
- Stable softmax uses 5 times the number of elements minus twice the
  number of rows for max, subtraction, exponential, sum and division.
  Batch normalization uses four scalar operations per affine element
  and two per channel. Layer normalization uses seven per affine element
  and two per row. Non-affine forms omit the corresponding affine work.
  L2 norm uses the square, sum and root, or two operations per input element.
- ReLU uses one comparison. Sigmoid uses four scalar operations, SiLU five,
  and exact GELU five with erf charged as one. Pointwise arithmetic and
  reductions use output sizes and actual reduction lengths. Uniform pool
  estimates use the nominal kernel including padding. Bilinear/bicubic
  kernels count interpolation of sample values and exclude coordinate
  arithmetic. The sort estimate uses n times ceil(log2(row width))
  comparisons and is independent of the actual kernel. Zero-cost data
  rearrangement, indexing, allocation, copies, flips, padding, assignments
  and nearest-neighbor sampling are itemized in the verification JSON.
- Dispatch intercepts standard Mamba projections separately, including
  the linear and direct matrix multiplication calls in the fused autograd
  path. Its causal depthwise CUDA convolution is counted from the
  observed input and weight as B*L*D*K MACs plus optional bias and
  SiLU. MambaVision's two same-padded depthwise convolutions and
  activations are observed as ATen operations. No module-level
  projection or convolution estimate is added over those calls.

## Selective scan

The CUDA entry point is observed without changing its inputs, outputs
or selected backend. Let T = B*L*D, with batch/windows B, sequence length
L and scan inner width D. Let N be the real state dimension from A.
For each element the real recurrence evaluates a = exp(dt*A),
b = dt*B*u, h = a*h + b and y = sum(C*h) + Dskip*u.
There are 2*T*N MACs for state updates and output reduction, plus T
when the D skip is present. There are 4*T*N separate scalar operations
for the three input multiplications and one exponential. Add T for a
delta bias, up to 3*T for thresholded softplus (comparison, exp and
log1p) and 6*T for the optional SiLU output gate and its multiplication.
The softplus count uses the normal branch for every element. Parallel
prefix-scan overhead, tile padding and the CUDA kernel's algebraic
reassociation of input-dependent B/C are outside this algorithmic
work estimate. Observed B/C layouts, per-call dimensions, gates, MACs
and scalar FLOPs are retained in the verification JSON. The same
formula applies for fused and separate Mamba scan calls.

A second observation derives the scan dimensions from registered module
visits before kernel execution. The comparison tests every invocation
for the correct module, B, L, D and N. Sum and Concat-Gate run separate
horizontal forward/reverse and vertical forward/reverse scans. The
former then adds three directional outputs into the first. The latter
normalizes directions, uses a projection and a softmax gate, and reduces
the gated products. These fusion operations are counted by the dispatcher.
MambaViT runs one row-major scan and attention in each hybrid block. MambaVision counts each windowed mixer call
at its actual window batch and state dimensions.

## Cross-validation and limitations

A separate PyTorch profiler forward (`with_flops=True`)
records raw estimates by operator. It primarily covers GEMMs and
2D convolution. The raw total can also include basic pointwise operators. The run uses
CPU-side operator events for the executed model device. The CUDA activity
trace is unnecessary for these shape-based estimates.
The verification JSON lists zero-estimate events, which may be
unaccounted arithmetic in the raw profiler, composite operator names
above profiled children, or data movement. The summed raw estimate
is retained without applying corrections to it. The final count comes
from the dispatch audit, where each execution is classified once. The
report compares the common dot products independently and itemizes
operator estimates outside the shared set. Unrecognized floating-point
operators fail the model and suppress its table numbers.

The primary row uses FD, seed 2026 by default. Archived per-video profiler
outputs provide an independent parameter check where available. Their
structured parameter totals are smaller by the intentionally stripped
auxiliary heads. The legacy profiler defined FLOPs as twice MACs, omitted
scalar operations, and added 9 MACs per state element for selective scan.
The present estimate separates two state/readout MACs from four scalar
operations per state element and puts SiLU and the output gate outside
the MAC subtotal. ViTPose-B's two deterministic bilinear interpolation
matrix products add 62,914,560 MACs that were absent from the legacy
module-hook estimate. The dispatch audit observes both products directly. Configuration signatures
from CS and OS are checked for resolution and architecture differences.
Checkpoint provenance is verified for the profiled scenario by matching
the saved evaluation SHA-256 and strictly loading the original weights.
When explicitly enabled, a missing checkpoint permits an initialized
model measurement, marked provisional throughout the outputs. A
checkpoint hash or state-dict mismatch fails the row even in that mode.

## Reproduction

Run from the repository root in the verified unified runtime described in [comparison_models/UNIFIED_RUNTIME.md](../comparison_models/UNIFIED_RUNTIME.md). Point the trained-model root at the directory containing the evaluated weights. The profiling run reads the saved video-evaluation manifests and configs.

~~~sh
BIRD_HKE_TRAINED_MODELS_ROOT=/path/to/trained_models python Bird_HKE/tools/manuscript_complexity.py --device cuda
~~~

Use the same command with the recorded arguments below to reproduce this particular run. The verified workflow requires all evaluated weights. Use --batch for a relocated evaluation directory and repeat --model to select individual rows.

~~~sh
BIRD_HKE_TRAINED_MODELS_ROOT=/mnt/e/updated_trained_models /home/tomas/miniconda3/envs/mamba/bin/python Bird_HKE/tools/manuscript_complexity.py --device cuda --allow-missing-checkpoints
~~~

Git commit 036f0378ea12154a1a142cf1cd301b628f4aa6f8. PyTorch 2.7.0+cu128. CUDA 12.8. Device NVIDIA GeForce RTX 5060. Scenario FD, seed 2026.

## Comparison

| Model | Trainable Parameters (M) | GFLOPs | GMACs | Status |
|---|---:|---:|---:|---|
| HRNet-W32 | 28.54 | 20.53 | 10.19 | provisional |
| VHR-BirdPose | 107.20 | 205.97 | 102.54 | provisional |
| ViTPose-B | 85.87 | 46.71 | 23.28 | provisional |
| RTMPose-M | 13.14 | 5.10 | 2.51 | provisional |
| PoseBH-B | 94.47 | 55.85 | 27.84 | provisional |
| HRNet-GAU-SimCC | 30.27 | 20.55 | 10.20 | verified |
| HR-MambaVision | 61.47 | 27.45 | 13.63 | verified |
| HR-MambaViT | 53.07 | 73.68 | 36.52 | verified |
| HR-Mamba (Sum) | 32.56 | 24.93 | 12.31 | verified |
| HR-Mamba (Concat-Gate) | 32.83 | 25.49 | 12.58 | verified |

## Per-model verification

### HRNet-W32

- Evidence status provisional. Input [1, 3, 256, 256]. Network forwards per evaluated video crop 1.
- Parameters 28,535,684 trainable, 28,535,684 total, 0 frozen, 0 restricted to training, 0 in identified supervision heads.
- Corrected total 10,191,634,432 MACs and 20,525,216,832 FLOPs, including 141,947,968 separate scalar operations.
- PyTorch raw total 20,387,168,256 FLOPs. Shared dot-product estimates differ by 0 FLOPs (audit minus raw). Operator details all agree.
- Raw estimates by operator are aten::conv2d 20,383,268,864, aten::add 3,899,392.
- FLOPs outside the shared convolution and GEMM checks are aten::add 3,899,392, aten::add_ 11,599,872, aten::batch_norm 101,725,248, aten::conv2d 16,384, aten::relu_ 24,707,072.
- Unhandled audit operators none. Selective scan invocations 0.
- Archived FD video profiler (same pose graph) recorded 28,535,684 trainable parameters, 10,191,634,432 MACs and 20,383,268,864 FLOPs.
- Archived OS video profiler (same pose graph) recorded 28,535,684 trainable parameters, 10,191,634,432 MACs and 20,383,268,864 FLOPs.
- Archived CS video profiler (same pose graph) recorded 28,535,684 trainable parameters, 10,191,634,432 MACs and 20,383,268,864 FLOPs.
- Missing evaluated checkpoint /mnt/e/updated_trained_models/HRNet-W32/FD/seed_2026/model_best.pth. Strict state compatibility and checkpoint hash verification are pending.

### VHR-BirdPose

- Evidence status provisional. Input [1, 3, 256, 256]. Network forwards per evaluated video crop 1.
- Parameters 107,203,548 trainable, 107,203,548 total, 0 frozen, 0 restricted to training, 0 in identified supervision heads.
- Corrected total 102,541,819,904 MACs and 205,974,600,768 FLOPs, including 890,960,960 separate scalar operations.
- PyTorch raw total 202,968,449,024 FLOPs. Shared dot-product estimates differ by 0 FLOPs (audit minus raw). Operator details all agree.
- Raw estimates by operator are aten::conv2d 22,849,519,616, aten::add 19,759,104, aten::addmm 154,417,496,064, aten::mul 12,533,760, aten::bmm 25,669,140,480.
- FLOPs outside the shared convolution and GEMM checks are aten::add 19,759,104, aten::add_ 11,599,872, aten::batch_norm 101,725,248, aten::conv2d 1,458,176, aten::conv_transpose2d 2,148,532,224, aten::gelu 125,829,120, aten::layer_norm 95,447,040, aten::linear 56,549,376, aten::relu_ 24,707,072, aten::scaled_dot_product_attention 26,121,977,856.
- Unhandled audit operators none. Selective scan invocations 0.
- Archived FD video profiler (original graph with uncertainty enabled) recorded 107,214,658 trainable parameters, 102,542,387,200 MACs and 205,084,774,400 FLOPs.
- Archived OS video profiler (same pose graph) recorded 107,203,548 trainable parameters, 102,541,819,904 MACs and 205,083,639,808 FLOPs.
- Archived CS video profiler (same pose graph) recorded 107,203,548 trainable parameters, 102,541,819,904 MACs and 205,083,639,808 FLOPs.
- Missing evaluated checkpoint /mnt/e/updated_trained_models/External_Baselines/VHR-BirdPose/FD/seed_2026/model_best.pth. Strict state compatibility and checkpoint hash verification are pending.

### ViTPose-B

- Evidence status provisional. Input [1, 3, 256, 256]. Network forwards per evaluated video crop 1.
- Parameters 85,871,620 trainable, 85,871,620 total, 0 frozen, 0 restricted to training, 0 in identified supervision heads.
- Corrected total 23,278,387,200 MACs and 46,714,606,080 FLOPs, including 157,831,680 separate scalar operations.
- PyTorch raw total 46,564,245,504 FLOPs. Shared dot-product estimates differ by 0 FLOPs (audit minus raw). Operator details all agree.
- Raw estimates by operator are aten::conv2d 528,482,304, aten::add 5,111,808, aten::addmm 43,486,543,872, aten::mul 2,359,296, aten::bmm 2,441,084,928, aten::mm 100,663,296.
- FLOPs outside the shared convolution and GEMM checks are aten::add 5,111,808, aten::conv2d 212,992, aten::gelu 47,185,920, aten::layer_norm 34,419,200, aten::linear 21,233,664, aten::mul 2,359,296, aten::relu 196,608, aten::softmax 47,112,192.
- Unhandled audit operators none. Selective scan invocations 0.
- Archived FD video profiler (same pose graph) recorded 85,871,620 trainable parameters, 23,215,472,640 MACs and 46,430,945,280 FLOPs.
- Archived OS video profiler (same pose graph) recorded 85,871,620 trainable parameters, 23,215,472,640 MACs and 46,430,945,280 FLOPs.
- Archived CS video profiler (same pose graph) recorded 85,871,620 trainable parameters, 23,215,472,640 MACs and 46,430,945,280 FLOPs.
- Missing evaluated checkpoint /mnt/e/updated_trained_models/External_Baselines/ViTPose-B/FD/seed_2026/model_best.pth. Strict state compatibility and checkpoint hash verification are pending.

### RTMPose-M

- Evidence status provisional. Input [1, 3, 256, 256]. Network forwards per evaluated video crop 2.
- Parameters 13,135,246 trainable, 13,135,246 total, 0 frozen, 0 restricted to training, 0 in identified supervision heads.
- Corrected total 2,512,772,096 MACs and 5,097,346,600 FLOPs, including 71,802,408 separate scalar operations.
- PyTorch raw total 5,027,271,432 FLOPs. Shared dot-product estimates differ by 0 FLOPs (audit minus raw). Operator details all agree.
- Raw estimates by operator are aten::conv2d 5,019,887,616, aten::add 985,088, aten::mul 742,152, aten::mm 5,636,096, aten::bmm 20,480.
- FLOPs outside the shared convolution and GEMM checks are aten::adaptive_avg_pool2d 737,280, aten::add 985,088, aten::batch_norm 27,843,264, aten::clamp 16, aten::conv2d 1,696, aten::div 1,296, aten::hardsigmoid_ 5,760, aten::linalg_vector_norm 2,560, aten::max_pool2d 6,684,672, aten::mul 742,664, aten::relu 16, aten::silu_ 34,798,080, aten::square 16.
- Unhandled audit operators none. Selective scan invocations 0.
- Missing evaluated checkpoint /mnt/e/updated_trained_models/External_Baselines/RTMPose-M/FD/seed_2026/best_birdgaze_PCK_epoch_100.pth. Strict state compatibility and checkpoint hash verification are pending.

### PoseBH-B

- Evidence status provisional. Input [1, 3, 256, 256]. Network forwards per evaluated video crop 1.
- Parameters 94,473,796 trainable, 94,473,796 total, 0 frozen, 0 restricted to training, 4,433,472 in identified supervision heads.
- Corrected total 27,837,595,648 MACs and 55,852,751,744 FLOPs, including 177,560,448 separate scalar operations.
- PyTorch raw total 48,166,731,776 FLOPs. Shared dot-product estimates differ by 0 FLOPs (audit minus raw). Operator details all agree.
- Raw estimates by operator are aten::conv2d 2,256,535,552, aten::add 5,373,952, aten::addmm 43,486,543,872, aten::mul 2,359,296, aten::bmm 2,415,919,104.
- FLOPs outside the shared convolution and GEMM checks are aten::add 5,373,952, aten::batch_norm 13,633,920, aten::conv2d 999,424, aten::conv_transpose2d 7,516,192,768, aten::gelu 47,185,920, aten::layer_norm 34,419,200, aten::linear 21,233,664, aten::mul 2,359,296, aten::relu_ 2,621,440, aten::silu_ 2,621,440, aten::softmax 47,112,192.
- Unhandled audit operators none. Selective scan invocations 0.
- Archived FD video profiler (same pose graph) recorded 94,473,796 trainable parameters, 27,837,595,648 MACs and 55,675,191,296 FLOPs.
- Archived OS video profiler (same pose graph) recorded 94,473,796 trainable parameters, 27,837,595,648 MACs and 55,675,191,296 FLOPs.
- Archived CS video profiler (same pose graph) recorded 94,473,796 trainable parameters, 27,837,595,648 MACs and 55,675,191,296 FLOPs.
- Missing evaluated checkpoint /mnt/e/updated_trained_models/External_Baselines/PoseBH-B/FD/seed_2026/model_best.pth. Strict state compatibility and checkpoint hash verification are pending.

### HRNet-GAU-SimCC

- Evidence status verified. Input [1, 3, 256, 256]. Network forwards per evaluated video crop 2.
- Parameters 30,274,696 trainable, 30,274,696 total, 0 frozen, 514 restricted to training, 514 in identified supervision heads.
- Corrected total 10,202,785,792 MACs and 20,547,618,432 FLOPs, including 142,046,848 separate scalar operations.
- PyTorch raw total 20,409,494,024 FLOPs. Shared dot-product estimates differ by 0 FLOPs (audit minus raw). Operator details all agree.
- Raw estimates by operator are aten::conv2d 20,391,657,472, aten::add 3,901,440, aten::mul 21,000, aten::mm 13,893,632, aten::bmm 20,480.
- FLOPs outside the shared convolution and GEMM checks are aten::add 3,901,440, aten::add_ 11,599,872, aten::batch_norm 101,725,248, aten::clamp_min 8, aten::conv2d 16,384, aten::div 17,424, aten::linalg_vector_norm 34,816, aten::mul 21,512, aten::relu 16, aten::relu_ 24,707,072, aten::silu 23,040, aten::square 16.
- Unhandled audit operators none. Selective scan invocations 0.
- Archived FD video profiler (same pose graph) recorded 30,274,182 trainable parameters, 10,202,785,792 MACs and 20,405,571,584 FLOPs.
- Archived OS video profiler (same pose graph) recorded 30,274,182 trainable parameters, 10,202,785,792 MACs and 20,405,571,584 FLOPs.
- Archived CS video profiler (same pose graph) recorded 30,274,182 trainable parameters, 10,202,785,792 MACs and 20,405,571,584 FLOPs.

### HR-MambaVision

- Evidence status verified. Input [1, 3, 256, 256]. Network forwards per evaluated video crop 2.
- Parameters 61,473,165 trainable, 61,473,165 total, 0 frozen, 1,026 restricted to training, 1,026 in identified supervision heads.
- Corrected total 13,631,754,624 MACs and 27,453,418,640 FLOPs, including 189,909,392 separate scalar operations.
- PyTorch raw total 27,053,956,176 FLOPs. Shared dot-product estimates differ by 208,983,040 FLOPs (audit minus raw). Operator details {'sdpa': 208983040}.
- Raw estimates by operator are aten::conv2d 21,711,241,216, aten::add 5,362,688, aten::mm 511,567,872, aten::addmm 4,824,422,400, aten::mul 1,280,080, aten::bmm 81,920.
- FLOPs outside the shared convolution and GEMM checks are aten::add 5,362,688, aten::add_ 11,599,872, aten::batch_norm 104,260,320, aten::clamp_min 16, aten::conv1d 1,881,600, aten::conv2d 426,048, aten::div 18,560, aten::exp 10,240, aten::gelu 13,568,000, aten::layer_norm 8,787,856, aten::linalg_vector_norm 36,992, aten::linear 4,547,200, aten::mul 1,281,104, aten::neg 10,240, aten::relu 213,056, aten::relu_ 24,707,072, aten::scaled_dot_product_attention 216,804,224, aten::silu 1,614,080, aten::square 64, selective_scan_cuda.fwd 10,976,000.
- Unhandled audit operators none. Selective scan invocations 6.
- PyTorch exposed fused attention events without dot-product estimates. The dispatcher adds both of those products from the query, key and value shapes.
- Archived FD video profiler (same pose graph) recorded 61,472,139 trainable parameters, 13,640,535,424 MACs and 27,281,070,848 FLOPs.
- Archived OS video profiler (same pose graph) recorded 61,472,139 trainable parameters, 13,640,535,424 MACs and 27,281,070,848 FLOPs.
- Archived CS video profiler (same pose graph) recorded 61,472,139 trainable parameters, 13,640,535,424 MACs and 27,281,070,848 FLOPs.
- Selective scans were observed as context.levels.2.blocks.0.mixer [B=1, L=196, D=160, N=8], context.levels.2.blocks.1.mixer [B=1, L=196, D=160, N=8], context.levels.2.blocks.2.mixer [B=1, L=196, D=160, N=8], context.levels.2.blocks.3.mixer [B=1, L=196, D=160, N=8], context.levels.3.blocks.0.mixer [B=1, L=49, D=320, N=8], context.levels.3.blocks.1.mixer [B=1, L=49, D=320, N=8].

### HR-MambaViT

- Evidence status verified. Input [1, 3, 256, 256]. Network forwards per evaluated video crop 2.
- Parameters 53,074,317 trainable, 53,074,317 total, 0 frozen, 1,026 restricted to training, 1,026 in identified supervision heads.
- Corrected total 36,522,729,472 MACs and 73,680,716,064 FLOPs, including 635,257,120 separate scalar operations.
- PyTorch raw total 66,379,662,352 FLOPs. Shared dot-product estimates differ by 6,442,450,944 FLOPs (audit minus raw). Operator details {'sdpa': 6442450944}.
- Raw estimates by operator are aten::conv2d 22,058,893,312, aten::add 9,408,512, aten::mm 15,320,219,648, aten::addmm 28,991,029,248, aten::mul 29,712, aten::bmm 81,920.
- FLOPs outside the shared convolution and GEMM checks are DaoAILab::_causal_conv1d_fwd_cpp 44,040,192, aten::add 9,408,512, aten::add_ 11,599,872, aten::batch_norm 101,725,248, aten::clamp_min 16, aten::conv2d 806,912, aten::div 22,592, aten::exp 49,152, aten::gelu 31,457,280, aten::layer_norm 38,549,504, aten::linalg_vector_norm 45,056, aten::linear 14,155,776, aten::mul 30,736, aten::neg 49,152, aten::relu 64, aten::relu_ 24,707,072, aten::scaled_dot_product_attention 6,593,396,736, aten::silu 46,080, aten::square 64, selective_scan_cuda.fwd 440,401,920.
- Unhandled audit operators none. Selective scan invocations 2.
- PyTorch exposed fused attention events without dot-product estimates. The dispatcher adds both of those products from the query, key and value shapes.
- Archived FD video profiler (same pose graph) recorded 53,073,291 trainable parameters, 36,878,196,736 MACs and 73,756,393,472 FLOPs.
- Archived OS video profiler (same pose graph) recorded 53,073,291 trainable parameters, 36,878,196,736 MACs and 73,756,393,472 FLOPs.
- Archived CS video profiler (same pose graph) recorded 53,073,291 trainable parameters, 36,878,196,736 MACs and 73,756,393,472 FLOPs.
- Selective scans were observed as context.blocks.0.ssm_branch.mamba [B=1, L=1024, D=1536, N=16], context.blocks.1.ssm_branch.mamba [B=1, L=1024, D=1536, N=16].

### HR-Mamba (Sum)

- Evidence status verified. Input [1, 3, 256, 256]. Network forwards per evaluated video crop 2.
- Parameters 32,562,573 trainable, 32,562,573 total, 0 frozen, 1,026 restricted to training, 1,026 in identified supervision heads.
- Corrected total 12,305,866,752 MACs and 24,932,954,400 FLOPs, including 321,220,896 separate scalar operations.
- PyTorch raw total 24,462,312,464 FLOPs. Shared dot-product estimates differ by 0 FLOPs (audit minus raw). Operator details all agree.
- Raw estimates by operator are aten::conv2d 20,947,402,752, aten::mm 3,509,059,584, aten::add 5,738,496, aten::mul 29,712, aten::bmm 81,920.
- FLOPs outside the shared convolution and GEMM checks are DaoAILab::_causal_conv1d_fwd_cpp 29,360,128, aten::add 5,738,496, aten::add_ 11,599,872, aten::batch_norm 101,725,248, aten::clamp_min 16, aten::conv2d 282,624, aten::div 22,592, aten::exp 32,768, aten::layer_norm 9,185,280, aten::linalg_vector_norm 45,056, aten::mul 30,736, aten::neg 32,768, aten::relu 64, aten::relu_ 24,707,072, aten::silu 46,080, aten::square 64, selective_scan_cuda.fwd 293,601,280.
- Unhandled audit operators none. Selective scan invocations 4.
- Archived FD video profiler (same pose graph) recorded 32,561,547 trainable parameters, 12,542,844,928 MACs and 25,085,689,856 FLOPs.
- Archived OS video profiler (same pose graph) recorded 32,561,547 trainable parameters, 12,542,844,928 MACs and 25,085,689,856 FLOPs.
- Archived CS video profiler (same pose graph) recorded 32,561,547 trainable parameters, 12,542,844,928 MACs and 25,085,689,856 FLOPs.
- Selective scans were observed as context.blocks.0.lr.mamba [B=1, L=1024, D=512, N=16], context.blocks.0.rl.mamba [B=1, L=1024, D=512, N=16], context.blocks.0.tb.mamba [B=1, L=1024, D=512, N=16], context.blocks.0.bt.mamba [B=1, L=1024, D=512, N=16].

### HR-Mamba (Concat-Gate)

- Evidence status verified. Input [1, 3, 256, 256]. Network forwards per evaluated video crop 2.
- Parameters 32,831,121 trainable, 32,831,121 total, 0 frozen, 1,026 restricted to training, 1,026 in identified supervision heads.
- Corrected total 12,578,496,512 MACs and 25,487,157,536 FLOPs, including 330,164,512 separate scalar operations.
- PyTorch raw total 25,007,051,792 FLOPs. Shared dot-product estimates differ by 0 FLOPs (audit minus raw). Operator details all agree.
- Raw estimates by operator are aten::conv2d 20,947,402,752, aten::mm 3,509,059,584, aten::add 5,214,208, aten::addmm 545,259,520, aten::mul 33,808, aten::bmm 81,920.
- FLOPs outside the shared convolution and GEMM checks are DaoAILab::_causal_conv1d_fwd_cpp 29,360,128, aten::add 5,214,208, aten::add_ 11,599,872, aten::batch_norm 101,725,248, aten::clamp_min 16, aten::conv2d 282,624, aten::div 22,592, aten::exp 32,768, aten::layer_norm 16,533,504, aten::linalg_vector_norm 45,056, aten::linear 266,240, aten::mul 1,079,312, aten::neg 32,768, aten::relu 64, aten::relu_ 24,707,072, aten::silu 46,080, aten::softmax 18,432, aten::square 64, aten::sum 786,432, selective_scan_cuda.fwd 293,601,280.
- Unhandled audit operators none. Selective scan invocations 4.
- Archived FD video profiler (same pose graph) recorded 32,830,095 trainable parameters, 12,815,474,688 MACs and 25,630,949,376 FLOPs.
- Archived OS video profiler (same pose graph) recorded 32,830,095 trainable parameters, 12,815,474,688 MACs and 25,630,949,376 FLOPs.
- Archived CS video profiler (same pose graph) recorded 32,830,095 trainable parameters, 12,815,474,688 MACs and 25,630,949,376 FLOPs.
- Selective scans were observed as context.blocks.0.lr.mamba [B=1, L=1024, D=512, N=16], context.blocks.0.rl.mamba [B=1, L=1024, D=512, N=16], context.blocks.0.tb.mamba [B=1, L=1024, D=512, N=16], context.blocks.0.bt.mamba [B=1, L=1024, D=512, N=16].
