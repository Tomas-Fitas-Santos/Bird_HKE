from yacs.config import CfgNode as CN
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from model_paths import resolve_config_path

_C = CN()

_C.OUTPUT_DIR = ''
_C.LOG_DIR = ''
_C.CKPT_DIR = ''
_C.CKPT_FILE = ''
_C.GPUS = (0,)
_C.WORKERS = 4
_C.PRINT_FREQ = 20
_C.RESUME_FROM_CKPT = False
_C.PIN_MEMORY = True
_C.RANK = 0

# Opt-in execution improvements. Legacy YAMLs retain the old training path.
_C.PERFORMANCE = CN()
_C.PERFORMANCE.AMP_DTYPE = 'fp32'  # fp32 or bf16
_C.PERFORMANCE.GPU_METRICS = False
_C.PERFORMANCE.FUSED_ADAMW = False
_C.PERFORMANCE.SET_TO_NONE = True
_C.PERFORMANCE.FAST_VALIDATION = False
_C.PERFORMANCE.SAMPLE_WEIGHTED_ACCUMULATION = False

_C.DATALOADER = CN()
_C.DATALOADER.PERSISTENT_WORKERS = False
_C.DATALOADER.PREFETCH_FACTOR = 2
_C.DATALOADER.OPENCV_THREADS = 0  # 0 preserves OpenCV default

_C.CACHE = CN()
_C.CACHE.MODE = 'off'  # off, jpeg (original bytes), decoded (uint8 BGR)
_C.CACHE.ROOT = ''
_C.CACHE.MAX_GB = 24.0
_C.CACHE.VERIFY_INTEGRITY = True

_C.EMA = CN()
_C.EMA.ENABLED = False
_C.EMA.DECAY = 0.9998

# Reproducibility controls shared by every training configuration. A single
# seed drives Python, NumPy, PyTorch, CUDA, and DataLoader worker randomness.
_C.REPRODUCIBILITY = CN()
_C.REPRODUCIBILITY.PROTOCOL = 'bird_hke_repro_v2'
_C.REPRODUCIBILITY.SEED = 2026
_C.REPRODUCIBILITY.STRICT = True
_C.REPRODUCIBILITY.USE_DETERMINISTIC_ALGORITHMS = True
_C.REPRODUCIBILITY.WARN_ONLY = False
_C.REPRODUCIBILITY.ALLOW_TF32 = False
_C.REPRODUCIBILITY.MATMUL_PRECISION = 'highest'

# Cudnn related params
_C.CUDNN = CN()
_C.CUDNN.BENCHMARK = False
_C.CUDNN.DETERMINISTIC = True
_C.CUDNN.ENABLED = True

# common params for NETWORK
_C.MODEL = CN()
_C.MODEL.NAME = 'pose_hrnet'
_C.MODEL.INIT_WEIGHTS = True
_C.MODEL.PRETRAINED = ''
_C.MODEL.NUM_JOINTS = 4
_C.MODEL.TAG_PER_JOINT = True
_C.MODEL.TARGET_TYPE = 'gaussian'
_C.MODEL.IMAGE_SIZE = [256, 256]  # width * height, ex: 192 * 256
_C.MODEL.HEATMAP_SIZE = [64, 64]  # width * height, ex: 24 * 32
_C.MODEL.SIGMA = 2
_C.MODEL.EXTRA = CN(new_allowed=True)

# Separate, opt-in architecture family; historical heatmap checkpoints are
# never loaded into the new models.
_C.MODEL.STRUCTURED = CN()
_C.MODEL.STRUCTURED.ENABLED = False
_C.MODEL.STRUCTURED.VARIANT = 'local'  # local, cg, sum, vit, vision
_C.MODEL.STRUCTURED.TOKEN_DIM = 256
_C.MODEL.STRUCTURED.ATTENTION_DIM = 128
_C.MODEL.STRUCTURED.EXPANSION = 2
_C.MODEL.STRUCTURED.PURE_EMBED_DIM = 256
_C.MODEL.STRUCTURED.LOCAL_WEIGHT = 1.0  # nominal weight; zero disables objective
_C.MODEL.STRUCTURED.STRUCT_WEIGHT = 1.0
_C.MODEL.STRUCTURED.SMOOTH_L1_BETA = 1.0
_C.MODEL.STRUCTURED.SIMCC_SPLIT = 2.0
_C.MODEL.STRUCTURED.SIMCC_SIGMA = 5.66
_C.MODEL.STRUCTURED.SIMCC_BETA = 10.0
_C.MODEL.STRUCTURED.SIMCC_LABEL_BETA = 10.0
_C.MODEL.STRUCTURED.BALANCE = CN()
_C.MODEL.STRUCTURED.BALANCE.ENABLED = False
_C.MODEL.STRUCTURED.BALANCE.INTERVAL = 10
_C.MODEL.STRUCTURED.BALANCE.EMA_DECAY = 0.9
_C.MODEL.STRUCTURED.BALANCE.RELAXATION = 0.8
_C.MODEL.STRUCTURED.BALANCE.MIN_WEIGHT = 0.05
_C.MODEL.STRUCTURED.BALANCE.MAX_WEIGHT = 5.0
_C.MODEL.STRUCTURED.BALANCE.EPS = 1e-8

_C.LOSS = CN()
_C.LOSS.USE_OHKM = False
_C.LOSS.TOPK = 8
_C.LOSS.USE_TARGET_WEIGHT = True
_C.LOSS.USE_DIFFERENT_JOINTS_WEIGHT = False
_C.LOSS.USE_FOCAL = False
_C.LOSS.FOCAL_ALPHA = 2.0
_C.LOSS.FOCAL_BETA = 4.0
_C.LOSS.FOCAL_WEIGHT = 1.0
_C.LOSS.MSE_WEIGHT = 1.0

# Optional, passive keypoint uncertainty modelling.  Enabling it adds detached
# auxiliary outputs but does not change pose inputs, pose MSE, pose gradients,
# or coordinate decoding.
_C.UNCERTAINTY = CN()
_C.UNCERTAINTY.ENABLED = False
_C.UNCERTAINTY.DISTRIBUTION = 'softmax'  # 'softmax' or 'sparsemax'
_C.UNCERTAINTY.TEMPERATURE = 1.0
_C.UNCERTAINTY.HEAD_HIDDEN_CHANNELS = 128
_C.UNCERTAINTY.JOINT_EMBED_DIM = 16
_C.UNCERTAINTY.HEAD_DROPOUT = 0.0
_C.UNCERTAINTY.RELIABILITY_GRADIENT_TO_BACKBONE = False

# The quality output predicts whether the unchanged pose estimate is correct
# under the same PCK threshold used by core.evaluate.accuracy.
_C.UNCERTAINTY.QUALITY_PCK_THRESHOLD = 0.5
_C.UNCERTAINTY.EVALUATION_SIMILARITY_SIGMA_FRACTION = 0.05
_C.UNCERTAINTY.QUALITY_WEIGHT = 0.1
_C.UNCERTAINTY.VISIBILITY_WEIGHT = 0.1
_C.UNCERTAINTY.BALANCE_VISIBILITY_CLASSES = True

# Inference and post-hoc calibration.  Pose coordinates always use the normal
# heatmap decoder.  The reported keypoint confidence is the quality output;
# visibility is returned separately and is never multiplied into confidence.
_C.UNCERTAINTY.CALIBRATION_SET = 'calibration'
_C.UNCERTAINTY.CALIBRATION_FILE = ''
_C.UNCERTAINTY.CONFORMAL_COVERAGE = 0.90

# DATASET related params
_C.DATASET = CN()
_C.DATASET.NAME_ = 'birdgaze.'  #'coco.' 'ak.'
_C.DATASET.ROOT = ''
_C.DATASET.ANNOT_DIR = 'annot'
_C.DATASET.DATASET = ''
_C.DATASET.TRAIN_SET = 'train'
_C.DATASET.TEST_SET = 'valid'
_C.DATASET.DATA_FORMAT = 'jpg'
_C.DATASET.HYBRID_JOINTS_TYPE = ''
_C.DATASET.SELECT_DATA = False

# training data augmentation
_C.DATASET.FLIP = True
_C.DATASET.SCALE_FACTOR = 0.25
_C.DATASET.ROT_FACTOR = 30
_C.DATASET.PROB_HALF_BODY = 0.0
_C.DATASET.NUM_JOINTS_HALF_BODY = 2
_C.DATASET.COLOR_RGB = False

def _build_training_cfg():
    phase = CN()

    phase.LR_FACTOR = 0.1
    phase.LR_STEP = [90, 110]
    phase.LR = 0.001

    phase.OPTIMIZER = 'adam'
    phase.MOMENTUM = 0.9
    phase.WD = 0.0001
    phase.NESTEROV = False
    phase.GAMMA1 = 0.99
    phase.GAMMA2 = 0.0
    phase.LR_SCHEDULE = 'multistep'
    phase.WARMUP_EPOCHS = 0
    phase.MIN_LR = 0.0
    phase.CLIP_GRAD_NORM = 0.0
    # A value of zero derives the accumulation count from
    # EFFECTIVE_BATCH_SIZE / (BATCH_SIZE_PER_GPU * number of GPUs).
    phase.GRAD_ACCUM_STEPS = 0
    phase.EFFECTIVE_BATCH_SIZE = 64

    phase.BEGIN_EPOCH = 0
    phase.END_EPOCH = 140

    phase.RESUME = False
    phase.CHECKPOINT = ''
    phase.RESUME_FROM_CKPT = False
    phase.CKPT_DIR = ''
    phase.LOG_DIR = ''

    phase.BATCH_SIZE_PER_GPU = 8
    phase.SHUFFLE = True
    phase.DROP_LAST = False
    return phase


# training
_C.TRAIN = _build_training_cfg()

# testing
_C.TEST = CN()

# size of images for each device
_C.TEST.BATCH_SIZE_PER_GPU = 32
# Test Model Epoch
_C.TEST.FLIP_TEST = False
_C.TEST.POST_PROCESS = False
_C.TEST.SHIFT_HEATMAP = False

_C.TEST.USE_GT_BBOX = False

# nms
_C.TEST.IMAGE_THRE = 0.1
_C.TEST.NMS_THRE = 0.6
_C.TEST.SOFT_NMS = False
_C.TEST.OKS_THRE = 0.5
_C.TEST.IN_VIS_THRE = 0.0
_C.TEST.COCO_BBOX_FILE = ''
_C.TEST.BBOX_THRE = 1.0
_C.TEST.POSE_MODEL_FILE = ''
_C.TEST.DETECT_MODEL_FILE = ''
_C.TEST.OUTPUT_DIR = ''
_C.TEST.SCORE_ACTIVATION = 'sigmoid'  # 'none' or 'sigmoid'
_C.TEST.SCORE_TEMPERATURE = 1.0
_C.TEST.SCORE_CLIP = True
_C.TEST.SCORE_MODE = 'entropy'  # 'max' or 'entropy'
_C.TEST.SCORE_ENTROPY_BETA = 1.0
_C.TEST.SCORE_EPS = 1e-6

# debug
_C.DEBUG = CN()
_C.DEBUG.DEBUG = False
_C.DEBUG.SAVE_BATCH_IMAGES_GT = False
_C.DEBUG.SAVE_BATCH_IMAGES_PRED = False
_C.DEBUG.SAVE_HEATMAPS_GT = False
_C.DEBUG.SAVE_HEATMAPS_PRED = False


def update_config(cfg, args):
    cfg.defrost()
    cfg.merge_from_file(args.cfg)
    cfg.merge_from_list(args.opts)

    # Resolve canonical relative references after CLI overrides. Saved absolute
    # paths are explicit and stay unchanged.
    seed = int(cfg.REPRODUCIBILITY.SEED)
    for node, keys in ((cfg, ('CKPT_DIR', 'CKPT_FILE', 'LOG_DIR', 'OUTPUT_DIR')),
                       (cfg.TRAIN, ('CKPT_DIR', 'LOG_DIR')),
                       (cfg.TEST, ('POSE_MODEL_FILE', 'DETECT_MODEL_FILE', 'OUTPUT_DIR'))):
        for key in keys:
            if key in node and node[key]:
                node[key] = resolve_config_path(node[key], seed, _REPO_ROOT)

    if args.modelDir:
        cfg.OUTPUT_DIR = resolve_config_path(args.modelDir, seed, _REPO_ROOT)

    if args.logDir:
        cfg.LOG_DIR = resolve_config_path(args.logDir, seed, _REPO_ROOT)

    # If TRAIN.LOG_DIR is provided in the YAML, use it as the canonical
    # `LOG_DIR` so older code paths that read cfg.LOG_DIR continue to work.
    if hasattr(cfg, 'TRAIN') and hasattr(cfg.TRAIN, 'LOG_DIR') and cfg.TRAIN.LOG_DIR:
        cfg.LOG_DIR = cfg.TRAIN.LOG_DIR

    # If TEST.OUTPUT_DIR is provided in the YAML and no top-level OUTPUT_DIR
    # was set (for example via --modelDir/args), use it as the canonical
    # `OUTPUT_DIR` for test/inference results.
    if hasattr(cfg, 'TEST') and hasattr(cfg.TEST, 'OUTPUT_DIR') and cfg.TEST.OUTPUT_DIR and not cfg.OUTPUT_DIR:
        cfg.OUTPUT_DIR = cfg.TEST.OUTPUT_DIR

    # DATA_DIR removed: use DATASET.ROOT directly as the dataset root path.
    # Normalize DATASET.ROOT to an absolute path.
    cfg.DATASET.ROOT = os.path.expanduser(cfg.DATASET.ROOT)
    if cfg.DATASET.ROOT and not os.path.isabs(cfg.DATASET.ROOT):
        cfg.DATASET.ROOT = os.path.abspath(cfg.DATASET.ROOT)

    # Derive checkpoint directory: prefer explicit CKPT_DIR in config; if
    # relative, join with LOG_DIR. If not set, default to
    # <cwd>/checkpoints (do NOT use OUTPUT_DIR for training artifacts).
    try:
        # prefer TRAIN.CKPT_DIR when provided in experiments YAMLs
        if hasattr(cfg, 'TRAIN') and hasattr(cfg.TRAIN, 'CKPT_DIR') and cfg.TRAIN.CKPT_DIR:
            ckpt = cfg.TRAIN.CKPT_DIR
        else:
            ckpt = cfg.CKPT_DIR if hasattr(cfg, 'CKPT_DIR') else ''
    except Exception:
        ckpt = ''

    if ckpt:
        # If user provided a relative path, make it relative to LOG_DIR if set,
        # otherwise make it relative to the current working directory.
        if not os.path.isabs(ckpt):
            if cfg.LOG_DIR:
                cfg.CKPT_DIR = os.path.join(cfg.LOG_DIR, ckpt)
            else:
                cfg.CKPT_DIR = os.path.abspath(os.path.join(os.getcwd(), ckpt))
        else:
            cfg.CKPT_DIR = ckpt
    else:
        # default fallback: prefer LOG_DIR for training-related checkpoints
        if cfg.LOG_DIR:
            cfg.CKPT_DIR = os.path.join(cfg.LOG_DIR, 'checkpoints')
        else:
            cfg.CKPT_DIR = os.path.join(os.getcwd(), 'checkpoints')

    # If a user set TRAIN.RESUME_FROM_CKPT in their YAML, propagate it to
    # the top-level `RESUME_FROM_CKPT` so legacy call sites can read it.
    if hasattr(cfg, 'TRAIN') and hasattr(cfg.TRAIN, 'RESUME_FROM_CKPT'):
        cfg.RESUME_FROM_CKPT = cfg.TRAIN.RESUME_FROM_CKPT

    cfg.freeze()


# Detection / interpolation controls
_C.DETECTION = CN()
# Maximum number of consecutive frames to interpolate between two real
# detections. Gaps larger than this will not be linearly interpolated and
# will remain empty (no synthetic boxes). Set to 0 to disable interpolation.
_C.DETECTION.MAX_INTERPOLATION_GAP = 2
# Maximum number of frames at the start/end that may be filled by copying
# the first/last real detection. Set to 0 to disable endpoint filling.
_C.DETECTION.MAX_ENDPOINT_FILL = 2
