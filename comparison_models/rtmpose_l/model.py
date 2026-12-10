"""Read the pinned RTMPose-L reference without loading its external dataset."""
from copy import deepcopy
from runpy import run_path

from comparison_models.additional_baselines import BASELINES


def reference():
    spec = BASELINES['rtmpose-l']
    return run_path(str(spec.checkout / spec.source_config))


def model_config():
    model = deepcopy(reference()['model'])
    model['type'] = 'BirdGazeRTMPoseEstimator'
    model['backbone'].update(_scope_='mmpose', init_cfg=None, norm_cfg=dict(type='BN'))
    head = model['head']
    head.update(input_size=(256, 256), in_featuremap_size=(8, 8), out_channels=4)
    head['decoder']['input_size'] = (256, 256)
    return model


def training_pipeline(common, codec, *, final_stage):
    official = reference()['train_pipeline_stage2' if final_stage else 'train_pipeline']
    photo = [deepcopy(transform) for transform in official
             if transform['type'] in ('mmdet.YOLOXHSVRandomAug', 'Albumentation')]
    photo[0]['type'] = 'YOLOXHSVRandomAug'
    pipeline = []
    for transform in common:
        if transform['type'] == 'GenerateTarget':
            pipeline.extend(photo)
            pipeline.append(dict(transform, encoder=codec))
        else:
            pipeline.append(dict(transform))
    return pipeline
