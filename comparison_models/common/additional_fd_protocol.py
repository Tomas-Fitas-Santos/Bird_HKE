"""AMP and augmentation support scoped to the new FD training configs."""
from mmengine.dataset import Compose
from mmengine.hooks import Hook
from mmengine.optim import AmpOptimWrapper
from mmengine.registry import HOOKS, OPTIM_WRAPPERS

from comparison_models.rtmpose.protocol import BirdGazeEpochOptimWrapper, BirdGazeRNGCheckpointHook


@OPTIM_WRAPPERS.register_module()
class BirdGazeAmpEpochOptimWrapper(BirdGazeEpochOptimWrapper, AmpOptimWrapper):
    """Reuse the sample-aligned schedule, with MMEngine's native AMP scaler."""

    def __init__(self, *, loss_is_mean=False, **kwargs):
        self.loss_is_mean = loss_is_mean
        super().__init__(**kwargs)

    def scale_loss(self, loss):
        if self.loss_is_mean:
            # The stock heatmap loss returns a batch mean. SimCC returns a sum.
            index = self._inner_count % self.epoch_iters
            batch_samples = min(self.microbatch_size,
                                self.images_per_epoch - index * self.microbatch_size)
            loss = loss * batch_samples
        return super().scale_loss(loss)


@HOOKS.register_module()
class BirdGazePhotometricStageHook(Hook):
    """Apply RTMPose-L's final-stage occlusion regularization on clean epoch boundaries."""

    def __init__(self, switch_epoch, switch_pipeline):
        self.switch_epoch = switch_epoch
        self.switch_pipeline = switch_pipeline
        self.switched = False

    def before_train_epoch(self, runner):
        if runner.epoch >= self.switch_epoch and not self.switched:
            runner.train_dataloader.dataset.pipeline = Compose(self.switch_pipeline)
            self.switched = True

@HOOKS.register_module()
class BirdGazeFDRNGCheckpointHook(BirdGazeRNGCheckpointHook):
    """Restore RNG tensors mapped to CUDA by MMEngine as CPU ByteTensors."""

    def after_load_checkpoint(self, runner, checkpoint):
        state = checkpoint.get('birdgaze_rng_state')
        if runner.cfg.get('resume', False) and state is not None:
            state['torch_cuda'] = [tensor.cpu() for tensor in state['torch_cuda']]
        super().after_load_checkpoint(runner, checkpoint)
