"""HRVMamba-Base FD launcher using the existing BirdGaze MMEngine entry point."""
from comparison_models.additional_baselines import BASELINES
from comparison_models.rtmpose.run_birdgaze import main

if __name__ == '__main__':
    main(baseline=BASELINES['hrvmamba-base'])
