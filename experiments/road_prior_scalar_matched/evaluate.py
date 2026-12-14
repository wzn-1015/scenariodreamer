"""Evaluate the original retained-L2A scalar gate on the common cohort."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from experiments.road_prior_vehicle_residual.evaluate import main


if __name__ == '__main__':
    main(directory=HERE, arm='retain', title='原始 L2A 后标量门控同批场景对比')
