"""Compare odometry-only merging with planar point-to-point ICP."""

import numpy as np
from scipy.spatial import cKDTree
from sensor_msgs.msg import PointCloud2

if __package__:
    from .scan_merge import PauseAndCapture as ScanMergeNode, run
else:
    from scan_merge import PauseAndCapture as ScanMergeNode, run


class PauseAndCapture(ScanMergeNode):
    def __init__(self):
        super().__init__()
        self.icp_pub = self.create_publisher(PointCloud2, '/icp_merged_cloud', 10)
        self.icp_accumulated_points = []

    def merge_scan(self, points, stamp):
        # The first scan initializes both clouds. Later scans are inputs to both methods.
        aligned_points = points
        if self.icp_accumulated_points:
            aligned_points = self.perform_icp(self.icp_accumulated_points, points)

        super().merge_scan(points, stamp)
        self.icp_accumulated_points.extend(aligned_points)
        self.publish_cloud(self.icp_pub, self.icp_accumulated_points, stamp)

    def perform_icp(self, previous_points, current_points, max_iterations=20, tolerance=1e-4):
        """Align the current scan in XY while preserving Z for RViz."""
        if len(previous_points) < 2 or len(current_points) < 2:
            return current_points

        source = np.array(current_points, dtype=float, copy=True)
        source_xy = source[:, :2]
        target_xy = np.asarray(previous_points, dtype=float)[:, :2]
        target_tree = cKDTree(target_xy)
        previous_error = float('inf')

        for _ in range(max_iterations):
            _, indices = target_tree.query(source_xy, k=1)
            matched_target = target_xy[indices]
            rotation, translation = self.svd_estimation(source_xy, matched_target)
            source_xy = source_xy @ rotation.T + translation

            mean_error = np.linalg.norm(source_xy - matched_target, axis=1).mean()
            if abs(previous_error - mean_error) < tolerance:
                break
            previous_error = mean_error

        source[:, :2] = source_xy
        return source.tolist()

    def svd_estimation(self, source, target):
        """Find the planar rigid transform between corresponding points."""
        source_center = source.mean(axis=0)
        target_center = target.mean(axis=0)
        covariance = (source - source_center).T @ (target - target_center)
        u, _, vh = np.linalg.svd(covariance)
        rotation = vh.T @ u.T
        if np.linalg.det(rotation) < 0:
            vh[-1] *= -1
            rotation = vh.T @ u.T

        translation = target_center - rotation @ source_center
        return rotation, translation


def main(args=None):
    run(PauseAndCapture, args)


if __name__ == '__main__':
    main()
