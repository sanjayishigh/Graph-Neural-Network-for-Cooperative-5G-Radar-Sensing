"""
Data Generator for Cooperative Radar Network.
Simulates multi-static / cooperative radar detections across distributed radar stations.
Generates measurements (range, azimuth, Doppler velocity, SNR) with clutter, noise,
and target association labels.
"""

import os
import numpy as np


class CooperativeRadarSimulator:
    def __init__(
        self,
        num_radars: int = 4,
        area_size: float = 1000.0,
        radar_range: float = 800.0,
        noise_std_range: float = 2.0,
        noise_std_angle: float = 0.02,  # radians
        noise_std_velocity: float = 0.5,
        clutter_rate: int = 5,
        seed: int = 42,
    ):
        self.num_radars = num_radars
        self.area_size = area_size
        self.radar_range = radar_range
        self.noise_std_range = noise_std_range
        self.noise_std_angle = noise_std_angle
        self.noise_std_velocity = noise_std_velocity
        self.clutter_rate = clutter_rate
        self.rng = np.random.default_rng(seed)

        # Place radars distributed along boundaries / perimeter
        angles = np.linspace(0, 2 * np.pi, num_radars, endpoint=False)
        radius = area_size * 0.45
        center = area_size / 2.0
        self.radar_positions = np.stack(
            [center + radius * np.cos(angles), center + radius * np.sin(angles)],
            axis=1,
        )

    def generate_targets(self, num_targets: int = 6):
        """Generate random moving targets within the surveillance area."""
        pos = self.rng.uniform(0.15 * self.area_size, 0.85 * self.area_size, size=(num_targets, 2))
        vel = self.rng.uniform(-25.0, 25.0, size=(num_targets, 2))  # m/s
        rcs = self.rng.uniform(1.0, 10.0, size=(num_targets, 1))    # Radar cross section
        return pos, vel, rcs

    def simulate_frame(self, target_pos, target_vel, target_rcs):
        """
        Simulate radar detections from all cooperative radar stations for a single time frame.
        Returns:
            detections: array of shape (N, 7) -> [x_est, y_est, doppler_v, snr, radar_id, range, azimuth]
            labels: array of shape (N,) -> target ID (-1 for clutter)
        """
        detections = []
        labels = []

        num_targets = len(target_pos)

        for r_id, r_pos in enumerate(self.radar_positions):
            # Target detections for this radar
            for t_id in range(num_targets):
                rel_pos = target_pos[t_id] - r_pos
                dist = np.linalg.norm(rel_pos)

                if dist <= self.radar_range:
                    # True azimuth
                    azimuth = np.arctan2(rel_pos[1], rel_pos[0])

                    # True radial Doppler velocity
                    unit_vector = rel_pos / (dist + 1e-6)
                    radial_vel = np.dot(target_vel[t_id], unit_vector)

                    # Add measurement noise
                    meas_dist = dist + self.rng.normal(0, self.noise_std_range)
                    meas_azimuth = azimuth + self.rng.normal(0, self.noise_std_angle)
                    meas_vel = radial_vel + self.rng.normal(0, self.noise_std_velocity)

                    # Simple path-loss SNR model
                    snr = float(10.0 * np.log10(target_rcs[t_id][0] * 1e6 / (dist**3 + 1e-3)))

                    # Estimated cartesian coords relative to global origin
                    est_x = r_pos[0] + meas_dist * np.cos(meas_azimuth)
                    est_y = r_pos[1] + meas_dist * np.sin(meas_azimuth)

                    detections.append([est_x, est_y, meas_vel, snr, float(r_id), meas_dist, meas_azimuth])
                    labels.append(t_id)

            # Clutter / false alarms
            num_clutter = self.rng.poisson(self.clutter_rate)
            for _ in range(num_clutter):
                c_dist = self.rng.uniform(10.0, self.radar_range)
                c_azimuth = self.rng.uniform(-np.pi, np.pi)
                c_vel = self.rng.uniform(-30.0, 30.0)
                c_snr = self.rng.uniform(3.0, 15.0)

                c_x = r_pos[0] + c_dist * np.cos(c_azimuth)
                c_y = r_pos[1] + c_dist * np.sin(c_azimuth)

                detections.append([c_x, c_y, c_vel, c_snr, float(r_id), c_dist, c_azimuth])
                labels.append(-1)  # Clutter label

        if len(detections) == 0:
            return np.empty((0, 7)), np.empty((0,), dtype=int)

        return np.array(detections, dtype=np.float32), np.array(labels, dtype=np.int64)

    def generate_dataset(self, num_frames: int = 100, num_targets: int = 5):
        """Simulate sequential frames and return dataset dictionary."""
        frames_data = []
        frames_labels = []
        frames_targets = []

        target_pos, target_vel, target_rcs = self.generate_targets(num_targets)
        dt = 0.5  # time step in seconds

        for _ in range(num_frames):
            # Update target positions
            target_pos += target_vel * dt

            # Wrap around surveillance area
            target_pos = np.mod(target_pos, self.area_size)

            detections, labels = self.simulate_frame(target_pos, target_vel, target_rcs)
            frames_data.append(detections)
            frames_labels.append(labels)
            frames_targets.append(target_pos.copy())

        return {
            "radar_positions": self.radar_positions,
            "frames_data": np.array(frames_data, dtype=object),
            "frames_labels": np.array(frames_labels, dtype=object),
            "frames_targets": np.array(frames_targets, dtype=object),
        }


def generate_and_save_dataset(
    output_path: str = None, num_frames: int = 150, num_targets: int = 6
):
    if output_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_path = os.path.join(base_dir, "dataset", "radar_data.npz")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sim = CooperativeRadarSimulator()
    print(f"Generating synthetic cooperative radar data with {sim.num_radars} radars...")
    dataset = sim.generate_dataset(num_frames=num_frames, num_targets=num_targets)

    np.savez_compressed(
        output_path,
        radar_positions=dataset["radar_positions"],
        frames_data=dataset["frames_data"],
        frames_labels=dataset["frames_labels"],
        frames_targets=dataset["frames_targets"],
    )
    print(f"Dataset saved to: {output_path}")
    return output_path


if __name__ == "__main__":
    generate_and_save_dataset()

