# ========================================================================
# SUMMARY — ParticleSLAMNode: Full LiDAR-Based Particle Filter SLAM System
# ========================================================================
#
# This ROS2 node implements a complete Particle Filter SLAM pipeline for
# an F1TENTH robot. The system simultaneously:
#
#    1. Estimates the robot’s pose with a particle filter (localization)
#    2. Builds a 2D occupancy grid map using LiDAR (mapping)
#
# Importantly, the node makes no use of global ground truth. All pose
# estimation is done relative to the robot’s own SLAM coordinate frame.
#
# ========================================================================
# OVERVIEW OF THE PIPELINE
# ========================================================================
#
# --------------------------
# 1. Initialization
# --------------------------
# - A square occupancy grid map is created (default: 60m × 60m).
# - The map is stored in log-odds form (continuous values rather than 0/1).
# - 100 particles (by default) are initialized around (0,0,0) with small noise.
# - The first /odom message is treated only as a reference point; future odom
#   is used *only for relative motion*, not absolute position.
#
#
# --------------------------
# 2. Odometry Update (Prediction Step)
# --------------------------
# Each time odom arrives:
#   • Compute the relative motion (dx, dy, dθ) since last odom.
#   • Convert that motion into the robot’s local frame.
#   • Apply that local motion to each particle, adding noise.
#
# This produces a predicted pose distribution for the robot.
#
# The system never trusts odom as absolute truth - only the delta movement.
#
#
# --------------------------
# 3. LiDAR Measurement Update
# --------------------------
# When a LaserScan arrives:
#
#   • Subsample beams for speed (beam_stride).
#   • For each particle, project every beam endpoint into the map.
#   • Convert endpoint into grid cell coordinates.
#   • Use a likelihood field (distance transform) to score particles:
#
#       Particles whose predicted endpoints land close to obstacles in
#       the current map receive higher weights.
#
#   • Normalize weights and compute effective particle count (Neff).
#   • If Neff is low, perform low-variance resampling to focus particles
#     around likely poses.
#
# This step aligns the particle set with the real sensor data.
#
#
# --------------------------
# 4. Occupancy Grid Mapping (Inverse Sensor Model)
# --------------------------
# Using the best particle’s pose:
#
#   • For each LiDAR beam:
#         - Trace the ray using Bresenham’s algorithm.
#         - Mark all cells along the ray as FREE (decrease log-odds).
#         - Mark the endpoint as OCCUPIED (increase log-odds)
#           only if the range is not max-range (meaning a real hit occurred).
#
#   • After updating the map, rebuild the distance transform (DT), which is
#     used in the measurement update to quickly compute nearest-obstacle
#     distances.
#
# This gradually constructs a consistent occupancy grid map of the environment.
#
#
# --------------------------
# 5. Publishing
# --------------------------
# The node publishes:
#
#   • /slam_pose
#       Best-particle pose in the SLAM map frame.
#
#   • /particle_cloud
#       Visualization of all particles as a PoseArray.
#
#   • /slam_map
#       OccupancyGrid map converted from log-odds into ROS format.
#
#
#
# ========================================================================
# KEY DESIGN PRINCIPLES
# ========================================================================
#
# • No global truth is used – only LiDAR and relative odometry.
# • The SLAM frame is created locally; the robot starts at (0,0,0).
# • Particle filter handles uncertainty in both odometry and perception.
# • Likelihood-field observation model enables fast and robust scan matching.
# • Occupancy grid with log-odds provides stable incremental mapping.
# • Low-variance resampling avoids degeneracy and keeps particles robust.
#
#
# ========================================================================
# RESULTING BEHAVIOR
# ========================================================================
#
# The robot builds a map as it drives and estimates its own pose inside that
# map without any prior knowledge. Over time:
#
#   • The occupancy grid becomes more accurate.
#   • The particle cloud converges to the true robot pose.
#   • The SLAM pose remains consistent even with odometry drift.
#
# This is a full SLAM system similar to “FastSLAM 1.0”, using a shared map
# rather than per-particle maps, making it fast enough for real-time F1TENTH.
#
# ========================================================================
















#!/usr/bin/env python3
import math
import time
import datetime
import os
import numpy as np
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from nav_msgs.msg import Odometry, OccupancyGrid, MapMetaData
from geometry_msgs.msg import PoseStamped, PoseArray, Pose, Quaternion
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Header, Bool
from ackermann_msgs.msg import AckermannDriveStamped

import matplotlib
matplotlib.use("Agg")          # Headless (no GUI) backend
import matplotlib.pyplot as plt

import sys
from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped
sys.stdout.reconfigure(line_buffering=True)

# -------------------------------
# Utility: angles / transforms
# -------------------------------
def wrap_angle(a): #Keeps yaw between −π and +π for rotation
    return (a + np.pi) % (2*np.pi) - np.pi

def yaw_from_quat(q: Quaternion): #Converts quaternion → yaw angle, like mp
    # q = (x, y, z, w)
    s = 2.0*(q.w*q.z + q.x*q.y)
    c = 1.0 - 2.0*(q.y*q.y + q.z*q.z)
    return math.atan2(s, c)

def quat_from_yaw(yaw): #Converts yaw → quaternion (needed to publish pose) for viewing in rvis
    half = 0.5*yaw
    return Quaternion(x=0.0, y=0.0, z=math.sin(half), w=math.cos(half))

# -------------------------------
# Inverse sensor model helpers
#returns The integer grid cell coordinates (col, row)
# -------------------------------
def bresenham(x0, y0, x1, y1): #This draws a straight line between two grid cells.Used to mark all cells the LiDAR beam passes through as free.
    """Integer Bresenham line in grid coords (pixels)."""
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    points = []
    dx = abs(x1-x0)
    dy = -abs(y1-y0)
    sx = 1 if x0 < x1 else -1 #direction of step
    sy = 1 if y0 < y1 else -1 #direction of step
    err = dx + dy #slope
    x, y = x0, y0
    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2*err
        if e2 >= dy: #stop travelling in one direction if exceede final point 
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
    return points

def gaussian_prob(z, mu, sigma): #Computes a Gaussian likelihood.,Used to score how likely a LiDAR measurement is for a particle.
    # 1D Gaussian likelihood (no normalization needed for weighting)
    d = (z - mu)
    return math.exp(-0.5*(d*d)/(sigma*sigma))
    #returns prob with decaying exponentially 

# -------------------------------
# Likelihood field (distance map)
# -------------------------------

'''
This computes, for every cell of the map how far it is from the nearest obstacle.

This distance map is used for fast scoring of particles in SLAM.
Particles that predict beams close to real obstacles get higher scores.

used to get actual distance from obstacle to be compared with particle prediciton -  0 is good particle, 4 is bad

DT updates when:
	•	A LiDAR scan arrives
	•	AND we integrate that scan into the map
	•	AND mapping actually changed at least one cell

DT is NOT updated when:
	•	Odometry arrives (prediction only)
	•	Scan arrives but SLAM is not initialized yet
'''
def distance_transform(binary_occ): #input is the occupied cells- true false grid, returns distance of each cell from nearest obstacles
    """
    Very small DT: compute squared Euclidean dist to nearest occupied cell.
    binary_occ: (H,W) bool array True where occupied
    Returns float32 distances in meters (using pixel->meter scale outside).
    """
    # Two-pass chamfer-ish DT (fast & decent for SLAM weighting)
    H, W = binary_occ.shape
    inf = 1e9 #first all grid cells at inf
    D = np.full((H, W), inf, dtype=np.float32)

    # seeds
    occ_idx = np.argwhere(binary_occ)
    for r, c in occ_idx:
        D[r, c] = 0.0 #set obstancles grid cells to 0

    # forward - go down and left and propogate distance
    for r in range(H):
        for c in range(W):
            v = D[r, c]
            if r > 0:
                v = min(v, D[r-1, c] + 1.0)
                if c > 0:   v = min(v, D[r-1, c-1] + 1.4142)
                if c < W-1: v = min(v, D[r-1, c+1] + 1.4142)
            if c > 0:
                v = min(v, D[r, c-1] + 1.0)
            D[r, c] = v

    # backward - reverse direction to allow right as well
    for r in range(H-1, -1, -1):
        for c in range(W-1, -1, -1):
            v = D[r, c]
            if r < H-1:
                v = min(v, D[r+1, c] + 1.0)
                if c > 0:   v = min(v, D[r+1, c-1] + 1.4142)
                if c < W-1: v = min(v, D[r+1, c+1] + 1.4142)
            if c < W-1:
                v = min(v, D[r, c+1] + 1.0)
            D[r, c] = v
    return D

# -------------------------------
# Particle Filter SLAM Node
# -------------------------------
class ParticleSLAMNode(Node):
    """
    Particle-filter SLAM that does NOT rely on global truth.

    - The SLAM "map" frame is defined by this node.
    - The first odom is used only as a reference to compute deltas.
    - Particles are initialized around (0,0,0) in SLAM frame.
    """
    def __init__(self):
        super().__init__('particle_slam')

        # ---------------- Params ----------------
        # Map params (pick a big carpet that fits the race maps)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.resolution = self.declare_parameter('resolution', 0.1).value  # m/cell
        self.map_size_m = self.declare_parameter('map_size_m', 20.0).value # meters (square) - reduced from 60m for F1TENTH
        self.map_free_update = self.declare_parameter('free_update', -0.2).value  # 	If LiDAR ray passes through a cell → add -0.2, increases belief cell is free
        self.map_occ_update  = self.declare_parameter('occ_update',  +0.8).value  # 	If LiDAR ray hits a cell → add +0.8, increases belief cell is occupied
        self.map_min_log = -10.0 #	-10 means “almost certainly free”
        self.map_max_log = +10.0# +10 means “almost certainly occupied”
        self.likelihood_sigma = self.declare_parameter('likelihood_sigma', 0.10).value  # particle weighting para

        # Particle filter params
        self.num_particles = self.declare_parameter('num_particles', 100).value
        self.resample_low_Neff = self.declare_parameter('resample_low_Neff', 0.5).value  # fraction of N , resample when particle diversity low
        self.motion_xy_noise = self.declare_parameter('motion_xy_noise', 0.05).value     # m per step - motion noise to ensure more relibailty
        self.motion_th_noise = self.declare_parameter('motion_th_noise', 0.03).value     # rad per step
        self.beam_stride = self.declare_parameter('beam_stride', 2).value  # subsample beams - only only 1 of 2 to increase speed

        # Initialize map in SLAM frame
        self.W = int(self.map_size_m / self.resolution)
        self.H = int(self.map_size_m / self.resolution)
        # origin_xy is in SLAM map frame
        self.origin_xy = np.array([-0.5*self.map_size_m, -0.5*self.map_size_m])
        self.logodds = np.zeros((self.H, self.W), dtype=np.float32)  # 0=unknown
        self._publish_every_n = 3
        self._publish_count = 0

        # Likelihood field cache
        self._need_dt_update = True #we need to update the distance transform grid whever map updates
        self._dt_cells = np.full((self.H, self.W), 5e3, dtype=np.float32)  # in cells
        self._dt_meters = np.full((self.H, self.W), 1e6, dtype=np.float32)

        # Particles (x, y, theta) in SLAM frame - adding theta helps
        self.p = np.zeros((self.num_particles, 3), dtype=np.float32)
        self.w = np.ones(self.num_particles, dtype=np.float32) / self.num_particles #uniform weight for each particle initally
        self._initialized = False # we turn this after first odom as nothing before to compare to

        # Odometry & scan buffers
        self.odom0_raw = None      # first odom (for reference only)
        self.last_odom_raw = None  # last raw odom pose
        self.last_map_integration_pose = None  # last SLAM pose when map was integrated
        self.scan_angles = None
        self.scan_ranges = None
        self.scan_range_max = None
        self.is_reversing = False  # Track if robot is reversing to disable SLAM

        # Publishers - use transient local QoS for map so late subscribers can get the last message
        qos_map = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            durability=DurabilityPolicy.VOLATILE
        )
        
        self.map_pub = self.create_publisher(OccupancyGrid, '/slam_map', qos_profile=qos_map)
        self.pose_pub = self.create_publisher(PoseStamped, '/slam_pose', 1)
        self.pcloud_pub = self.create_publisher(PoseArray, '/particle_cloud', 1)
        self.mapping_active_pub = self.create_publisher(Bool, '/slam/mapping_active', 1)

        # Subscriptions
        qos_scan = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST
        )
        qos_odom = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST
        )

        self.create_subscription(LaserScan, '/ego_racecar/scan', self.scan_cb, qos_scan)
        self.create_subscription(Odometry,  '/ego_racecar/odom', self.odom_cb, qos_odom)
        self.create_subscription(AckermannDriveStamped, '/ego_racecar/drive', self.drive_cb, 1)

        self.get_logger().info('ParticleSLAM node initialized (no global pose assumptions).')

    # ---------------- Map helpers ----------------
    def world_to_cell(self, xy):
        """Convert SLAM-frame (x,y) [meters] to integer cell indices [col,row]."""
        rel = (xy - self.origin_xy) / self.resolution
        c = np.floor(rel).astype(np.int32)
        return c  # (...,2) [col=xpix, row=ypix]

    def cell_in_bounds(self, rc):
        # rc: (...,2) with r=row, c=col
        r, c = rc[..., 1], rc[..., 0]
        return (r >= 0) & (r < self.H) & (c >= 0) & (c < self.W)

    def update_dt_if_needed(self):
        if not self._need_dt_update:
            return
        occ_mask = self.logodds > 0.0
        self._dt_cells = distance_transform(occ_mask)
        self._dt_meters = self._dt_cells * self.resolution
        self._need_dt_update = False

    # ---------------- Drive callback ---------------- 
    def drive_cb(self, msg: AckermannDriveStamped):
        """Track if robot is reversing to disable SLAM mapping."""
        self.is_reversing = msg.drive.speed < 0.0

    # ---------------- LIDAR callback ---------------- 
    def scan_cb(self, msg: LaserScan):
        n = len(msg.ranges)
        print(f"[SCAN_CB] Received scan with {n} ranges. Initialized={self._initialized}, last_odom={self.last_odom_raw is not None}, reversing={self.is_reversing}")

        if self.scan_angles is None: #get scan details only once
            self.scan_angles = np.linspace(msg.angle_min, msg.angle_max, n).astype(np.float32)
            self.scan_range_max = msg.range_max
            # print(f"[SCAN_CB] Scan range_max: {msg.range_max}")

        ranges = np.array(msg.ranges, dtype=np.float32)
        ranges = np.clip(ranges, msg.range_min, msg.range_max)
        self.scan_ranges = ranges

        # Skip SLAM when reversing to prevent map smearing
        if self.is_reversing:
            print(f"[SCAN_CB] Skipping SLAM - robot is reversing (speed < 0)")
            return

        if self.last_odom_raw is not None and self._initialized:
            print(f"[SCAN_CB] Calling pf_measurement_update_and_mapping")
            self.pf_measurement_update_and_mapping()
        else:
            print(f"[SCAN_CB] Skipping measurement update: initialized={self._initialized}, has_odom={self.last_odom_raw is not None}")

    def odom_cb(self, msg: Odometry):
        """
        Use odometry ONLY for relative motion.
        We never treat /odom pose as "true world pose".
        Skip particle filter updates when reversing.
        """
        # Skip odometry updates when reversing to prevent jitter
        if self.is_reversing:
            return
            
        px = msg.pose.pose.position.x
        py = msg.pose.pose.position.y
        th = yaw_from_quat(msg.pose.pose.orientation)
        odom_raw = np.array([px, py, th], dtype=np.float32)
        # print(f"[ODOM_CB] Received odom: x={px:.4f}, y={py:.4f}, th={th:.4f}")

        if self.odom0_raw is None:
            # First odom: define reference, but SLAM frame starts at (0,0,0)
            self.odom0_raw = odom_raw.copy()
            self.last_odom_raw = odom_raw.copy()

            # Initialize particles around (0,0,0) in SLAM map frame
            self.p[:, 0] = np.random.randn(self.num_particles) * 0.05
            self.p[:, 1] = np.random.randn(self.num_particles) * 0.05
            self.p[:, 2] = np.random.randn(self.num_particles) * 0.02

            self._initialized = True
            print(f"[ODOM_CB] FIRST ODOM - Initialized PF at origin. odom0_raw={self.odom0_raw}")
            self.get_logger().info('PF initialized at SLAM origin (0,0,0).')
            return

        # Relative motion from last odom (still in odom frame, but only deltas matter)
        l = self.last_odom_raw
        # odom deltas
        dx = px - l[0]
        dy = py - l[1]
        dth = wrap_angle(th - l[2])
        # print(f"[ODOM_CB] Odom delta: dx={dx:.4f}, dy={dy:.4f}, dth={dth:.4f}")

        # odom delta in odom frame → convert to robot local frame # this is to avoid cheating by using global pos. we can prove robot is not using anthing other that robot frame by looking at slam map in rvis
        delta_rot = l[2]  # last odom orientation
        local_dx =  math.cos(-delta_rot) * dx - math.sin(-delta_rot) * dy
        local_dy =  math.sin(-delta_rot) * dx + math.cos(-delta_rot) * dy

        # apply to every particle using particle orientation
        # Add motion noise to maintain particle diversity
        noise_x = np.random.randn(self.num_particles) * self.motion_xy_noise
        noise_y = np.random.randn(self.num_particles) * self.motion_xy_noise
        noise_th = np.random.randn(self.num_particles) * self.motion_th_noise
        
        self.p[:, 0] += local_dx * np.cos(self.p[:, 2]) - local_dy * np.sin(self.p[:, 2]) + noise_x
        self.p[:, 1] += local_dx * np.sin(self.p[:, 2]) + local_dy * np.cos(self.p[:, 2]) + noise_y
        self.p[:, 2] = wrap_angle(self.p[:, 2] + dth + noise_th)

        self.last_odom_raw = odom_raw
        # print(f"[ODOM_CB] Updated last_odom_raw")

    # ----------------************* Particle Filter: measurement + map ----------------
    def pf_measurement_update_and_mapping(self):
        print("[PF] --- Entered pf_measurement_update_and_mapping ---")

        if self.scan_ranges is None or self.scan_angles is None:
            return

        angles = self.scan_angles[::self.beam_stride] #subsample to increase performace
        ranges = self.scan_ranges[::self.beam_stride]

        if angles.size < 8:
            return

        self.update_dt_if_needed() #get the distance map for scoring

        sigma = self.likelihood_sigma
        inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma)

        new_w = np.zeros_like(self.w)

        for i in range(self.num_particles):
            x, y, th = self.p[i]

            bx = x + ranges * np.cos(th + angles)
            by = y + ranges * np.sin(th + angles)

            cells = self.world_to_cell(np.stack([bx, by], axis=-1))
            inb = self.cell_in_bounds(cells)
            if not np.any(inb):
                new_w[i] = 1e-9
                continue

            r = cells[inb][:, 1]
            c = cells[inb][:, 0]
            dists = self._dt_meters[r, c]
            ll = - (dists * dists) * inv_two_sigma2
            w_i = np.exp(np.sum(np.maximum(ll, -10)))   # cap contribution
            new_w[i] = w_i

        sw = new_w.sum()
        if sw <= 0.0 or not np.isfinite(sw):
            self.w[:] = 1.0 / self.num_particles
        else:
            self.w = new_w / sw

        Neff = 1.0 / np.sum(self.w * self.w)
        if Neff < self.resample_low_Neff * self.num_particles:
            self.resample_low_variance()

        best = np.argmax(self.w)
        est = self.p[best].copy()  # SLAM pose (best particle) - already in SLAM frame

        # Check incremental motion of SLAM pose since last map integration
        # This ensures map updates are based on SLAM pose, not odometry
        if self.last_map_integration_pose is None:
            # First integration - always integrate
            dx = est[0]
            dy = est[1]
        else:
            # Use motion of SLAM pose since last integration
            dx = est[0] - self.last_map_integration_pose[0]
            dy = est[1] - self.last_map_integration_pose[1]

        # Only integrate map if robot has moved enough - improves performance when robot is stationary
        total_motion = abs(dx) + abs(dy)
        if abs(dx) >= 0.01 or abs(dy) >= 0.01:
            # Signal that mapping is starting - this will pause the car
            mapping_msg = Bool()
            mapping_msg.data = True
            self.mapping_active_pub.publish(mapping_msg)
            
            print(f"[PF_MEASUREMENT] INTEGRATING SCAN INTO MAP using SLAM pose (motion={total_motion:.4f}m, slam_pose=[{est[0]:.3f}, {est[1]:.3f}, {est[2]:.3f}])")
            # Use SLAM pose (best particle) for mapping - this is already in SLAM frame
            # Capture pose snapshot at start of integration to ensure consistency
            pose_snapshot = est.copy()
            self.integrate_scan_into_map(pose_snapshot, angles, ranges)
            # Update last integration position using SLAM pose
            self.last_map_integration_pose = pose_snapshot.copy()
            print(f"[PF_MEASUREMENT] Map integration complete. logodds mean={self.logodds.mean():.4f}, max={self.logodds.max():.4f}")
            
            # Signal that mapping is complete - car can resume
            mapping_msg.data = False
            self.mapping_active_pub.publish(mapping_msg)
        else:
            print(f"[PF_MEASUREMENT] Robot not moving enough ({total_motion:.6f}m < 0.01m threshold), skipping map integration")

        self.publish_pose(est)
        self._publish_count += 1
        
        # Always publish map and particles
        print(f"[PF_MEASUREMENT] Publishing map and particles (count={self._publish_count})")
        occupied_cells = np.sum(self.logodds > 0.5)
        free_cells = np.sum(self.logodds < -0.5)
        print(f"[PF_MEASUREMENT] Map stats: occupied={occupied_cells}, free={free_cells}, unknown={(self.H*self.W) - occupied_cells - free_cells}")
        self.publish_map()
        self.publish_particle_cloud()
        # self.save_debug_png(est, angles, ranges)

    def resample_low_variance(self):
        N = self.num_particles
        w = self.w
        p = self.p

        r = np.random.rand() / N
        c = w[0]
        i = 0
        new_p = np.zeros_like(p)
        for m in range(N):
            U = r + m * (1.0 / N)
            while U > c:
                i += 1
                c += w[i]
            new_p[m] = p[i]
        self.p = new_p
        self.w.fill(1.0 / N)

    def integrate_scan_into_map(self, pose, angles, ranges):
        """
        Inverse sensor model in SLAM frame:
          - mark FREE for cells along the ray until endpoint
          - mark OCC at endpoint (except if clipped at max range)
        Uses log-odds.
        Improved: Better handling of invalid ranges and boundary conditions.
        """
        x, y, th = pose
        rob_c = self.world_to_cell(np.array([[x, y]], dtype=np.float32))[0]
        if not self.cell_in_bounds(rob_c):
            return

        for ang, rng in zip(angles, ranges):
            # Skip invalid or very short ranges
            if not np.isfinite(rng) or rng < 0.01 or rng > self.scan_range_max:
                continue
                
            end_x = x + rng * math.cos(th + ang)
            end_y = y + rng * math.sin(th + ang)
            end_c = self.world_to_cell(np.array([[end_x, end_y]], dtype=np.float32))[0]

            # Skip if endpoint is out of bounds
            if not self.cell_in_bounds(end_c):
                continue

            line = bresenham(rob_c[0], rob_c[1], end_c[0], end_c[1])
            
            if len(line) == 0:
                continue

            # Free cells along the ray (exclude last point)
            for (cx, cy) in line[:-1]:
                if 0 <= cy < self.H and 0 <= cx < self.W:
                    self.logodds[cy, cx] = np.clip(
                        self.logodds[cy, cx] + self.map_free_update,
                        self.map_min_log, self.map_max_log
                    )
                else:
                    break

            # Occupied at endpoint only if hit is not at max range
            # Use a more robust check for max range (account for floating point errors)
            if rng < (self.scan_range_max * 0.95):  # 95% of max range to handle edge cases
                ex, ey = line[-1]
                if 0 <= ey < self.H and 0 <= ex < self.W:
                    self.logodds[ey, ex] = np.clip(
                        self.logodds[ey, ex] + self.map_occ_update,
                        self.map_min_log, self.map_max_log
                    )

        self._need_dt_update = True

    def save_debug_png(self, est, angles, ranges):
        """Render occupancy grid + particles + robot pose + LiDAR scan."""
        probs = 1.0 / (1.0 + np.exp(-self.logodds))
        img = np.flipud(probs)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(
            img, cmap='gray', origin='lower',
            extent=[self.origin_xy[0],
                    self.origin_xy[0] + self.map_size_m,
                    self.origin_xy[1],
                    self.origin_xy[1] + self.map_size_m]
        )

        # Particles
        px, py = self.p[:, 0], self.p[:, 1]
        ax.scatter(px, py, s=8, c='cyan', alpha=0.6, label='Particles')

        # Estimated pose
        x, y, th = est
        ax.plot(x, y, 'ro', markersize=5, label='Estimated pose')
        ax.arrow(x, y, 0.8*np.cos(th), 0.8*np.sin(th),
                 head_width=0.2, head_length=0.3, fc='r', ec='r')

        # "Odom pose" projected into SLAM frame (for debugging only)
        if self.last_odom_raw is not None and self.odom0_raw is not None:
            gx, gy, gth = self.last_odom_raw - self.odom0_raw
            ax.plot(gx, gy, 'gs', markersize=5, label='Odom (relative)')
            ax.arrow(gx, gy, 0.8*np.cos(gth), 0.8*np.sin(gth),
                     head_width=0.2, head_length=0.3, fc='g', ec='g')

        # LiDAR endpoints
        bx = x + ranges * np.cos(th + angles)
        by = y + ranges * np.sin(th + angles)
        ax.scatter(bx, by, s=1, c='blue', alpha=0.7, label='LiDAR hits')

        ax.set_xlim(self.origin_xy[0], self.origin_xy[0] + self.map_size_m)
        ax.set_ylim(self.origin_xy[1], self.origin_xy[1] + self.map_size_m)
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(f"SLAM Debug — Iter {self._publish_count}")
        ax.legend(loc='upper right', fontsize=6)

        fname = f"slam_debug_{self._publish_count:04d}.png"
        print(f"[SAVE_DEBUG] Writing {fname}")
        plt.tight_layout()
        plt.savefig(fname, dpi=150)
        plt.close(fig)

    # ---------------- Publishers ----------------
    def publish_pose(self, est):
        """
        Publish best-particle pose in SLAM map frame.
        Frame id 'map' here means 'slam_map', not global truth.
        """
        x, y, th = float(est[0]), float(est[1]), float(est[2])
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'map'
        t.child_frame_id = 'ego_racecar/base_link'
        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.translation.z = 0.0
        t.transform.rotation = quat_from_yaw(th)
        self.tf_broadcaster.sendTransform(t)
        msg = PoseStamped()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = 0.0
        msg.pose.orientation = quat_from_yaw(th)
        self.pose_pub.publish(msg)

    def publish_particle_cloud(self):
        pa = PoseArray()
        pa.header.stamp = self.get_clock().now().to_msg()
        pa.header.frame_id = 'map'
        pa.poses = []
        for i in range(self.num_particles):
            ps = Pose()
            ps.position.x = float(self.p[i, 0])
            ps.position.y = float(self.p[i, 1])
            ps.position.z = 0.0
            ps.orientation = quat_from_yaw(float(self.p[i, 2]))
            pa.poses.append(ps)
        self.pcloud_pub.publish(pa)

    def print_map_ascii(self):
        """Print ASCII visualization of the map to terminal."""
        # Downsample for terminal display (every 5th cell to fit in terminal)
        stride = 5
        display = self.logodds[::stride, ::stride]
        
        print("\n" + "="*80)
        print("[MAP VISUALIZATION] (downsampled by 5x, . = free, # = occupied, ? = unknown)")
        print("="*80)
        
        for row in display:
            line = ""
            for val in row:
                if val > 0.5:
                    line += "#"  # Occupied
                elif val < -0.5:
                    line += "."  # Free
                else:
                    line += "?"  # Unknown
            print(line)
        print("="*80 + "\n")

    def save_map_png(self, occ):
        """Save the occupancy grid map as a PNG image."""
        # Convert occupancy values to image format:
        # -1 (unknown) -> 128 (gray)
        # 0 (free) -> 255 (white)
        # 100 (occupied) -> 0 (black)
        img = np.zeros_like(occ, dtype=np.uint8)
        img[occ == -1] = 128  # Unknown = gray
        img[occ == 0] = 255   # Free = white
        img[occ == 100] = 0   # Occupied = black
        
        # Flip vertically because image coordinates start at top-left
        # but map coordinates start at bottom-left
        img_flipped = np.flipud(img)
        
        # Save using matplotlib
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(img_flipped, cmap='gray', origin='upper',
                  extent=[self.origin_xy[0],
                          self.origin_xy[0] + self.map_size_m,
                          self.origin_xy[1],
                          self.origin_xy[1] + self.map_size_m])
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('SLAM Map')
        ax.set_aspect('equal', adjustable='box')
        
        # Create maps directory in home folder
        maps_dir = os.path.join(os.path.expanduser('~'), 'slam_maps')
        os.makedirs(maps_dir, exist_ok=True)
        
        # Create filename with timestamp
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'slam_map_{timestamp}.png'
        filepath = os.path.join(maps_dir, filename)
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        self.get_logger().info(f'Saved SLAM map to: {os.path.abspath(filepath)}')

    def publish_map(self):
        occ = np.full_like(self.logodds, -1, dtype=np.int8)
        occ[self.logodds >  0.5] = 100
        occ[self.logodds < -0.5] = 0

        grid = OccupancyGrid()
        grid.header = Header()
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.header.frame_id = 'map'

        info = MapMetaData()
        info.resolution = float(self.resolution)
        info.width  = self.W
        info.height = self.H
        info.origin.position.x = float(self.origin_xy[0])
        info.origin.position.y = float(self.origin_xy[1])
        info.origin.position.z = 0.0
        info.origin.orientation = quat_from_yaw(0.0)
        grid.info = info

        # ROS OccupancyGrid expects data from bottom row to top row
        # numpy arrays are indexed from top to bottom, so we need to flip vertically
        # before flattening to match ROS convention
        occ_flipped = np.flipud(occ)
        grid.data = occ_flipped.flatten(order='C').tolist()
        self.map_pub.publish(grid)
        
        # Save map as PNG
        self.save_map_png(occ)
        # self.print_map_ascii()  # Print ASCII visualization

# -------------------------------
# main
# -------------------------------
def main():
    rclpy.init()
    node = ParticleSLAMNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()