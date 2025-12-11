# ============================================================
# SUMMARY — Reactive LiDAR-Based Controller
# ============================================================
# This ROS2 node implements a fully LiDAR-based reactive driving
# controller for an F1TENTH car. The controller continuously reads
# LaserScan data, analyzes the free space around the vehicle, and
# outputs steering + speed commands that let the car safely explore
# a grid-like environment.
#
# The algorithm uses three core ideas:
#
# ------------------------------------------------------------
# 1. SAFETY FIRST — Detect close walls/corners and avoid crashes
# ------------------------------------------------------------
# The LiDAR scan is divided into three small angle sectors:
#   - front  (−10° to +10°)
#   - left-front  (+10° to +60°)
#   - right-front (−60° to −10°)
#
# For each sector, we find the distance to the closest obstacle.
#
# If the front distance is below a threshold (corner_stop_dist),
# the robot stops immediately and performs a pivot turn toward
# whichever side has more space. This prevents the vehicle from
# ramming a wall or getting stuck in a tight corner.
#
#
# ------------------------------------------------------------
# 2. GRID-CELL BEHAVIOR — Don’t turn too early
# ------------------------------------------------------------
# To encourage the robot to fully enter each “cell” before turning,
# we enforce a rule:
#
#   If the front wall is still far away (> turn_trigger_dist),
#       → the car must drive straight (target_angle = 0°).
#
# Only when the car approaches a decision point (intersection or
# corner) do we allow the robot to pick a turning direction.
#
# This prevents zig-zagging and produces smoother, clearer hallway
# exploration behavior.
#
#
# ------------------------------------------------------------
# 3. STEER TOWARD OPEN SPACE — Find the best direction to turn
# ------------------------------------------------------------
# When close enough to a wall, the controller scans the full forward
# 170° view (−85° to +85°) using overlapping sectors of 20° width.
#
# For each sector:
#   • collect all LiDAR rays in that window
#   • compute the average distance to obstacles
#
# The sector whose average distance is largest represents the most
# open corridor. The center angle of this sector becomes the desired
# steering direction. This is a simple, robust obstacle-avoidance
# strategy similar to "follow the gap" algorithms.
#
#
# ------------------------------------------------------------
# 4. SMOOTH STEERING + SPEED CONTROL
# ------------------------------------------------------------
# Steering:
#   • steer_cmd = steer_gain * target_angle
#   • smoothed with a low-pass filter (steer_alpha)
#   • clamped to F1TENTH steering limits
#
# Speed:
#   • drive at max_speed when far from obstacles
#   • linearly slow down as the front wall gets closer
#   • if turning sharply (>20°), cap speed to turn_speed
#
# This produces stable, predictable motion and prevents jerky turns.
#
#
# ------------------------------------------------------------
# Overall Behavior
# ------------------------------------------------------------
# • Drives straight down hallways quickly.
# • Slows down smoothly near obstacles.
# • Avoids collisions using a stop-and-pivot strategy.
# • Only turns when near a corner/intersection (grid-cell rule).
# • Chooses turns using the “largest free space” direction.
# • Publishes Ackermann commands at ~20 Hz.
#
# The result is a safe, smooth-reactive navigation policy using only
# LiDAR — no map, no SLAM, no odometry, and no state machine.
# ============================================================





#!/usr/bin/env python3
import math
import numpy as np

import rclpy
from rclpy.node import Node

from ackermann_msgs.msg import AckermannDriveStamped
from sensor_msgs.msg import LaserScan


class SmartRoombaLidar(Node):
    def __init__(self):
        super().__init__("smart_roomba_lidar")

        # ===== STATE =====
        self.last_scan = None
        self.last_steer = 0.0
        self.is_backing_up = False  # Track if robot is currently backing up
        self.backup_direction = 0.0  # Store the direction to backup

        # ===== PARAMETERS =====
        # Speeds
        self.max_speed = 0.6          # top cruising speed
        self.min_speed = 0.6       
        self.turn_speed = 0.6       # speed cap while doing a real turn

        # Steering
        self.max_steer = 0.45         # rad, matches F1TENTH limits
        self.steer_gain = 1.5         # moderate gain so turns are not crazy
        self.steer_alpha = 0.6        # smoothing factor (to avoid zigxzag)

        # Distances (meters)
        self.corner_stop_dist = 1   # if front < this, stop & pivot (increased from 0.7 to stop earlier and avoid collisions)
        self.slow_down_dist = 1     # start slowing down if front < this

        # NEW: distance at which we *allow* turning into next cell
        # (if df > this, we force the car to continue straight)
        self.turn_trigger_dist = 1.5  # tune: around "half cell" ahead

        # Sector config for "steer toward max distance"
        self.use_angle_deg = 85.0     # only consider [-85°, +85°] in front
        self.sector_width_deg = 50.0  # bin width for scanning best direction

        # ===== ROS =====
        self.scan_sub = self.create_subscription(
            LaserScan, "/ego_racecar/scan", self.scan_cb, 1 #get lidar
        )

        self.cmd_pub = self.create_publisher(
            AckermannDriveStamped, "/ego_racecar/drive", 1  #publish v and yaw
        )

        self.create_timer(0.05, self.tick)  # ~20 Hz call main

        self.get_logger().info("SMART ROOMBA LIDAR (with corner safety) started.")

    # ------------------------------------------------
    # Callbacks
    # ------------------------------------------------
    def scan_cb(self, msg: LaserScan):
        self.last_scan = msg

    # ------------------------------------------------
    # Main control loop
    # ------------------------------------------------
    def tick(self):
        if self.last_scan is None:
            return

        scan = self.last_scan

        # Convert ranges to numpy, clean up NaN/inf
        ranges = np.array(scan.ranges, dtype=np.float32)
        ranges = np.clip(ranges, 0.0, scan.range_max)
        ranges[~np.isfinite(ranges)] = scan.range_max

        angle_min = scan.angle_min
        angle_inc = scan.angle_increment

        # ---- get closest object in front,left,right----
        d_front = self.min_in_sector(ranges, angle_min, angle_inc,
                                     math.radians(-10), math.radians(10))
        d_left_front = self.min_in_sector(ranges, angle_min, angle_inc,
                                          math.radians(10), math.radians(60))
        d_right_front = self.min_in_sector(ranges, angle_min, angle_inc,
                                           math.radians(-60), math.radians(-10))

        # Replace None (no data) with large
        df = d_front if d_front is not None else 999.0
        dl = d_left_front if d_left_front is not None else 999.0
        dr = d_right_front if d_right_front is not None else 999.0

        # print(f"[LIDAR] df={df:.2f}m, dl={dl:.2f}m, dr={dr:.2f}m | stop_dist={self.corner_stop_dist}m, turn_trigger={self.turn_trigger_dist}m")

        # ============ safety: CORNER / WALL VERY CLOSE ===============
        # If front is too close, STOP and pivot in place
        if df < self.corner_stop_dist:
            # Robot is stuck - enter backup mode
            if not self.is_backing_up:
                # Start backing up: turn OPPOSITE to where we were heading
                # If we were turning right (steer < 0), turn left while backing (steer > 0)
                backup_steer_raw = -np.sign(self.last_steer) * self.max_steer
                # Clamp backup steering to match joystick teleop range: -0.34 to +0.34 radians
                max_steer_teleop = 0.34
                self.backup_direction = max(-max_steer_teleop, min(max_steer_teleop, backup_steer_raw))
                self.is_backing_up = True
                # print(f"[ACTION] STUCK! Starting backup. Last steer={self.last_steer:.3f}, backup direction={self.backup_direction:.3f}")
            
            # Continue backing up with opposite steering
            speed_cmd = -0.7  # Reverse
            steer_cmd = self.backup_direction
            # print(f"[ACTION] BACKING UP: speed={speed_cmd:.2f}, steer={steer_cmd:.3f}")
            self.publish(speed_cmd, steer_cmd)
            return
        else:
            # Front is clear - exit backup mode
            if self.is_backing_up:
                # print(f"[ACTION] Path clear! Exiting backup mode.")
                self.is_backing_up = False

        # ============ dont turn too early -turn_trigger_dist =====================
        # If we are still far from the front wall,
        # force the robot to drive straight to fully enter the cell.
        if df > self.turn_trigger_dist:
            target_angle = 0.0
            # print(f"[ACTION] FAR FROM WALL: Driving straight (df={df:.2f}m > trigger={self.turn_trigger_dist}m)")
        else:
            # Now we are close enough: choose the open direction.
            # print(f"[ACTION] NEAR WALL: Computing best turn direction (df={df:.2f}m <= trigger={self.turn_trigger_dist}m)")
            target_angle = self.compute_best_direction(
                ranges, angle_min, angle_inc, scan
            )

        # steering from target angle
        steer_cmd = self.steer_gain * target_angle
        steer_cmd = max(-self.max_steer, min(self.max_steer, steer_cmd))

        # smooth steering
        steer_cmd = (
            self.steer_alpha * steer_cmd
            + (1.0 - self.steer_alpha) * self.last_steer
        )
        
        # Clamp steering to match joystick teleop range: -0.34 to +0.34 radians
        # (same as joy_teleop.yaml: scale=0.34, axis range -1.0 to 1.0)
        max_steer_teleop = 0.34
        steer_cmd = max(-max_steer_teleop, min(max_steer_teleop, steer_cmd))
        
        self.last_steer = steer_cmd

        # ============ 3. SPEED CONTROL USING FRONT DISTANCE ============
        speed_cmd = self.max_speed

        if df < self.slow_down_dist: # slow down if close to wall
            # scale speed between max_speed and min_speed
            factor = df / self.slow_down_dist
            factor = max(0.0, min(1.0, factor))
            speed_cmd = self.min_speed + (self.max_speed - self.min_speed) * factor
            # print(f"[SPEED] Slowing down: df={df:.2f}m < slow_dist={self.slow_down_dist}m, speed={speed_cmd:.2f}")

        # If we are actually turning (big steering), cap speed a bit
        if abs(steer_cmd) > math.radians(20):
            speed_cmd = min(speed_cmd, self.turn_speed)
            # print(f"[SPEED] Sharp turn detected: steer={steer_cmd:.3f}rad, capping speed to {speed_cmd:.2f}")

        # Publish command
        # print(f"[PUBLISH] FINAL CMD: speed={speed_cmd:.2f}, steer={steer_cmd:.3f}")
        # print(f"[PURE_PURSUIT] speed={speed_cmd:.3f}, steer={steer_cmd:.3f} (df={df:.2f}m, dl={dl:.2f}m, dr={dr:.2f}m)")
        self.publish(speed_cmd, steer_cmd)

    # ------------------------------------------------
    # Helper: minimum range in a given angle sector
    # It finds the closest obstacle inside a specific angle range of the LiDAR.
    '''
    ranges:
        list of all LiDAR distances
    angle_min
        angle of the 0th LiDAR ray
    angle_inc
        angle step between rays
    ang_lo
        lower angle limit 
    ang_hi
        upper angle limit 
    '''
    # ------------------------------------------------
    def min_in_sector(self, ranges, angle_min, angle_inc, ang_lo, ang_hi):
        """
        Returns min range in [ang_lo, ang_hi] (robot frame, radians),
        or None if no rays fall in that interval.
        """
        n = len(ranges)
        vals = []

        for i in range(n): #only keep rays in the given range lo,hu
            a = angle_min + i * angle_inc
            if ang_lo <= a <= ang_hi:
                r = ranges[i]
                if r > 0.01:   # ignore zero/very tiny
                    vals.append(r)

        if not vals:
            return None
        return float(np.min(vals))# return closest obstacle

    # ------------------------------------------------
    # Compute best direction: sector with max average distance
    # It looks in front of the car from −85° to +85° and breaks this area into overlapping sectors, each 20° wide.
    # Then it picks the window with the largest average distance, that angle is the best direction to steer toward.
    # ------------------------------------------------
    def compute_best_direction(self, ranges, angle_min, angle_inc, scan):
        n = len(ranges)

        max_ang = math.radians(self.use_angle_deg)
        min_ang = -max_ang

        sector_width = math.radians(self.sector_width_deg)

        best_avg = -1.0
        best_angle = 0.0

        angle = min_ang
        while angle <= max_ang:
            start_ang = angle - sector_width / 2.0
            end_ang = angle + sector_width / 2.0

            idxs = []
            for i in range(n):
                a_i = angle_min + i * angle_inc
                if start_ang <= a_i <= end_ang:
                    idxs.append(i)

            if idxs:
                sector_vals = ranges[idxs]
                sector_vals = sector_vals[sector_vals > 0.05]
                if len(sector_vals) > 0:
                    avg_dist = float(np.mean(sector_vals))
                    if avg_dist > best_avg:
                        best_avg = avg_dist
                        best_angle = angle

            angle += sector_width * 0.5  # overlapping sectors to ensure no gaps/smoother

        return best_angle

    # ------------------------------------------------
    def publish(self, speed, steer):
        # if speed < 0:
        #     print(f"[PUBLISH] WARNING: Negative speed detected! speed={speed}, steer={steer}")
        msg = AckermannDriveStamped()
        msg.drive.speed = float(speed)
        msg.drive.steering_angle = float(steer)
        self.cmd_pub.publish(msg)


def main():
    rclpy.init()
    node = SmartRoombaLidar()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()