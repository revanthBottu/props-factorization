# UR5 golf simulation

`golf_scene.xml` is generated from the supplied UR5 model by
`build_golf_scene.py`. The source robot XML and URDF are unchanged. All
MuJoCo dimensions are in metres.

## Physical layout

| Part | Size or placement |
| --- | --- |
| Lower pedestal | 60.64 x 60.64 x 10 cm |
| Upper pedestal | 15.24 x 15.24 x 70 cm |
| Printed connector | `meshes/mount.STL`, loaded from millimetres at 0.001 scale |
| PVC shaft | 70.96 cm long, 34 mm outside diameter |
| Club head | 12.7 x 3.81 x 4.13 cm |
| Ball | 42.67 mm diameter, 45.93 g |
| Ball to cup center | 104.5 cm along the +X target line |

The connector flange is rigidly attached to the final wrist. Its nub, the PVC
shaft, and the outward axis of `link6` are collinear. The shaft attaches at the
heel of the club head rather than its center, matching a real golf club.

## Task setup

Joint0, the base rotation, is locked at zero so the robot remains facing the
ball. Joints 1-5 are driven by MuJoCo position actuators. Each episode resets
to the same folded pose shown in the task sketch:

```text
[joint0, joint1, joint2, joint3, joint4, joint5]
[0.0,   -0.90,  0.70-pi, pi/2,  pi/2,   0.0] rad
```

The lower arm initially leans away from the ball and the second arm returns
horizontally toward it, forming the requested sideways V.

There is no address pose, inverse kinematics, designated swing joint, scripted
trajectory, or target-joint calculation. ProPS must learn how to position all
five movable joints, orient the club, and swing from reward.

## Matrix controller

Regular ProPS edits one unfactorized `10 x 5` matrix. Factorization is disabled.

| Matrix axis | Meaning |
| --- | --- |
| Rows 0-9 | Consecutive one-second intervals: 0-1 s through 9-10 s |
| Columns 0-4 | Relative rotations for robot joints 1-5 |
| Cell value | Signed angle to rotate from that joint's position when the row starts, in radians |

Each cell is clipped to `[-0.75, +0.75]` rad. The environment ramps the
position command toward that row's target at a fixed `0.75 rad/s`, then holds
it until the next row. A positive or negative cell chooses direction; its
magnitude determines how long the joint moves within that one-second interval.
The LLM cannot edit velocity, torque, position-servo gains, or the base joint.

The ten-element Gymnasium observation is only a one-hot clock row:

```text
relative_angles[1 x 5] = one_hot_time[1 x 10] @ W[10 x 5]
```

No joint angle, joint velocity, dynamics, ball position, or club-to-ball value
is provided to the policy. MuJoCo uses physical state internally for actuator
simulation, reward, and diagnostics, just as a physical UR5 controller uses
encoders internally to execute a relative position command. The starting zero
matrix simply holds the reset pose and is intentionally not a golf solution.

## Reward

Terminal shot quality has a maximum of 140 points:

```text
+10                              club-head contact
+10 x min(launch_speed / 2, 1)   ball launch speed
+10 x launch_direction_quality   launch direction toward the cup
+40 x impact_centrality          face-center quality
+40 / (1 + 4 x resting_distance) cup proximity after a hit
+30                              sunk ball
```

Incremental terms are:

```text
+8 x best-distance reduction / initial club distance (maximum +8)
-0.20 x squared normalized row-to-row angle change
-0.02 x squared normalized commanded movement
-20 per newly colliding unwanted geometry pair
-50 per second of sustained unwanted collision (total collision cap: -250)
```

The approach term is deliberately small. Unwanted robot-ground,
robot-pedestal, club-ground, club-pedestal, cup, and self-collisions are heavily
penalized. Club-head/ball and ordinary ball-ground contact are excluded.
Collision geometry names and the complete reward breakdown are returned in the
Gymnasium `info` mapping.

## Running

From the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
cd simulationsetup
python build_golf_scene.py
python -m unittest test_golf_rl.py
```

Run or record the zero-schedule baseline:

```powershell
python run_golf.py --headless
python run_golf.py --video folded_preview.mp4
```

Run regular ProPS through the shared runner:

```powershell
python run_golf_rl.py --iterations 10
```

Run three independent sequential tests:

```powershell
python run_three_golf_tests.py
```

The batch script reads episode count, model, seed, and base log path from
`props-factorization/configs/golf/golf_props.yaml`. It appends `_1`, `_2`, and
so on to avoid overwriting existing logs. Replay a learned matrix with:

```powershell
python run_golf.py --matrix path\to\best_matrix.json --video learned_shot.mp4
```

Every shared-runner episode stores its reward graph and `10 x 5` matrix
heatmap. Each new best policy also gets a video, and the run root gets an
animated heatmap GIF.

For prompt revision experiments, see [Golf Autoresearch in ProPS](../props-factorization/readme.md#golf-autoresearch).
