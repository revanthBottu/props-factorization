"""Task-agnostic position hold retained for raw-environment users.

This controller does not contain an address pose, swing timing, or golf
solution. Training and replay use the matrix controller in ``golf_rl_env``.
"""

from golf_env import ACTION_JOINT_NAMES


class StabilizingController:
    """Return position targets that hold joints 1-5 where they are."""

    def command(self, env):
        return tuple(float(env.data.joint(name).qpos[0])
                     for name in ACTION_JOINT_NAMES)


# Backward-compatible name; it no longer performs a scripted swing.
DemoSwingController = StabilizingController
