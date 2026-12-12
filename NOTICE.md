# Third-party material

`so101_agent/assets/so101/` contains the MuJoCo model and the 3D meshes of the SO-101 from the repository
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (`Simulation/SO101`), licensed under
Apache-2.0 (see `so101_agent/assets/so101/LICENSE.SO-ARM100`).

Changes from the original (`so101_new_calib_camera.xml` → `so101.xml`):

- added the camera `wrist` on the gripper (to simulate the gripper camera),
- added the site `tcp` (grasp point between the jaws).
