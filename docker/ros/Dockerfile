# Humanoid (Project 5) simulation / ROS image: ROS 2 Jazzy + Gazebo Harmonic (ros_gz) + ros2_control +
# gz_ros2_control + controllers + the Python deps of the humanoid_* packages. Ubuntu 24.04 (noble).
# Own image name (humanoid2/ros:jazzy): it never reuses or modifies other projects' images.
# Written 2026-11-27, NOT built yet. Size/time notes: docker/README.md.
FROM ros:jazzy-ros-base

ARG DEBIAN_FRONTEND=noninteractive

# 1) ROS + Gazebo. ros-jazzy-ros-gz pulls Gazebo Harmonic (the Gazebo paired with Jazzy).
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-ros-gz \
      ros-jazzy-gz-ros2-control \
      ros-jazzy-ros2-control \
      ros-jazzy-ros2-controllers \
      ros-jazzy-joint-trajectory-controller \
      ros-jazzy-xacro \
      ros-jazzy-robot-state-publisher \
      ros-jazzy-joint-state-publisher-gui \
      ros-jazzy-rviz2 \
      liburdfdom-tools \
      python3-colcon-common-extensions \
      mesa-utils libgl1-mesa-dri libegl1 \
      bash-completion less nano procps iproute2 \
    && rm -rf /var/lib/apt/lists/*

# 2) Python deps of the humanoid_* packages from apt (numpy 1.26 on noble, which ROS Python links against).
#    Nothing from pip for now: the cores need only numpy / pyyaml / sqlite3 (stdlib) / pytest.
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3-numpy python3-yaml python3-pytest python3-pip \
    && rm -rf /var/lib/apt/lists/*

# 3) Gazebo integration version A (flag rl_stage2_live): CPU MuJoCo for the sim node. Pinned to the version the training
#    venv exports the MJB with (MJB files are MuJoCo-version specific); apt numpy 1.26 is kept (constraint).
RUN echo "numpy==$(python3 -c 'import numpy; print(numpy.__version__)')" > /tmp/c.txt \
 && pip3 install --break-system-packages --no-cache-dir -c /tmp/c.txt mujoco==4.0.1 \
 && python3 -c "import mujoco, numpy; print('mujoco', mujoco.__version__, 'numpy', numpy.__version__)" && rm /tmp/c.txt

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# The image's built-in `ubuntu` user has UID 1000 = the WSL user: files written into the mounted repo stay yours.
USER ubuntu
WORKDIR /home/ubuntu/humanoid
RUN echo 'source /opt/ros/jazzy/setup.bash' >> ~/.bashrc \
 && echo '[ -f ~/humanoid/install/setup.bash ] && source ~/humanoid/install/setup.bash' >> ~/.bashrc

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
