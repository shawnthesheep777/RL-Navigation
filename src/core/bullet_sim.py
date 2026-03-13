import pybullet as p
import pybullet_data


class BulletSim():
    """Manager for PyBullet physics simulation."""

    def __init__(self, gui=False):
        """Initialize PyBullet simulation.

        Args:
            gui: If True, show visualizer. If False, headless mode.
        """
        self.gui = gui

        if gui:
            p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
            p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
        else:
            p.connect(p.DIRECT)
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)

        # Set search paths
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Physics settings
        p.setGravity(0, 0, -9.81)
        p.setPhysicsEngineParameter(
            fixedTimeStep=1.0 / 240.0,
            numSolverIterations=100,
            numSubSteps=32,   # raised this to reduce wheel in ground penetration, which makes the car seem like its moving in steps, janky, not smooth ( was 4)
            contactBreakingThreshold=0.001,
            enableConeFriction=True,
            constraintSolverType=p.CONSTRAINT_SOLVER_LCP_SI,
            globalCFM=0.00001,
        )

        # Load ground
        self.plane = p.loadURDF("plane.urdf")
        self._setup_ground_friction()

        # Track loaded objects
        self.objects = {}

    def _setup_ground_friction(self):
        """Set high friction for ground plane."""
        p.changeDynamics(
            self.plane,
            -1,
            lateralFriction=1.8,
            spinningFriction=0.002,
            rollingFriction=0.001,
        )

    def load_urdf(self, name, path, position, orientation=None):
        """Load a URDF file into the simulation.

        Args:
            name: Identifier for this object
            path: Path to URDF file
            position: [x, y, z] start position
            orientation: [qx, qy, qz, qw] or None for upright

        Returns:
            body_id from PyBullet
        """
        if orientation is None:
            body_id = p.loadURDF(path, position)
        else:
            body_id = p.loadURDF(path, position, orientation)

        self.objects[name] = body_id
        return body_id

    def step(self):
        """Step the physics simulation forward one timestep."""
        p.stepSimulation()

    def get_time_step(self):
        """Return the simulation timestep in seconds."""
        return 1.0 / 240.0


    # Currently not used
    def reset(self):
        """Fast reset of the simulation without reconnecting."""
    
        p.resetSimulation()

        # restore search path
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # restore physics
        p.setGravity(0, 0, -9.81)

        p.setPhysicsEngineParameter(
            fixedTimeStep=1.0 / 240.0,
            numSolverIterations=100,
            numSubSteps=4,
            contactBreakingThreshold=0.001,
            enableConeFriction=True,
            constraintSolverType=p.CONSTRAINT_SOLVER_LCP_SI,
            globalCFM=0.00001,
        )

        # reload plane
        self.plane = p.loadURDF("plane.urdf")
        self._setup_ground_friction()

        # clear object tracking
        self.objects = {}

    def close(self):
        """Clean up and disconnect from PyBullet."""
        p.disconnect()
