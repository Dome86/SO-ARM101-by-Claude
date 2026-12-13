# SO-101 · Claude

A small web app that lets Claude control an **SO-101 robot arm**: you type a task in plain language
(“Put the red cube in the bin”), Claude looks through the cameras, plans, moves the arm and checks the result.
No training and no data collection are needed. It can also **play chess** against you on a small board.

![The app after a task: camera views on the left, Claude's log on the right](docs/screenshot-task.png)

The app runs in two modes with an **identical interface**:

- **Simulation** – a physics simulation of the SO-101 (MuJoCo) with cubes, bins and three cameras. For trying things out safely.
- **Real arm** – the SO-101 follower through LeRobot, with your own cameras.

It is modelled on the video [“Can Agent Control a Real Robot Arm?”](https://www.youtube.com/watch?v=qL5PtLVhsEk) by Nikodem Bartnik.

> **Status:** The simulation is fully tested (including real Claude runs and chess games). The driver for the real arm is
> written but **not yet tried on hardware**. Please follow the [checklist for the first start](#first-start-on-the-real-arm).

## Quick start (simulation)

Requirements: Python ≥ 3.11 and a Claude login (see [Claude access](#claude-access)).

```bash
git clone https://github.com/Dome86/so101-claude-agent.git
cd so101-claude-agent

# easiest in your existing LeRobot environment:
conda activate lerobot
pip install -e .

python -m so101_agent --sim
```

Then open <http://127.0.0.1:8101>, press **Motors on** and type a task.

Without a LeRobot environment (simulation only): `python -m venv .venv && source .venv/bin/activate && pip install -e .`

## The interface

| Area | What it does |
|---|---|
| **STOP** (or `Esc`) | Aborts the motion immediately and interrupts Claude. The arm holds its position. Nothing moves again until you press “Release STOP”. |
| Camera views | Live images from all cameras, optionally with the table coordinate grid. On the real arm also the “digital twin”. |
| Motors on/off | Switches the torque. “Off” moves the arm to the rest position first. |
| Home / Rest position | Folds the arm back (clear view of the table) or parks it. |
| Simulation | Choose the scene: cubes and a bin, cubes to sort, a chess board, or an empty table. |
| Chess | Appears when a chess board is set up: the position, whose turn it is, “New game”. See [Playing chess](#playing-chess). |
| Log | Everything Claude thinks, says and does: tool calls, the code it writes, camera images, errors. At the end: duration, time spent moving and cost. |
| Model / Effort | Which Claude model does the work and how thoroughly it thinks. `medium` is a good start; `high` thinks considerably longer. |

## Playing chess

![A chess game against Claude in the simulation](docs/screenshot-chess.png)

In the simulation: choose the scene **Chess board**, press **Motors on** and then **New game** (as white or black).
Click one of your pieces and then the target square. A virtual hand makes your move on the simulated board, Claude
thinks, and the arm plays its answer: it picks the piece up, sets it down, drops a captured piece into the box next to
the board first, and folds away to the side so that you and the camera can see the board.

How a move is made:

1. **You move.** The app knows the rules ([python-chess](https://python-chess.readthedocs.io)) and accepts legal moves only.
   On the real board you make your move by hand and press **I have moved**: the camera above the board sees which squares
   are occupied by which colour and finds the one legal move that fits. (Clicking the move in the app works as well.)
2. **Claude chooses** its move and calls the tool `chess_move`, for example with `Nf6` or `exd5`. An illegal move is refused
   with the list of legal ones.
3. **The arm plays it.** Before it reaches for a piece, the camera finds where the piece really stands on its square
   (to about 2 mm), because neither people nor the arm put pieces exactly in the middle. Castling, en passant and captures
   are handled; for a promotion the arm moves the pawn and the app asks you to swap it for the new piece.
4. **The camera checks** the board against the game. A piece that ended up more than 5 mm off the middle of its square is
   put down once more. If the board and the game still disagree, Claude is told and looks into it.

![The simulated board from the camera above it](docs/chess-top-view.jpg)

### Which board and pieces work

The SO-101 is a small arm with thick fingers, so an ordinary chess set does not work. Found by trial in the simulation:

| | What works | Why |
|---|---|---|
| Squares | **30 mm** (playing area 24 × 24 cm) | Smaller leaves no room for the fingers between the pieces; larger no longer fits into the reach of the arm. |
| Position | Nearest edge of the playing area **12.5 cm** in front of the middle of the base | Closer, the wrist camera collides with the arm; further away, the far rank is out of reach. |
| Pieces | Slim: about **14 mm** thick where they are held, foot up to 18 mm, **24–38 mm** tall | The fingers come down diagonally, across the corners of the square. Pieces with the usual wide feet (20 mm and more on 30 mm squares) leave too little room. |
| Camera | One camera straight above the board, calibrated, that tells the pieces from the squares and the two colours apart | It reads your move, finds the pieces and checks the result. |

Measured in the simulation: in three random games the arm played 75 moves for one side (captures, moves to every
part of the board) without a failed move, a knocked-over piece or a disagreement between camera and game. A quiet move
takes about 12–18 s, a capture 25–30 s, and up to 45 s when a piece has to be put down a second time; pieces ended up
at most 6 mm from the middle of their square. In a game against Claude (Opus 5.5, medium effort) a move took 22–45 s
including thinking and cost about one cent.

Limits you should know about:

- On the **two ranks furthest from the robot** the arm cannot reach straight down and has to lean. Pieces are set down
  less precisely there (up to 12 mm off before the correction); the camera check catches this and the arm puts the piece
  down again, which costs about 15 s.
- The arm cannot see what a piece is, only that a square holds a white or a black piece. It relies on the game having
  started from the normal starting position and on every move being reported or recognised.
- **Chess on the real arm has not been tried yet.** The same code runs there (`[chess]` in `config.toml`, see
  `config.example.toml`), but real pieces, friction and camera images will need tuning: above all the size of the pieces,
  the height at which they are held and the light on the board.

## Claude access

The app uses the [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk), i.e. the same login as Claude Code:

- **Claude subscription:** run `claude` in a terminal once and enter `/login`. The runs then count against your subscription quota.
- **API key:** alternatively set the `ANTHROPIC_API_KEY` environment variable; you are then billed per token.

The cost shown is the API equivalent of the tokens used. With a subscription it is a guide, not a bill.

## Real arm

### Setup

1. **Calibrate the arm** (if you have not done so yet) with `lerobot-calibrate`. The app uses this calibration
   (`~/.cache/huggingface/lerobot/calibration/robots/so_follower/<robot_id>.json`).
2. `cp config.example.toml config.toml` and enter the serial port (`lerobot-find-port`) and the `robot_id` under `[real]`.
3. Connect the **cameras**, find their indices with `python -m so101_agent cameras` (saves one test image each to
   `data/camera_test/`) and enter them in `config.toml`. A good setup is
   - a **fixed camera** looking at the table from above or at an angle (e.g. `top`) and
   - optionally a camera on the gripper, which must be named `wrist`.
4. The arm must stand so that the underside of the base is level with the table surface (otherwise adjust `table_z`).

### First start on the real arm

The first time, go through these steps in order and keep a hand on the power supply:

1. Put the arm in the rest position, plug it in and start `python -m so101_agent --real`. The motors stay **off** at first.
2. **Check the digital twin:** move the arm by hand and compare it with the “Digital twin” image. Every joint
   must move in the same direction and about the same distance. Small deviations can be corrected with `[real.offsets_deg]`.
   If a joint turns the wrong way round, **do not continue** – the calibration then does not match the model.
   **Look at the wrist roll in particular:** LeRobot's calibration takes whatever angle the wrist had as zero, and
   a wrong zero changes neither the position of the gripper nor anything else that is easy to see. Compare which way
   the gripper camera and the moving jaw point in the twin and on the arm. If they differ by a quarter turn, set
   `wrist_roll = -90` (or `90`) under `[real.offsets_deg]`; otherwise the jaws close across the direction the app
   reports and grasps miss.
3. Put the arm back in the rest position and press **Motors on**. The arm must stay still.
4. Press **Home** and watch. A low speed in `config.toml` is sensible to begin with
   (`[limits] max_speed_deg_s = 40`).
5. **Calibrate the camera** (below), then give a first simple task, e.g. “Move 10 cm above the centre of the table and back again”.

### Calibrating a camera

For Claude to convert pixels into table coordinates, every fixed camera needs a calibration. There are two ways:

- **By clicking** (reliable, 2 minutes): in the “Camera calibration” section press “Calibrate …”. The arm moves to a series of
  points just above the table, and each time you click on the gripper tip in the image. After 6–8 points press “Compute and save”.
- **By Claude** (as in the video): give the task “Calibrate the camera top”. Claude moves to points, finds the
  gripper tip in the image by itself and checks the result. This takes longer and costs tokens.

The calibration is stored in `data/camera_calibration_real.json` and stays valid as long as neither the camera nor the arm is moved.

## Safety

A language model is controlling real motors. The app therefore limits what can happen:

- **STOP** halts the arm and blocks every further motion until you release it.
- Every motion is **checked before it starts**: joint limits (the model's and your calibration's), no part of the arm below the
  table surface, target inside the allowed area. Refused motions are returned to Claude with the reason.
- **Limited speed** and smooth trajectories; motions the arm cannot follow (obstacle, overload) are aborted.
- **Gentle gripper:** limited grip force, and after closing it does not keep pressing against the object.
- **Overheating protection:** if the arm stays stretched out for a long time while Claude is thinking, it folds itself back
  automatically (`auto_park_s`); when the motors are too hot, motions are refused.
- Claude has **only the robot tools**: no shell and no file access through Claude Code. The `run_python` tool does, however,
  run Python code written by Claude inside the app's process (for image processing and sequences of steps). The app
  therefore listens only on `127.0.0.1` and rejects requests from other websites. Do not expose it to the network.

This is no substitute for supervision: stay with the real arm, keep the workspace clear and the power supply within reach.

## How it works

```
Browser (task, STOP, cameras, log)
        │  HTTP + WebSocket
server.py ── agent.py ── Claude (Agent SDK) ──┐
        │                                     │ Tools: look, move_to, pick, place, gripper,
        │                                     │ go_pose, run_python, chess_move, …
     robot.py  ◄──────────────────────────────┘
   (checks, trajectories, STOP)
        │
   ┌────┴─────────────┐
backends/sim.py   backends/real.py
 (MuJoCo physics)  (LeRobot, Feetech servos, OpenCV cameras)
```

- `kinematics.py` converts between joint angles and the grasp position (based on the MuJoCo model of the SO-101) and
  checks for collisions with the table.
- `robot.py` is the only place that executes motions – the same code for the simulation and the real arm.
- `vision.py` contains the pixel ↔ table conversion, the coordinate grid and a simple colour detection.
- `chess_game.py` holds the chess game: the geometry of the board, how a move becomes grasps, and reading the board from the camera.
- `prompt.py` describes the arm to Claude: coordinate system, reach, gripper geometry, how to work.

Coordinates: origin at the bottom centre of the base, **x forward, y to the left, z up**, table surface at z = 0, everything in metres.

### What the SO-101 can do – and what it cannot

- Grasping straight down from above works about **11–29 cm** in front of the base and up to about 7 cm height. Further out or
  higher the gripper has to be flatter (up to about 40 cm). Claude knows these limits and chooses the angle itself.
- The arm has 5 axes: the gripper always points away from the base; only the rotation about its own axis is free.
- The gripper opens to about 65 mm.

## Tests

```bash
pip install pytest
python -m pytest
```

The tests run without hardware and without Claude: kinematics, picking and placing in the simulation, STOP, blockage detection,
camera conversion, the conversion of the real arm's servo values, and chess (moves, captures, castling, recognising the
human's move with the camera). They take about three minutes.

## Licence of the robot models

The MuJoCo model and the 3D meshes of the SO-101 come from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
(Apache-2.0). Details and changes: [NOTICE.md](NOTICE.md).
