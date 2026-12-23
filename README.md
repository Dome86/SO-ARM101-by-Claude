# SO-101 · Claude

A small web app that lets Claude control an **SO-101 robot arm**: you type a task in plain language
(“Put the red cube in the bin”), Claude looks through the cameras, plans, moves the arm and checks the result.
No training and no data collection are needed. It can also **play chess** against you on a small board.

![The app after a task: camera views on the left, Claude's log on the right](docs/screenshot-task.png)

The app runs in two modes with an **identical interface**:

- **Simulation** – a physics simulation of the SO-101 (MuJoCo) with cubes, bins and three cameras. For trying things out safely.
- **Real arm** – the SO-101 follower through LeRobot, with your own cameras.

It is modelled on the video [“Can Agent Control a Real Robot Arm?”](https://www.youtube.com/watch?v=qL5PtLVhsEk) by Nikodem Bartnik.

> **Status (December 2026):** The simulation is fully tested, including real Claude runs and chess games. On a **real
> SO-101** the app has moved the arm, calibrated a camera and had Claude pick up a small object and put it down
> elsewhere. That is one arm and a handful of runs, not a reliability test, and **chess on the real arm is still
> untried**. See [What has been tried on the real arm](#what-has-been-tried-on-the-real-arm) and follow the
> [checklist for the first start](#first-start-on-the-real-arm).

## Quick start (simulation)

Requirements: Python ≥ 3.11 and a Claude login (see [Claude access](#claude-access)).

```bash
git clone https://github.com/Dome86/SO-ARM101-by-Claude.git
cd SO-ARM101-by-Claude

# easiest in your existing LeRobot environment:
conda activate lerobot
pip install -e .

python -m so101_agent --sim
```

Then open <http://127.0.0.1:8101>, press **Motors on** and type a task.

Started without `--sim` or `--real`, the app opens what `mode` in `config.toml` says (the simulation, unless you change
it). Either way you can change over while it runs, with the **Simulation / Real arm** switch at the top.

Without a LeRobot environment (simulation only): `python -m venv .venv && source .venv/bin/activate && pip install -e .`

## The interface

| Area | What it does |
|---|---|
| **STOP** (or `Esc`) | Aborts the motion immediately and interrupts Claude. The arm holds its position. Nothing moves again until you press “Release STOP”. |
| Simulation / Real arm | The switch next to the status light changes what the app drives, without a restart. Going to the real arm connects to it with the saved settings and leaves its motors off; leaving it is refused while its motors are on. If the arm does not answer, the app stays where it was and says why. Claude's conversation starts anew after a change. |
| Control / Configuration | The two pages of the app. See [Configuration](#configuration). |
| Camera views | Live images from all cameras, optionally with the table coordinate grid. On the real arm also the “digital twin”. |
| Motors on/off | Switches the torque. “Off” moves the arm to the rest position first. |
| Home / Rest position | Folds the arm back (clear view of the table) or parks it. |
| Simulation | Choose the scene: cubes and a bin, cubes to sort, a chess board, or an empty table. |
| Chess | Appears when a chess board is set up: the position, whose turn it is, “New game”. See [Playing chess](#playing-chess). |
| Log | Everything Claude thinks, says and does: tool calls, the code it writes, camera images, errors. At the end: duration, time spent moving and cost. |
| Model / Effort | Which Claude model does the work and how thoroughly it thinks. `medium` is a good start; `high` thinks considerably longer. |

## Configuration

![The Configuration page](docs/screenshot-config.png)

Everything the app needs to know about your setup is in `config.toml`, and the **Configuration** page edits that file:

- **Arm · USB port** – the serial port, chosen from the USB serial adapters that are plugged in (“Look for ports”),
  the name of the LeRobot calibration, and after how long an idle, extended arm is folded back.
- **Cameras** – name, index, picture size and rotation of each camera. “Look for cameras” opens every camera of the
  computer for a moment and shows a picture of each, so you can tell which index is which and assign it with a click.
- **Joints** – angle corrections and extra joint limits (see [First start on the real arm](#first-start-on-the-real-arm)).
- **Motion limits** – top speed, table height, default grip force and the area the gripper may not leave.
- **Chess on the real arm** – where the board lies and how big its squares and pieces are.
- **Start-up · Claude** – whether the app opens the simulation or the real arm, the scene, and the default model and effort.

“Save” writes the file; values that cannot work (two cameras on one index, a limit the wrong way round, …) are refused
with the reason and nothing is written. The file is edited in place: your comments and everything the page does not show
stay as they are, and the previous version is kept as `config.toml.bak`. Saved settings take effect when the app
connects again – with “Save and reconnect”, with the Simulation / Real arm switch, or at the next start. You can still
edit the file by hand; `config.example.toml` explains every entry.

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
   are handled; for a promotion the arm moves the pawn and the app asks you to swap it for the new piece. (When you
   promote by clicking, the app asks which piece; a promotion read by the camera is taken to be a queen.)
4. **The camera checks** the board against the game, and learns the light anew each time they agree. A piece that ended up more than 5 mm off the middle of its square is
   put down once more. If the board and the game still disagree, Claude is told and looks into it.

![The simulated board from the camera above it](docs/chess-top-view.jpg)

### Which board and pieces work

The SO-101 is a small arm with thick fingers, so an ordinary chess set does not work. Found by trial in the simulation:

| | What works | Why |
|---|---|---|
| Squares | **30 mm** (playing area 24 × 24 cm) | Smaller leaves no room for the fingers between the pieces; larger no longer fits into the reach of the arm. |
| Position | Nearest edge of the playing area **12.5 cm** in front of the middle of the base; **13 cm** for a board that is 1.5–3 cm thick | Closer, the wrist camera collides with the arm; further away, the far rank is out of reach. On the real arm the app checks this before a game and names a distance that works. |
| Pieces | Slim: about **14 mm** thick where they are held, foot up to 18 mm, **24–38 mm** tall | The fingers come down diagonally, across the corners of the square. Pieces with the usual wide feet (20 mm and more on 30 mm squares) leave too little room. |
| Camera | One camera straight above the board, calibrated, that tells the pieces from the squares and the two colours apart | It reads your move, finds the pieces and checks the result. |

Measured in the simulation: in three random games the arm played 75 moves for one side (captures, moves to every
part of the board) without a failed move, a knocked-over piece or a disagreement between camera and game. A quiet move
takes about 12–18 s, a capture 25–30 s, and up to 45 s when a piece has to be put down a second time; pieces ended up
at most 6 mm from the middle of their square. In a game against Claude (Opus 5.5, medium effort) a move took 22–45 s
including thinking and cost about one cent.

Limits you should know about:

- On the **ranks furthest from the robot** the arm cannot reach straight down and has to lean. It therefore takes and sets
  down a piece along the same diagonal there; otherwise the piece arrives tilted and tips over the edge of its foot.
- **Before the arm reaches into the board** it compares the camera picture with the game. If they differ (your move is not
  made on the board yet, a piece has fallen over, a hand is in the picture) the arm does not move and Claude says why.
- The arm cannot see what a piece is, only that a square holds a white or a black piece. It relies on the game having
  started from the normal starting position and on every move being reported or recognised.
- The camera has to look at the board from (nearly) straight above. Seen at an angle the pieces cover the squares
  behind them; a camera that cannot tell the starting position apart is left out of the game, which is then played
  with clicked moves and the arm aiming at the middle of the squares.
- The board may lie up to 15 mm and 4° beside where the settings say: the camera finds it from the starting position. It
  was calibrated with the arm, so where it sees the board is where the arm finds it.
- **Chess on the real arm has not been tried yet.** The same code runs there (`[chess]` in `config.toml`, see
  `config.example.toml`), but real pieces, friction and camera images will need tuning: above all the size of the pieces,
  the height at which they are held and the light on the board. Follow the steps below for the first game.

### First chess game on the real arm

Do the [first start on the real arm](#first-start-on-the-real-arm) before this. Keep a finger on `Esc` (STOP) throughout.

1. **Camera first, with the table clear.** Mount the camera so that it looks straight down on where the board will be, then
   calibrate it with points at **both heights** (at least 8). With one height only, the arm aims at the middle of the squares.
2. **Board and pieces.** Squares of 30 mm; pieces about 14 mm thick 8 mm below their top, 24–38 mm tall. The board lies square in
   front of the base at the distance given above, and the box for captured pieces 20 cm in front of the base and 21.5 cm to the
   robot's right.
3. **Configuration page:** tick “Board in place”, enter the measured distance, board thickness, piece thickness and camera, and set the
   top speed to 40. Heights that differ from the usual ones go under `[chess] heights` in `config.toml`. Save and reconnect.
4. **Set up the pieces, Motors on, New game.** The robot's pieces stand nearest to the base. Read the note in the Chess panel:
   - *“a little off its configured place”* – fine, the game allows for it.
   - *“does not lie where it should”* or *“out of reach”* – move the board as it says and start again.
   - *“The board camera is not used”* – stop and improve light or camera position. Without the camera nothing checks where the pieces stand.
5. **First moves.** Let the arm play a pawn move and watch from the side: do the jaws pass the neighbours, is the piece held near its
   top, does it stand when released? Then let it capture something. Only then play on.
6. **Hands off the board** from the moment you press “I have moved” until the arm has folded away.

## Claude access

The app uses the [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk), i.e. the same login as Claude Code:

- **Claude subscription:** run `claude` in a terminal once and enter `/login`. The runs then count against your subscription quota.
- **API key:** alternatively set the `ANTHROPIC_API_KEY` environment variable; you are then billed per token.

The cost shown is the API equivalent of the tokens used. With a subscription it is a guide, not a bill.

## Real arm

### Setup

1. **Calibrate the arm** (if you have not done so yet) with `lerobot-calibrate`. The app uses this calibration
   (`~/.cache/huggingface/lerobot/calibration/robots/so_follower/<robot_id>.json`).
2. Start the app (`python -m so101_agent`), open the **Configuration** page and choose the serial port and the name of
   the calibration. (Or by hand: `cp config.example.toml config.toml` and enter the port from `lerobot-find-port` and
   the `robot_id` under `[real]`.)
3. Connect the **cameras** and add them on the same page: “Look for cameras” shows which index is which. (Or by hand:
   `python -m so101_agent cameras` saves one test image per index to `data/camera_test/`.) A good setup is
   - a **fixed camera** looking at the table from above or at an angle (e.g. `top`) and
   - optionally a camera on the gripper, which must be named `wrist`.

   On macOS the program that starts the app needs the camera permission. Start the app from a terminal that has it
   (the first `cameras` run asks for it); without it the cameras open but deliver no pictures.
4. The arm must stand so that the underside of the base is level with the table surface (otherwise adjust `table_z`).

### First start on the real arm

The first time, go through these steps in order and keep a hand on the power supply:

1. Put the arm in the rest position, plug it in and start `python -m so101_agent --real` – or, with the app already
   running, flip the switch at the top to **Real arm**. The motors stay **off** at first.
2. **Check the digital twin:** move the arm by hand and compare it with the “Digital twin” image. Every joint
   must move in the same direction and about the same distance. Small deviations can be corrected with `[real.offsets_deg]`.
   If a joint turns the wrong way round, **do not continue** – the calibration then does not match the model.
   **Look at the wrist roll in particular:** LeRobot's calibration takes whatever angle the wrist had as zero, and
   a wrong zero changes neither the position of the gripper nor anything else that is easy to see. Compare which way
   the gripper camera and the moving jaw point in the twin and on the arm. If they differ by a quarter turn, set
   `wrist_roll = -90` (or `90`) under `[real.offsets_deg]`; otherwise the jaws close across the direction the app
   reports and grasps miss.
3. Put the arm back in the rest position and press **Motors on**. The arm must stay still. (Connecting never
   switches the motors on by itself, and the arm may lie a little beyond the model's joint limits in the rest position.)
4. Press **Home** and watch. A low speed in `config.toml` is sensible to begin with
   (`[limits] max_speed_deg_s = 40`).
5. **Calibrate the camera** (below), then give a first simple task, e.g. “Move 10 cm above the centre of the table and back again”.

### Calibrating a camera

For Claude to convert pixels into table coordinates, every fixed camera needs a calibration. There are three ways:

- **By clicking** (reliable, 3 minutes): in the “Camera calibration” section press “Calibrate …”. The arm moves the closed
  gripper to a series of points, about 2 cm and about 10 cm above the table in turn, and each time you click on the gripper
  tip in the image. After at least 8 points (better 12–16) press “Compute and save”.
- **By Claude** (as in the video): give the task “Calibrate the camera top”. Claude moves to points, finds the
  gripper tip in the image by itself and checks the result. This takes longer and costs tokens.
- **From your own points**: send gripper-tip positions at several heights as `[u, v, x, y, z]` (pixel and robot
  coordinates in metres) to `POST /api/calibration/<camera>/projection`. On the test arm a script drove the arm to 32
  poses and looked for the lowest dark point that is not in the background.

With points at two heights the app fits the full camera projection, not a flat mapping of the table. That is exact for
a camera that looks at the table at an angle, too, and gives the position of the camera for the parallax correction.
The error it reports is that of each point predicted from the others. Points at one height only still give a
calibration, with a note: the gripper tip cannot touch the table, and for a camera at an angle a mapping taken 2 cm
above the table is off by about that much on it.

The calibration is stored in `data/camera_calibration_real.json` and stays valid as long as neither the camera nor the arm is moved.

## Safety

A language model is controlling real motors. The app therefore limits what can happen:

- **STOP** (the button, or Esc) halts the arm and blocks every further motion until you release it. Whatever Claude was
  doing when you pressed it is over for good: code of Claude's that is still running cannot move the arm after the
  release, and a task that was still connecting does not start.
- Every motion is **checked before it starts**: joint limits (the model's and your calibration's), no part of the arm below the
  table surface, and the gripper inside the allowed area – at the target and on the way there. Refused motions are
  returned to Claude with the reason.
- **Limited speed** and smooth trajectories; motions the arm cannot follow (obstacle, overload) are aborted.
- **No surprise at switch-on or switch-off:** connecting leaves the motors off, switching on holds the pose the arm is
  in, and before the motors go off – also when the app is ended – the arm lowers the gripper to just above the table
  so that it does not drop. If it cannot (STOP is active, the way is blocked), the motors stay on and the app asks
  whether to switch them off where the arm stands.
  Changing between simulation and real arm never moves anything: it is refused while Claude is working, while the
  arm is moving and while the real arm's motors are on.
- **Sag correction:** the servos stop a little short of the commanded angle under load (up to 14 mm at the gripper of
  the test arm). After each motion the app nudges the command until the measured angles match; it gives up and takes
  the nudge back when the joint does not respond, so it does not push against an obstacle.
- **Gentle gripper:** limited grip force, and after closing it does not keep pressing against the object.
- **Overheating protection:** if the arm stays stretched out for a long time while Claude is thinking, it folds itself back
  automatically (`auto_park_s`); when the motors are too hot, motions are refused – except folding the arm away.
- Claude has **only the robot tools**: no shell and no file access through Claude Code. The `run_python` tool does, however,
  run Python code written by Claude inside the app's process (for image processing and sequences of steps). The app
  can do whatever a Python program on your computer can do: it is a convenience for Claude, not a sandbox. The app
  therefore listens only on `127.0.0.1` and rejects requests from other websites and from pages served by other
  programs on your computer. Do not expose it to the network.
- It uses your Claude Code login, but none of your Claude Code settings, skills or project notes ("auto memory"): the
  robot's conversation starts from the app's own instructions only.

This is no substitute for supervision: stay with the real arm, keep the workspace clear and the power supply within reach.

## What has been tried on the real arm

One SO-101 follower with a fixed webcam about 60 cm away, looking at the table at an angle in dim light, and a camera
on the gripper. Figures are from single runs.

| | Result |
|---|---|
| Positioning | Eight points 4 cm above the table: commanded and measured position (from the encoders) agree within **about 1 mm** with the sag correction, up to 14 mm without. A ruler check of one pose agreed within about 5 mm. |
| Camera calibration | From 19 gripper-tip positions at three heights: each point predicted from the others is off by **2.0 mm on average, 5.7 mm at worst**. |
| Pick and place by Claude | A 3.5 cm plastic strawberry, found in the fixed camera, picked up, lifted 6 cm and put down **within 1 cm** of the target. It took two grasp attempts, 143 s and $0.32 (Opus 5.5, medium effort). |
| The same with `approach`/`grasp` | Same strawberry, after the changes described below: grasped at the **first attempt**, put down **within 5 mm** of the target, 82 s and $0.18, 7 tool calls. One run. |

What went wrong on the way, and what it taught:

- **The wrist-roll zero was a quarter turn off.** The first grasp run failed twice because the jaws closed across the
  direction the app reported. The digital twin showed it, once someone looked: the gripper camera pointed sideways on
  the arm and up in the twin. Hence the emphasis in the [checklist](#first-start-on-the-real-arm).
- **Look before closing.** The grasp that worked was the one where Claude stopped a few centimetres above the object and
  checked through the gripper camera that it sat between the jaws. Finding a dark red object by colour in a dim picture
  was 1–2 cm off. That way of grasping is now built in: `approach` stops above the object and returns the gripper
  camera's picture, `grasp` finishes from wherever Claude shifted the gripper to.
- **A soft object fooled the gripper.** The strawberry gave way under the jaws; they reached the position they were told
  to go to, and the app took that for "dropped" while the object was still there, held with hardly any force. The grip
  now follows an object that gives way and squeezes again, and "dropped" is reported only once the jaws have closed.
- **A blocked wrist.** Turning the wrist far in one direction was stopped: by its own end stop, as turning it by hand
  later showed (free from −167° to +168°). LeRobot's calibration treats the wrist roll as a full turn, so the app did not
  know. The servo's encoder also jumps at one angle, and a wrist that overshot it would be driven the long way round into
  the stop. Limits found like this go under `[real.limits_deg]` in `config.toml`.

Not tried or known to be weak on the real arm:

- Chess, objects other than the one above, and anything like a series of runs.
- What a code review changed afterwards has run in the simulation and on stand-ins for the arm only: parking before
  the motors go off and at exit, the calibration by clicking at two heights, the check of the allowed area along the
  way, the jaw direction of a turned grasp, and the behaviour around STOP.
- `approach`/`grasp` and `speed` on `pick`, `place` and `go_pose` came out of the first runs and have been used on the
  real arm in exactly one run. The grip that follows a yielding object has only been tested on a simulated gripper: in
  that run the strawberry was held firmly from the start.
- `holding_object` knows that the jaws were stopped, not by what: with the strawberry caught beside a jaw it said
  "holding". Confirm a grasp with a camera.
- The gripper camera is not calibrated; Claude uses its picture by eye.
- Occasionally a camera delivers no pictures after the app starts; starting the app again fixed it.

## How it works

```
Browser (task, STOP, cameras, log)
        │  HTTP + WebSocket
server.py ── agent.py ── Claude (Agent SDK) ──┐
        │                                     │ Tools: look, move_to, pick, approach, grasp,
        │                                     │ place, gripper, go_pose, run_python, chess_move, …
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
- `vision.py` contains the pixel ↔ table conversion (flat mapping or full camera projection), the coordinate grid and a
  simple colour detection.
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
camera conversion and calibration, the conversion of the real arm's servo values, the sag correction and the automatic
parking on a simulated servo, the grip on rigid, yielding and lost objects on a simulated gripper, what happens around
STOP, switching the motors off, hot motors and the allowed area (on an ideal stand-in arm), chess (moves, captures,
castling, moves that fail half-way, recognising the human's move with the camera), and the Configuration page, the
change between simulation and real arm and the app's own safety checks (with a stand-in for the arm).
They take about twelve minutes.

## Licence of the robot models

The MuJoCo model and the 3D meshes of the SO-101 come from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
(Apache-2.0). Details and changes: [NOTICE.md](NOTICE.md).
