# The G1 demo: real2sim2real notes (cameras, images, motion onset)

What the G1 simulation demo
([gr00t-sonic.md](gr00t-sonic.md#simulation-demo-the-g1-through-the-protocol))
takes from real robots, what exists only in simulation, and what that means
before a physical G1. Most of it is about the robot camera, the one input
whose real-world counterpart the checkpoint has never seen. The measurements
are from 2026-11-20 on the Strix Halo of the other pages (Ryzen AI Max+ 395,
Radeon 8060S), vla-hip BF16, 4 flow steps, the VLA asked at 5 Hz, unless a
section says otherwise. Questions and short answers:
[g1-demo-faq.md](g1-demo-faq.md#8-cameras-and-real2sim2real). Chinese:
[g1-real2sim2real-zh.md](g1-real2sim2real-zh.md).

These are notes, not a finished study: the open questions are in section 7,
and the practical work stopped there.

## 1. In short

- The checkpoint's eyes exist only in simulation. Its training images come
  from a virtual camera on the pelvis looking at a grey scene; a G1 has no
  pelvis camera and does not stand in a grey room.
- The image does not touch balance. GEAR-SONIC balances from the body state:
  of 50 closed-loop runs with the image or the scene changed, one fell, in
  the lunge, as one of 37 in the original scene did.
- The image does change how a motion is done. With the training view, about
  half the lunges are deep (pelvis 0.48-0.49 m); with any image the model has
  not seen (still photos, realistic scenes, only the floor or only the
  background changed), about one in eight (18 of 37 against 6 of 50, Fisher
  p = 0.0002).
- A larger problem has nothing to do with the camera. With the training view,
  about one run in five asks "walk" and the robot marches in place for 5-10 s
  before walking off. It happens when the robot has come to rest before the
  instruction: 9 of 10 such runs were late against 4 of 47 others
  (p = 7e-7).
- Three runs per setting misled twice on the way (section 5); the baseline
  itself varies, and about 20 runs per setting were needed.

## 2. The chain: real, then simulation, then real

| part | taken from the real world | in the simulation |
|------|---------------------------|-------------------|
| motions | motion capture (BONES-SEED), turned into GEAR-SONIC motion tokens by NVIDIA's demo corpus | replayed through GEAR-SONIC in physics to make the dataset |
| whole-body controller | GEAR-SONIC, NVIDIA's controller for the real G1; no camera input | as released |
| deployment parameters (gains, joint orders, observation layout) | NVIDIA's G1 deployment code, `gear_sonic_deploy` | as released |
| robot model | NVIDIA's G1 MJCF; it has a `head_camera` that nothing uses | as released |
| camera | nothing real | a virtual pelvis camera, added by the dataset's author: 15 cm ahead of the pelvis, level, 60° vertical field of view, 640x480, over a grey backdrop and tiled floor |

The dataset, `wsagi/SONIC-VLA-BonesSeed-V2`, says so in its card: 54 episodes,
12,630 frames at 50 fps, 8 prompts; each `(token, ego_rgb, proprio)` frame
recorded while the tokens were "replayed through the SONIC WBC (real
physics)", that is, in a physics simulation; generation code in
[vitorcen/LeSONIC](https://github.com/vitorcen/LeSONIC). No frame comes from
a real camera.

## 3. Cameras

### On a real G1

Unitree's published configuration (not checked on hardware; versions can
differ): an Intel RealSense D435i (RGB and stereo depth) and a Livox MID-360
lidar, both in the head. There is no camera on the pelvis or the wrists as
standard. Balance and locomotion run on joint encoders and the IMU; the
cameras serve perception (objects, obstacles, mapping).

### In the simulation

| camera | where | used for | seen by the model |
|--------|-------|----------|-------------------|
| `ego` (pelvis), added by `bench/gr00t_sonic_loop.py` | 15 cm ahead of the pelvis, level, 60° | the VLA's only image, one 640x480 frame per call: the "robot camera (VLA input)" inset of the videos | yes |
| a free camera following the pelvis | 3.2 m behind and above | the third-person view of the rendered videos | no |
| `head_camera`, in the MJCF | 0.45 m above the torso origin, tilted 0.8 rad | nothing | no |

The pelvis camera is there only because GR00T is a vision-language-action
model: its input must hold an image, and the dataset's author rendered one
from the pelvis in simulation. GEAR-SONIC needs no camera. Whether the robot
is level comes from the state, not the picture: the VLA's state ends in the
gravity direction (3 values), and GEAR-SONIC reads the pelvis angular velocity
and gravity direction of the last 10 frames (an IMU on a robot). The demo's
"fallen" count uses the pelvis height and is not part of the control.

## 4. Measurements

### Open loop: only the image replaced

The open-loop samples of `bench/gr00t_sonic.py` (216: 4 frames from each of
the 54 episodes), with prompt, state and noise unchanged and only the image
replaced; two noise seeds; the motion tokens against the recorded ones (MSE,
and the share equal to the recorded value on the 1/16 grid):

| image | token MSE | change | FSQ match |
|-------|----------:|-------:|----------:|
| the episode's own frame (training view) | 0.00264 | | 69.5% |
| another sample's frame (same scene, other pose and time) | 0.00301 | +14% | 67.6% |
| uniform grey (the frames' mean colour) | 0.00406 | +54% | 61.5% |
| real photo: a garage, from about pelvis height | 0.00455 | +72% | 61.9% |
| black | 0.00508 | +92% | 59.2% |
| real photo: a desk | 0.00527 | +100% | 60.2% |

By prompt, `stand` and `jump on one leg` hardly change; `do a forward lunge`
(0.00166 to 0.00629 with the garage photo), `kick` and `squat` change most.
The model wants a scene it knows more than the details of the frame.

### Closed loop: a still photo in place of the camera

The demo's default script with each rendered frame replaced by one image
(the rendering still runs, so the GPU load is the same), three runs each: the
three replacements (garage, desk, uniform grey) gave no fall, no deep lunge
in 9 runs (0.55-0.56 m), and the walk late or not started in 4 of 9. The
three control runs that session happened to be all deep and all on time,
which made the walk look image-driven; section 5 has the larger baseline that
says otherwise.

### Closed loop: realistic scenes

The client's rendering scene (physics runs its own, unchanged) with
CC0 assets from Poly Haven: indoor HDRIs as the skybox (`lebombo`, a living
room; `autoshop_01`, a garage; `empty_warehouse_01`, a warehouse), converted
to cube faces; photographed floors (`laminate_floor_02`,
`concrete_floor_worn_001`); and in two variants six visual-only boxes
(`wood_cabinet_worn_long`). The view now changes as the robot moves:

![the robot camera in the grey training scene, the living room, the garage, the warehouse and the living room with props, at three headings](img/g1_real2sim_scenes.jpg)

Seven variants (only the floor, only the background, living room, garage,
warehouse, living room and garage with props), three runs each: 1 fall in
21 (the garage, in the lunge at 17.6 s), deep lunges 4 of 21, the walk late
or not started 8 of 21. No variant stood out from the others with three
runs each.

### The baseline, and 20 runs against 20

Every recorded run of the default script in the original scene, 2026-11-13
to 11-20 (17 runs: the v0.3.3 page's sessions, the call-rate sweep's 5 Hz
runs, the controls above), gives the lunge two modes, deep (0.48-0.49 m) or
shallow (0.55-0.56 m), 11 of 17 deep, and the walk late or not started in 4
of 17. Then 20 runs of
the original scene against 20 of the living room, interleaved, with each
call's tokens logged:

| | original scene | living room | Fisher p |
|-|---------------:|------------:|---------:|
| fell | 1 of 20 (17.3 s, in the lunge) | 0 of 20 | |
| deep lunge (below 0.52 m) | 7 of 20 | 2 of 20 | 0.13 |
| walk late (over 3 s) or not started | 4 of 19 | 4 of 20 | 1.00 |

All runs together, the original scene against any image the model has not
seen (still photos, scenes, the living room): deep lunges 18 of 37 against
6 of 50 (p = 0.0002); falls 1 of 37 against 1 of 50, both in the lunge.

### Walk onset from rest

In the late runs the VLA had switched: from the first call after the switch
the chunks lie nearer the walking runs' tokens than the standing ones (their
mean over the chunk, the nearer of two centroids; that does not tell marching
in place from walking off). The robot marched: knees through 0.6-1.4 rad,
about 0.4-0.5 m and under 16° of turn in 5-10 s, then walked; one run stood
still for the whole 13 s. What the late runs shared was the body at the
switch: the joint speed RMS over the last 0.5 s below 0.8 rad/s, the robot at
rest after the 4 s of stand.

The instruction moved earlier and later to test it, 20 runs each against the
20 above (original scene; the walk 13 s in each):

| "walk" asked | at rest at the switch | late or not started | fell |
|--------------|----------------------:|--------------------:|-----:|
| 1 s after the lunge (24 s) | 0 of 19 | 2 of 19 | 1 of 20 (25.1 s, walking straight out of the lunge) |
| 4 s, the default (27 s) | 4 of 19 | 4 of 19 | 1 of 20 (17.3 s, in the lunge) |
| 7 s (30 s) | 6 of 19 | 7 of 19 | 1 of 20 (25.4 s, standing after the lunge) |

The longer the stand, the more lunges came to rest and the more walks were
late (trend p = 0.053; 1 s against 7 s, p = 0.12). At rest, 9 of 10 were
late; in motion, 4 of 47 (p = 7e-7). The two late runs at 1 s were slow
(RMS 1.0 and 1.7) but not at rest, so rest is the main cause and not the
only one. The dataset card says this version's augmentation targets starting
motions from standing; that this case is one it covers less is a guess.

## 5. Potential issues

Each with what it would mean on a physical G1:

1. **Walk onset from rest** (about one run in five in the default script;
   most of them when the robot is at rest). The operator says walk and the
   robot marches in place. Independent of the camera and of the engine: it
   is the checkpoint and controller's behaviour, and a robot will show it
   too.
2. **Motion style shifts with the image.** Any image outside the training
   views makes the shallow lunge the norm. A pelvis camera at the right pose
   does not fix it (the garage photo was taken from about pelvis height): the
   content and the image quality have to match too.
3. **No camera on the pelvis of a G1.** The head camera's view (higher,
   tilted) is not the training view; it has not been tried.
4. **No safe image to fall back on.** A uniform grey frame is as foreign as a
   real photo (the one run that never walked among the still images was the
   grey one).
5. **Falls around the lunge**, about 1 in 30-40 runs in every setting: in the
   lunge, standing right after it, or walking straight out of it.
6. **Run-to-run variation hides effects.** The noise is sampled at every
   call and the timing differs, so three runs per setting showed an image
   effect on the walk that 20 runs did not (section 4, "a still photo" and
   "20 runs against 20"), and three original runs looked all deep where 37
   showed half.

## 6. Guidance for sim2real

- Judge by the task, not only by falls: onset time, depth or distance, the
  style of each motion, per instruction, against a baseline measured in the
  same session, about 20 runs per setting.
- Test the layers apart: balance (GEAR-SONIC, the physics and the drives) on
  a gantry; decisions (the VLA, the images) in simulation and offline.
- Visual data first: domain randomization in simulation (backgrounds,
  floors, light, camera pose, noise and blur) and a new dataset, or images
  from the robot's own camera, then fine-tuning. For a fixed demo site, a grey
  backdrop and a floor like the training one, with a pelvis camera at the
  simulated pose.
- Watch the decisions at run time: if "walk" has not moved the robot in about
  3 s, ask again; keep "stand" as the fallback, which GEAR-SONIC holds safely.
  Do not leave the robot at rest for long before "walk" (1-2 s of stand after
  a motion, not 4 or more; 1 s had a fall walking straight out of the lunge).
  Neither is tested beyond section 4.
- Checks that need no robot: realistic scenes in the simulation (section 4),
  the `head_camera` view, image noise and blur, added observation latency,
  and a real camera's frames offline.

None of this concerns vla-hip itself: its latency, outputs and protocol do
not depend on where the image comes from, and a new checkpoint or more views
run the same way.

## 7. Open, and not done

- Whether 1-2 s of stand before "walk" lowers the late walks with
  significance (about 60 runs per setting), and whether asking again after
  3 s recovers them.
- In the late runs, whether the VLA's tokens are marching in place or the
  controller does not turn walking tokens into forward motion (an offline
  comparison of their tokens with on-time runs).
- The `head_camera` view, image noise and blur, observation latency.
- A real camera's latency from exposure to action.
- The demo site captured as a 360° panorama and floor photos, as a
  real2sim scene.

## 8. How it was measured

All runs use the demo of v0.3.4 (`bench/gr00t_sonic_demo.py`, whose engine
outputs are v0.3.3's bit for bit) with temporary changes that are not in the
repository: the rendered frame replaced by an image (`SONIC_EGO_IMAGE`),
the client's rendering scene replaced (`SONIC_SCENE`, the physics scene
unchanged), each call's tokens logged, and the script's timing changed with
`--script` and `--seconds`. Each run started on a quiet GPU, the settings
interleaved. Scripts, assets and logs are on the measuring machine (not in
git): `outputs/sonic_demo/real2sim/` (scripts and the CC0 assets),
`outputs/sonic_demo/{ego,scene,n20,onset}/runs/` (the logs). The two real
photos (a FoundationStereo demo image and Middlebury's motorcycle scene) were
used locally only.
