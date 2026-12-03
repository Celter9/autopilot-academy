# Lesson 2: How the driver works

The car drives the way real self-driving cars are built: separate sensors, a network
that turns each sensor's raw data into measurements, and a small network that fuses
the measurements and steers. Every part shows up live on the right side of the app.

```
camera image (160 x 80) --> camera network (CNN + attention) --> 5 lane measurements --+
LiDAR (32 laser rays)   --------------------------------------> 32 distances ---------+--> driving network --> steering
sensor health, speed    ---------------------------------------------------------------+    (fusion + GRU)
```

| Part | Weights | Trained |
|---|---|---|
| Camera network (CameraNet) | 80,475 | once, on labelled camera images |
| Driving network (DrivePolicy) | 33,011 | by imitation learning and DAgger; can keep learning live in the app |

## Why split it up

The first version of this project was **end-to-end**: one network went straight from
pixels to steering. It worked, but it learned whatever in the picture happened to help,
sky colour and car shapes included, so every change to how the world looked (new
settings, a new road) meant collecting new data and retraining. This is called
**distribution shift**.

Splitting perception from driving fixes that:

- The **driving network never sees pixels**. It reads distances and lane measurements,
  which mean the same thing in the city, at night or on the highway.
- The **camera network** has one narrow job, finding the lane, and is trained once with
  random colours (**domain randomization**) so it learns lanes, not looks.
- Each part can be tested on its own: is a crash a perception mistake or a driving one?

## 1. The LiDAR: measuring distance

A LiDAR fires laser beams and times the reflections. Ours fires 32 rays in a fan from
80° left to 80° right and measures up to 60 m. Each ray reports how far it went before
hitting something: a road edge or kerb, the highway's centre barrier, a car ahead, an
oncoming car, or nothing within range.

- It measures geometry directly, so lighting and colours do not affect it at all.
- It cannot see paint, so it does not know where the lane lines are. That is the camera's
  job.
- Fog scatters the beams (the range drops to 40 m in light fog and 22 m in heavy fog), and
  rain adds noise and lost returns.

The network reads each ray as a **closeness**, 1 − distance / 60 m, so near things give
big numbers.

In the app: the **LiDAR** chart in the architecture strip has one bar per ray, left to
right, as tall as the distance it measured and coloured by what it hit. Turn on **Show
rays** (or press V) to see the rays drawn on the road.

## 2. The camera network: finding the lane

This is a convolutional neural network (CNN):

| Layer | Picture size | Typically responds to |
|---|---|---|
| Conv 1 (24 filters) | 80 x 40 | edges and colour changes |
| Conv 2 (48) | 40 x 20 | lines and simple shapes |
| Conv 3 (96) | 20 x 10 | lane lines, kerbs |
| Conv 4 (128) | 20 x 10 | the road ahead as a whole |

- A **convolution** slides a small filter across the image and asks "does this patch look
  like my pattern?" at every position. The answer is a **feature map**.
- **Stride 2** makes the picture smaller at each step, so later filters see a wider area.
- **Separable convolutions (Xception):** filter each channel on its own, then mix channels
  with a 1 x 1 convolution: the same job with far fewer weights.
- **Skip connections (ResNet):** each block adds its input back to its output, so
  gradients flow straight through and training is reliable.
- **Batch normalisation** keeps each layer's outputs in a steady range during training.

Then **spatial attention**: a 1 x 1 convolution scores each of the 200 positions of
Conv 4, a **softmax** turns the scores into weights that add up to 1, and the features
are averaged with those weights. The glow in the inspector is where the camera network
is looking.

The output is 5 **lane measurements**:

1. **position**: where the car is across the road, measured from the centre line (your inner lane is at −1.6 m, the outer lane at −4.8 m)
2. **heading**: the angle between the car and the road
3. **bend at 12 m, 25 m and 45 m**: how far the road curves away at those distances

Each comes with an **uncertainty** (σ). The network learns it with a Gaussian likelihood
loss: it is rewarded for saying "I am unsure" exactly when it tends to be wrong. Faded
lines and heavy fog make it unsure, and the driving network sees that.

It is **supervised regression**: the simulator knows the true lane measurements for
every image, so the labels are exact. The loss is a Huber loss on the measurements plus
the uncertainty term.

## 3. The driving network: fusing and steering

1. **Ray encoder:** two 1-D convolutions slide along the fan of rays (each ray also gets
   its angle as input). They spot patterns across neighbouring rays: a gap, a wall, a car.
2. **Ray attention:** a softmax over the 32 rays decides which directions matter right
   now, for example the car ahead just before overtaking.
3. **Fusion:** the LiDAR features, the 5 lane measurements, two **sensor health** flags
   (is the LiDAR working, is the camera working) and the speed are joined into one
   vector of 64 values.
4. **Memory (GRU):** a single moment cannot tell you whether the car ahead is getting
   closer. A GRU (gated recurrent unit) keeps 64 numbers of memory and updates them every
   decision; its **gates** decide how much old memory to keep.
5. **Outputs:** steering from −1 (full left) to 1 (full right), squashed with **tanh**,
   and an uncertainty shown as confidence.

## How it was trained

- **Imitation learning:** an expert driver that knows the true road and traffic drove 60
  tracks across the five settings (180,000 decisions). The driving network learned to
  copy its steering from the sensor readings alone. No pictures are needed for this, so
  the data takes seconds to record.
- **Realistic camera errors:** during training, the lane measurements get noise as large as
  the camera network's real error, and part of every batch uses the camera network's
  actual estimates. So the driving network learns not to trust the camera blindly; it can
  cross-check the lane position against the kerb distances from the LiDAR.
- **DAgger, for both networks:** the trained driver drives on its own and drifts into
  situations the expert never shows. The expert labels every moment with the right
  steering, and the simulator labels every camera image with the true lane, and both
  networks are retrained on that.
- **V4 Robust, sensor dropout:** in 15% of training clips the LiDAR is switched off, in
  15% the camera, and in 15% the LiDAR is noisy, with the health flags set to match. V4
  learns to drive on whichever sensor is left.
- **Loss:** Huber loss on steering, weighted towards turns (most driving is straight),
  plus an uncertainty term.
- **Validation:** every version is tested by driving tracks it never saw, in all five
  settings, with the real camera network in the loop.

## Live learning in the app

- **Teach and Fix It** train a copy of the driving network in the background and swap it
  into the car every few steps. Only the small driving network learns live; the camera
  network stays fixed.
- **Freeze LiDAR encoder (transfer learning):** keep the ray encoder and ray attention
  fixed and train only fusion, memory and steering.
- **Replay old data:** mix saved expert clips into every batch. Turn it off to watch
  **catastrophic forgetting**.
- **Fix It is DAgger:** the network drives, the expert says what it should have done.
- **Learning rate:** how big each update step is.

## Reading the app's network panels

- **Architecture strip:** the camera branch on top, the LiDAR branch below, both joining
  the fused part on the right. The light bar under a part is its activation; while the
  network learns, the dark bar is the size of the **gradient** reaching it. Freeze the
  LiDAR encoder and its gradient bars drop to zero.
- **Live network:** the last stages (fusion → GRU → dense → steering) drawn as neurons
  and connections from the real weights, coloured by the signal each connection carries
  right now: blue positive, orange negative. Hover for exact numbers.
- **Inspector:** click a part to see it up close: the camera image and attention, feature
  maps, the lane measurements next to the truth, the LiDAR scan, the ray encoder's
  features, the ray attention, the fused values, the GRU memory, the outputs.
- **Evaluation:** crashes per km for each saved version on unseen tracks, in each
  weather and with each sensor switched off.

## Viva check

1. Why does an end-to-end pixel network need retraining when the world's look changes,
   and why does the fused design not?
2. What can the LiDAR see that the camera cannot, and the other way round?
3. What is a feature map, and why do later layers have smaller ones?
4. How does attention work, and what do the camera glow and the ray attention show?
5. How does the camera network learn its own uncertainty, and why is that useful?
6. Why train the driving network on noisy lane measurements instead of perfect ones?
7. What is DAgger, and why did it help the camera network too?
8. How does V4 keep driving when a sensor fails?
9. What is catastrophic forgetting, and how does replaying old data prevent it?
