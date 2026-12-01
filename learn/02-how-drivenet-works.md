# Lesson 2: How DriveNet works

DriveNet is the network that drives the car. It has 179,091 weights, and every part of
it shows up live on the right side of the app.

```
camera image (160 x 80 pixels)
  -> 4 CNN layers        "Inside the network" panel
  -> attention           the glow on "What the AI sees"
  -> memory (GRU)        the 16 x 8 grid of squares
  -> steering + confidence
```

## 1. The CNN layers: seeing

A **convolution** slides a small filter (3 x 3 or 5 x 5 pixels) across the image and
asks "does this patch look like my pattern?" at every position. The answer for every
position is a **feature map**: a picture of where that pattern appears. A layer has many
filters, so it produces many feature maps (DriveNet's layers have 24, 48, 96 and 128).

Each layer works on the previous layer's feature maps, so patterns build up:

| Layer | Picture size | Typically responds to |
|---|---|---|
| 1 | 80 x 40 | edges and colour changes |
| 2 | 40 x 20 | lines and simple shapes |
| 3 | 20 x 10 | road parts and cars |
| 4 | 20 x 10 | the whole scene |

The picture shrinks because of **stride 2**: the filter jumps two pixels at a time. That
throws away detail the network does not need and lets later filters see a wider area.

Two design ideas from the syllabus make the layers efficient:

- **Separable convolutions (Xception):** filter each channel on its own, then mix
  channels with a 1 x 1 convolution. Same job, far fewer weights.
- **Skip connections (ResNet):** each block adds its input back to its output, so
  gradients can flow straight through and the network trains reliably.

**Batch normalisation** rescales each layer's outputs to a steady range during training,
which makes learning faster and more stable. It remembers the average brightness and
contrast it saw in training, which is exactly why fog confuses it later.

## 2. Attention: deciding where to look

Layer 4 gives 200 positions (20 x 10). A 1 x 1 convolution scores each position, and a
**softmax** turns the scores into weights that add up to 1. The network then averages the
features using those weights, so important positions count more.

Those weights are the glow in the app. Watch it move to the car ahead just before the
network overtakes. It shows what the network used, but it is a clue, not a full
explanation of its decision.

## 3. Memory: the GRU

A single photo cannot tell you whether the car ahead is getting closer. A **GRU** (gated
recurrent unit, a lighter cousin of the LSTM) keeps 128 numbers of memory and updates
them with every new frame. Its **gates** decide how much old memory to keep and how much
new information to let in. The grid of squares in the app is that memory, live.

## 4. The outputs

- **Steering:** a number from -1 (full left) to 1 (full right), squashed into that range
  with **tanh**.
- **Confidence:** a second output estimates how wrong the steering might be. The app
  shows it as a percentage.

## How it was trained

- **Imitation learning:** an expert driver that knows the true road shape and traffic
  drove 30 tracks across the five settings. The network learned to copy its steering from
  images alone.
- **Recovery data:** the car was nudged off line now and then, while the label stayed the
  expert's correct steering, so the network learned to recover from mistakes.
- **Loss:** Huber loss on steering, weighted towards turns, because most driving is
  straight and a network that only goes straight would look good on average.
- **Augmentation:** images mirrored left to right (with the steering flipped) and
  brightness varied, so the network does not memorise exact pictures.
- **Validation:** tested on tracks it never saw, to check it generalises rather than
  memorises.

## Live learning in the app

- **Teach and Fix It** train a copy of the network in the background and swap it into
  the car every few steps.
- **Freeze layers 1–3 (transfer learning):** keep the early "seeing" layers fixed and
  train only the later ones. Faster, and less risk of breaking what already works.
- **Replay old data:** mix saved clear-weather frames into every batch. Turn it off and
  you can watch **catastrophic forgetting**: the network gets good at the new situation
  and worse at the old one.
- **Fix It is DAgger:** the network drives, the expert says what it should have done in
  each situation the network got itself into, and the network learns from that.
- **Learning rate:** how big each update step is. Try a high one and watch the training
  error jump around.

## Reading the app's network panels

- **Architecture strip:** every layer with its tensor shape, written channels × height ×
  width (24×40×80 means 24 feature maps of 40 × 80). The blue bar under a layer is its
  current activation. While the network learns, the green bar is the size of the
  **gradient** reaching that layer: the signal backpropagation uses to update it.
  Freeze conv 1–3 and their green bars drop to zero, because frozen layers receive no
  gradient.
- **Live network:** the last stages drawn as neurons and connections, from the real
  weights. A connection's colour is the signal it carries right now, weight × the
  sending neuron's activation: blue is positive, orange is negative, darker is stronger.
  Each neuron shows its 4 strongest inputs; hover over it to see all of its connections
  and its strongest weights, or hover over a connection to see its exact weight.
  Between the pooled features and the GRU, the weights shown are those of the GRU's
  candidate ("new memory") gate.
- **Inspector:** click a layer in the strip to see its feature maps, the attention map,
  the GRU memory or the outputs up close.
- **Evaluation:** crashes per km for each saved version on unseen tracks and weather.

## Viva check

1. What is a feature map, and why do later layers have smaller ones?
2. What do skip connections and separable convolutions each improve?
3. How does attention decide where to look, and what does the glow show?
4. Why does the network need memory (the GRU) at all?
5. Why does fog break a network trained on clear weather, and how does Fix It repair it?
6. What is catastrophic forgetting, and how does replaying old data prevent it?
