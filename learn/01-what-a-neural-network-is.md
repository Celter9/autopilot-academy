# Lesson 1: What a neural network is

## The idea

A normal program follows rules a person wrote. A neural network learns its own rules
from examples. In this project, one network learns to find the lane in thousands of
camera images, each labelled with where the lane really is, and another learns to steer
from what the sensors measure, copying the steering a good driver used at each moment.

## The parts

- **Input:** the numbers going in. The camera network's input is an image: 160 x 80
  pixels, each with red, green and blue values, so 38,400 numbers. The driving network's
  input is 32 LiDAR distances, 5 lane measurements, 2 sensor-health flags and the speed.
- **Neuron:** a tiny unit that multiplies each input by a **weight**, adds them up,
  then passes the result through an **activation function**. ReLU is the most common:
  it keeps positive values and turns negative ones into 0.
- **Weights:** the network's knobs. Ours have about 113,000 between them (80,475 in
  the camera network, 33,011 in the driving network). Learning means finding good values
  for these knobs.
- **Layer:** a group of neurons working side by side. A "deep" network has many layers,
  each building on the one before it, so early layers spot simple things like edges and
  later layers spot whole objects like a road curve.
- **Output:** the answer coming out. The camera network outputs 5 lane measurements;
  the driving network outputs a steering value and a confidence score.

## How it learns: training

1. **Forward pass:** give the network an example and let it guess the answer.
2. **Loss:** measure how wrong the guess was. In the app, this is the training error.
3. **Backpropagation:** work backwards through the layers to find how much each weight
   contributed to the mistake. That amount is the weight's **gradient**.
4. **Gradient descent:** nudge every weight a little in the direction that reduces the
   mistake. The size of the nudge is the **learning rate**.
5. Repeat for every example, many times over. One full pass through the data is an
   **epoch**.

If the error keeps falling, the network is learning. That falling line is exactly
what the Learning panel of the app shows live.

## Two words you'll hear a lot

- **Overfitting:** the network memorises its training examples instead of learning the
  general skill, like a student who memorises past papers but fails new questions. We
  check for it by testing on tracks the network never saw.
- **Generalisation:** the opposite, doing well on new examples. This is the real goal.

## Viva check

You should be able to answer these in your own words:

1. What does a weight do?
2. What is the loss, and what does it mean when it falls?
3. What do backpropagation and gradient descent each do?
4. What is overfitting, and how does this project detect it?
