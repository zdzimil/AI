import numpy as np
import matplotlib.pyplot as plt

# Fixed random seed, so the results can be reproduced.
rng = np.random.default_rng(42)

# 1. INPUT DATA: 10 x 10 pixels, 1 = black, 0 = white
# Class 0 = %, class 1 = /
def make_card(kind):
    image = np.zeros((10, 10))
    thickness = rng.integers(1, 3)

    # Diagonal line
    for row in range(10):
        image[row, 9 - row] = 1
        if thickness == 2 and row < 9:
            image[row, 8 - row] = 1

    # The percent sign has two extra markers.
    if kind == 0:
        image[0:2, 0:2] = 1
        image[8:10, 8:10] = 1

    # Shift the symbol by -1, 0 or 1 pixel in each direction.
    dr, dc = rng.integers(-1, 2, size=2)
    shifted = np.zeros((10, 10))
    for row in range(10):
        for col in range(10):
            if 0 <= row + dr < 10 and 0 <= col + dc < 10:
                shifted[row + dr, col + dc] = image[row, col]

    # Change 0-3 different pixels to simulate noise.
    pixels = shifted.reshape(100)
    noise = rng.choice(100, size=rng.integers(0, 4), replace=False)
    for i in noise:
        pixels[i] = 1 - pixels[i]
    return pixels


# 2. OUTPUT DATA: targets [1, 0] for %, [0, 1] for /
X_train = np.zeros((1000, 100))
Y_train = np.zeros((1000, 2))
used_cards = set()

for i in range(1000):
    kind = rng.integers(0, 2)
    card = make_card(kind)
    X_train[i] = card
    Y_train[i, kind] = 1
    used_cards.add(tuple(card))

# Generate 200 new test cards, without exact image duplicates.
X_test = np.zeros((200, 100))
Y_test = np.zeros((200, 2))
for i in range(200):
    kind = rng.integers(0, 2)
    card = make_card(kind)
    while tuple(card) in used_cards:
        kind = rng.integers(0, 2)
        card = make_card(kind)
    X_test[i] = card
    Y_test[i, kind] = 1
    used_cards.add(tuple(card))

# 3. HIDDEN LAYERS: 100 -> 8 -> 4 -> 2
W1 = rng.normal(0, 0.1, (100, 8))
W2 = rng.normal(0, 0.3, (8, 4))
W3 = rng.normal(0, 0.3, (4, 2))
b1 = np.zeros(8)
b2 = np.zeros(4)
b3 = np.zeros(2)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# @ means matrix multiplication: weighted sums of inputs.
def forward(X):
    A1 = sigmoid(X @ W1 + b1)
    A2 = sigmoid(A1 @ W2 + b2)
    O = sigmoid(A2 @ W3 + b3)
    return A1, A2, O


# 4. ERROR CALCULATION: E = (O1-y1)^2 + (O2-y2)^2
# Calculate the average error over all cards.
def error(O, Y):
    return np.mean(np.sum((O - Y)**2, axis=1))


# 5. ERROR CORRECTION: gradient descent and backpropagation
eta = 1.0
batch_size = 20
epochs = 60
history = []

A1, A2, O = forward(X_train)
print('Initial error:', error(O, Y_train))
print('Number of parameters:', W1.size + W2.size + W3.size + b1.size + b2.size + b3.size)

for epoch in range(epochs):
    # Shuffle the training cards before each epoch.
    order = rng.permutation(1000)

    for i in range(0, 1000, batch_size):
        ids = order[i:i + batch_size]
        X = X_train[ids]
        Y = Y_train[ids]
        A1, A2, O = forward(X)

        # Backpropagation: calculate all deltas before changing weights.
        D3 = 2 * (O - Y) * O * (1 - O)
        D2 = (D3 @ W3.T) * A2 * (1 - A2)
        D1 = (D2 @ W2.T) * A1 * (1 - A1)

        # Average gradient for each weight and bias.
        dW3 = A2.T @ D3 / batch_size
        dW2 = A1.T @ D2 / batch_size
        dW1 = X.T @ D1 / batch_size
        db3 = np.mean(D3, axis=0)
        db2 = np.mean(D2, axis=0)
        db1 = np.mean(D1, axis=0)

        # Gradient descent: w_new = w_old - eta * gradient
        W3 = W3 - eta * dW3
        W2 = W2 - eta * dW2
        W1 = W1 - eta * dW1
        b3 = b3 - eta * db3
        b2 = b2 - eta * db2
        b1 = b1 - eta * db1

    A1, A2, O = forward(X_train)
    E = error(O, Y_train)
    history.append(E)
    print('Epoch', epoch + 1, 'Error:', round(E, 6))

# TEST: no learning on test cards.
A1, A2, O = forward(X_test)
correct = 0
confusion = np.zeros((2, 2), dtype=int)
symbols = ['%', '/']

for i in range(200):
    actual = np.argmax(Y_test[i])
    predicted = np.argmax(O[i])
    confusion[actual, predicted] += 1
    if actual == predicted:
        correct = correct + 1

print('Correct cards:', correct, '/ 200')
print('Accuracy:', correct / 200 * 100, '%')
print('Test error:', error(O, Y_test))
print('Confusion matrix (rows = actual, columns = predicted; order: %, /):')
print(confusion)

# Plot the error during training.
plt.figure()
plt.plot(range(1, epochs + 1), history)
plt.xlabel('Epoch')
plt.ylabel('Average error E')
plt.title('Training error')
plt.grid()

# Display six test cards and their actual network outputs.
plt.figure(figsize=(9, 6))
for i in range(6):
    actual = np.argmax(Y_test[i])
    predicted = np.argmax(O[i])
    plt.subplot(2, 3, i + 1)
    plt.imshow(X_test[i].reshape(10, 10), cmap='gray_r', vmin=0, vmax=1)
    plt.title('True: ' + symbols[actual] + '  Predicted: ' + symbols[predicted]
              + '\nO1 = ' + str(round(O[i, 0], 3))
              + ', O2 = ' + str(round(O[i, 1], 3)))
    plt.axis('off')

plt.tight_layout()
plt.show()
