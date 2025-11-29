import numpy as np
import matplotlib.pyplot as plt

# Load both files
f = np.load("summaries.npz")

# Slice from index 5 onward for f2

start = 40

# Keep full arrays from f1
epoch = f["epoch"][start:]

train_loss = f["train_loss"][start:]
valid_loss = f["valid_loss"][start:]

# Plot
plt.figure(figsize=(8, 5))

plt.plot(epoch, train_loss, label = "Train_loss")
plt.plot(epoch, valid_loss, label = "Valid_loss")
plt.xlabel("Epoch")
plt.ylabel("MRE loss")
plt.legend()
plt.title('Training and Validation Loss over Epochs [DRN]')
plt.legend()
plt.grid(True)
plt.savefig("Train_vs_Valid_loss.png")

