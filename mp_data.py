"""
npy files will vary in shape: (7, x, y) where x and y depend on the size of molecule. Need to pad for ML because we will use mini-batches for training.
Say each mini-batch has 32 samples, then must stack them into a tensor of shape (batch_size, feature_dims, ...) which requires sample tensors to have same shape!

This cannot stack!
(7, 43, 84)
(7, 58, 136)
(7, 47, 88)

Thus, we need to pad the tensors. Side note: .npy files simply contain numbers/arrays, but when you feed those arrays into ML they are now called "tensors" which enables auto differentiation (for grad tracking),
can "live" in GPU, and can plug directly into NN layers. 
Example:
x_np = np.load("molecule1.npy")     # Np array on CPU. Loaded from disk into main memory (RAM) as numpy.ndarray that always lives in CPU, no GPU interaction!
x_torch = torch.from_numpy(x_np)    # Creates a pytorch tensor, but not a simple "rehash" of the existing one since the memory is "shared" as in tensor and array both point to same mem in RAM. "zero copy conversion"
x_torch = x_torch.to("cuda")        # Copies tensor from CPU to GPU for computation, take up GPU VRAM

Starting objective is to load data (.npy) into tensors that can feed into NN. Will need 2 thing:
1. Dataset object that can find/load npy files, add padding or normalize, and return a tensor and label.
2. DataLoader to batch and shuffle/split said tensors.
"""
import torch
from torch.utils.data import Dataset
import pandas as pd
import os
import numpy as np
import random
import torch.nn.functional as F
# Consider add data-loading metric displays, for example how much memory required to load entire dataset onto CPU/GPU.
# Make sure you understand how the training works!

"""
Lets ask python to make on instance (copy) of the MP_Dataset class using specific arguments:

dataset = MP_Dataset(data_dir="data", labels_dict=labels)

This creates an "object" that knows where the data is (data_dir), name of data, how to load data if asked, and how many there are. 
Upon calling MP_Dataset, on initialization, the directory is scanned, a python list of filenames is made, and settings are stored. BUT no data is loaded yet!
Data is only loaded when pytorch calls:

x, y = dataset[i] # Python "dunder" method triggers __getitem__ (if present in class) via square brackets [i]

Which causes __getitem__  to run x=np.load(...) which loads on .npy file into RAM and convert to tensor
"""

class MP_Dataset(Dataset):
    """
    Custom dataset for molecular melting point prediction.

    - data_dir: folder containing .npy feature tensors
    - labels_csv: optional CSV with columns ['refcode', 'MP_K']
    """

    def __init__(self, data_dir, labels_csv=None):
        # Define "attributes" or "member variable" of the class
        self.data_dir = data_dir
        self.labels_csv = labels_csv
        self.files = []
        self.labels_dict = None
        self.max_shape = None  # (layers, atoms, bins)

    def _extract_refcode(self, filename):
        """
        Extracts the molecule refcode from an .npy filename.

        Examples:
            ABEFAO.matrix_v5a4rn_eight.npy → ABEFAO
            094tABEFAO.matrix_v5a4rn_eight.npy → 094tABEFAO
            133.matrix_v5a4rn_eight.npy → 133
        """
        base = os.path.basename(filename)
        return base.split(".")[0]

    # --------------------------------------------------------
    # Unified loading function for NPY and CSV
    # --------------------------------------------------------

    def load_data(self):
        """Loads .npy files and CSV labels (if given)."""
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"❌ Data directory not found: {self.data_dir}")

        # --- Load all .npy filenames ---
        self.files = sorted([f for f in os.listdir(self.data_dir) if f.endswith(".npy")])
        print(f"✅ Found {len(self.files)} .npy files in {self.data_dir}")

        # --- Load labels if CSV is provided ---
        if self.labels_csv:
            if not os.path.exists(self.labels_csv):
                raise FileNotFoundError(f"❌ CSV not found: {self.labels_csv}")
            df = pd.read_csv(self.labels_csv)

            if "refcode" not in df.columns or "MP_K" not in df.columns:
                raise ValueError("CSV must contain columns ['refcode', 'MP_K'].")

            # make lookup dictionary: {"AACMHX10": 379.5, ...}
            csv_dict = dict(zip(df["refcode"], df["MP_K"]))

            # match csv refcodes to npy files
            self.labels_dict = {}
            unmatched = 0
            for fname in self.files:
                ref = fname.split(".")[0]
                if ref in csv_dict:
                    self.labels_dict[fname] = csv_dict[ref]
                else:
                    unmatched += 1

            print(f"✅ Matched {len(self.labels_dict)} npy files with CSV labels.")
            if unmatched > 0:
                print(f"⚠️ {unmatched} npy files had no matching CSV entry.")
        else:
            print("ℹ️ No CSV file provided — dataset will be unlabeled (prediction mode).")
            self.labels_dict = None

        # --- Compute max shape ---
        self.max_shape = self._compute_max_shape()
        print(f"📏 Max shape across dataset: {self.max_shape}")

        # --- Show random examples ---
        print("\n🔍 Example matched entries:")
        if len(self.files) > 0:
            examples = random.sample(self.files, min(3, len(self.files)))
            for f in examples:
                path = os.path.join(self.data_dir, f)
                arr = np.load(path)
                shape_str = " × ".join(map(str, arr.shape))
                # use safe lookup if labels not loaded
                if self.labels_dict is not None and f in self.labels_dict:
                    label_str = f"{self.labels_dict[f]:.2f}"
                else:
                    label_str = "N/A"
                print(f"• {f:<40}  Refcode: {f.split('.')[0]:<10}  Shape: {shape_str:<15}  MP_K: {label_str}")
        print()

    def _compute_max_shape(self):
        """Finds the largest shape among all .npy files."""
        max_layers, max_atoms, max_bins = 0, 0, 0
        for f in self.files:
            arr = np.load(os.path.join(self.data_dir, f))
            l, a, b = arr.shape
            max_layers = max(max_layers, l)
            max_atoms = max(max_atoms, a)
            max_bins = max(max_bins, b)
        return (max_layers, max_atoms, max_bins)

    def __len__(self):
        """Returns number of available samples."""
        return len(self.files)

    def __getitem__(self, idx):
        """Loads one .npy file as tensor, pads it to max_shape, returns (x, y)."""
        fname = self.files[idx]
        path = os.path.join(self.data_dir, fname)
        x = np.load(path).astype(np.float32)
        x = x[1:5, :, :]  # keep only layers 1–4 (ESP_r, ESP_b, Fukui+, Fukui−??? Forgot but this is what the OG code does! SEe "BAR" Bar Angle Width Stuff: “BAR: Bond-Angle Representation for Molecular Properties,” J. Chem. Inf. Model. 2023))

        x = torch.from_numpy(x)

        # --- Pad to match max_shape ---
        max_layers, max_atoms, max_bins = self.max_shape
        pad_l = max_layers - x.shape[0]
        pad_a = max_atoms - x.shape[1]
        pad_b = max_bins - x.shape[2]

        if pad_l < 0 or pad_a < 0 or pad_b < 0:
            raise ValueError(f"File {fname} has shape larger than max_shape!")

        # Pad in (last dim first, then next, etc.)
        x = F.pad(x, (0, pad_b, 0, pad_a, 0, pad_l), mode="constant", value=0)

        # --- Handle label (if available) ---
        if self.labels_dict is not None:
            y = torch.tensor(self.labels_dict.get(fname, 0.0), dtype=torch.float32)
            return x, y
        else:
            return x

    def save_predictions(model, dataset, output_csv, device="cuda"):
        """
        Runs inference on an unlabeled dataset and saves results to a CSV file.

        Parameters
        ----------
        model : torch.nn.Module
            Trained model to make predictions with.
        dataset : MP_Dataset
            Dataset containing only .npy files (no labels_csv).
        output_csv : str
            Path to save the CSV file containing [refcode, predicted_MP_K].
        device : str
            Device to run inference on ('cuda' or 'cpu').
        """
        model.eval()
        model.to(device)

        results = []
        with torch.no_grad():
            for fname in dataset.files:
                path = os.path.join(dataset.data_dir, fname)
                x = np.load(path).astype(np.float32)
                x = torch.from_numpy(x).unsqueeze(0).to(device)  # add batch dimension
                pred = model(x).cpu().item()

                ref = fname.split(".")[0]
                results.append({"refcode": ref, "predicted_MP_K": pred})

        df = pd.DataFrame(results)
        df.to_csv(output_csv, index=False)
        print(f"✅ Saved {len(df)} predictions to {output_csv}")


dataset = MP_Dataset(data_dir="CSD_SD_npy_small", labels_csv="CSD_5000.csv")
# dataset = MP_Dataset(data_dir="CSD_SD_npy_small", labels_csv=None)
dataset.load_data()
# print(len(dataset))         # e.g. 4920
# x, y = dataset[10]          # one sample + label tensor
# print(x.shape, y)


"""
| Concept               | Meaning                                                                                                 | Example                  |
| --------------------- | ------------------------------------------------------------------------------------------------------- | ------------------------ |
| **Class**             | The *blueprint* (defines what something is and how it behaves)                                          | `class MP_Dataset:`      |
| **Object (instance)** | A *realized version* of that blueprint — an actual entity with its own data in memory                   | `dataset = MP_Dataset()` |
| **Method**            | A function *defined inside a class* that acts on a specific instance (has `self` as its first argument) | `dataset.load_data()`    |

"""