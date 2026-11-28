"""Illustrative offline calculations; not measured results."""
from .physics import skin_depth, screening_frequency
import numpy as np

def main():
    print("SYNTHETIC / ANALYTICAL ONLY — no hardware")
    for name, sigma in {"Copper":58e6,"Aluminium":35e6,"Brass":15e6}.items():
        depth = skin_depth(np.array([1e5,1e6,13.56e6]), sigma)*1e6
        print(name, "skin depth (um) at 100 kHz, 1 MHz, 13.56 MHz:",
              np.round(depth, 2), "3-delta threshold (Hz), 0.5 mm:",
              round(float(screening_frequency(.0005, sigma))))
if __name__ == "__main__":
    main()
