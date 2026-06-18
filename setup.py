# gputda
import numpy
import scipy

setup(
    name="gputda",
    version="0.1.0",
    description="Topological Data Analysis with persistent homology on GPU",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20",
        "scipy>=1.7",
        "matplotlib>=3.5",
    ],
    extras_require={
        "gpu": ["cupy-cuda12x>=12.0"],
    },
)
