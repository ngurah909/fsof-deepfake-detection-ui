"""
Konfigurasi 5 model biner FSOF.
Threshold τ diambil dari validation_threshold.json hasil training (G-mean ROC).
"""

MODELS = {
    "Deepfakes": {
        "path": "models/deepfakes.keras",
        "threshold": 0.5945583581924438,
        "channels": [0, 1, 2, 3, 4],
    },
    "Face2Face": {
        "path": "models/face2face.keras",
        "threshold": 0.5971537828445435,
        "channels": [0, 1],
    },
    "FaceSwap": {
        "path": "models/faceswap.keras",
        "threshold": 0.55230313539505,
        "channels": [0, 1],
    },
    "NeuralTextures": {
        "path": "models/neuraltextures.keras",
        "threshold": 0.3662828207015991,
        "channels": [0, 1, 3, 4, 5, 6],
    },
    "FaceShifter": {
        "path": "models/faceshifter.keras",
        "threshold": 0.5045897364616394,
        "channels": [0, 1],
    },
}
