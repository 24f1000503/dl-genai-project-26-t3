import segmentation_models_pytorch as smp

NUM_CLASSES = 5

def build_model():
    """
    Recreates the exact architecture used in the training notebook:
    SMP U-Net with an EfficientNet-B3 encoder and 5 output classes.
    """
    return smp.Unet(
        encoder_name="efficientnet-b3",
        encoder_weights=None,  # Load trained weights from the checkpoint.
        in_channels=3,
        classes=NUM_CLASSES,
    )
