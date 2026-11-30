"""Flow graphs distilaide ships: a denoiser run on one record, ready to be written as a model package.

``deepinv_denoiser.model.yaml`` — the picture prepared as the training example prepares the model's input, the
denoiser, and the restored picture; beside them the entries an analysis reads (the activations of the network's
middle layer, and the frame the network saw the picture in). ``examples/package_deepinv.yaml`` writes it as a
package with its stages.
"""
