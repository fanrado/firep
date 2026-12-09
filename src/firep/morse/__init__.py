"""The "Morse" extra-smearing calculator.

Wire-Cell's Morse procedure (wire-cell-python ``wirecell-gen depo-morse``,
``morse-summary``, ``morse-splat``) measures how much the convolution /
deconvolution cycle broadens a point of charge: short lines of point depos are
put on the response plane along the wires at a few impact positions, run
through the simulation and the signal processing, and the processed signals
are fitted with Gaussians.  The fitted widths, in ticks and in wire pitches,
are the ``smear_long`` and ``smear_tran`` that DepoFluxSplat adds in
quadrature to each depo's diffusion width to predict the "true signal".

Everything here is noise free and linear, so the whole procedure can be done
directly on firep's field-response tables, and every step can be varied:

``tables``
    fine response tables and the *path sampling schemes*: which drift paths
    the forward convolution has, how a charge's position is mapped onto them,
    and how the signal processing averages them over each wire region.
``forward``
    the depos (the Morse pattern or anything else), folded through a sampled
    response and the cold electronics to ADC.
``sp``
    Wire-Cell's 2D deconvolution with the wire-region-averaged response and
    the wire and time filters.
``fit``
    ``wirecell.gen.morse.wave_peaks`` / ``frame_peaks`` / ``morse-splat``, and
    alternatives.
``run``
    one case end to end, and the configuration that names it.
``closure``
    splat against sim + SP for diffused depos: is the Morse number right?
``plots``
    a figure for every stage.
"""

from .tables import ResponseTable, PathScheme, SampledResponse  # noqa: F401
