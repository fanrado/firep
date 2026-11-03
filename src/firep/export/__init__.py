"""Result output forms.

Sampled field responses, tabulated on paths from fixed impact positions:

* :mod:`.wct` -- Wire-Cell Toolkit ``FieldResponse`` files (``.json.bz2``);
* :mod:`.tred` -- the response tensors *tred* convolves, 2D (wires) and 3D
  (pixels, including the NDLar quadrant ``.npy`` that tred loads).

Functional forms, which keep the solution continuous:

* :mod:`.spec` -- a language-neutral JSON spec of potentials and of a field
  response;
* :mod:`.emit` -- that spec as self-contained Python, C++ or JavaScript, each
  with the matching runtime from ``runtime/``.
"""
