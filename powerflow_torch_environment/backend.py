"""Device-resident matrix operations on interleaved real and imaginary parts."""
import numpy as np
import torch


class ComplexLinear:
    """Apply a complex matrix to row vectors using a selectable representation."""

    def __init__(self, matrix, *, device, dtype, representation):
        size = matrix.shape
        if representation == "complex":
            complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
            self.matrix = torch.as_tensor(matrix.T.copy(), dtype=complex_dtype, device=device)
        else:
            block = np.stack((
                np.stack((matrix.real, -matrix.imag), axis=-1),
                np.stack((matrix.imag, matrix.real), axis=-1),
            ), axis=-2).transpose(0, 2, 1, 3)
            self.matrix = torch.as_tensor(block.reshape(2 * size[0], 2 * size[1]).T.copy(),
                                          dtype=dtype, device=device)
        self.representation = representation
        self.output_size = size[0]

    def __call__(self, value):
        if self.representation == "complex":
            return torch.view_as_real(torch.view_as_complex(value.contiguous()) @ self.matrix)
        return (value.flatten(-2) @ self.matrix).unflatten(-1, (self.output_size, 2))


def tensor_pairs(values, *, device, dtype):
    return torch.as_tensor(np.stack((values.real, values.imag), axis=-1), dtype=dtype, device=device)
