"""Unconstrained Fourier coordinates for the shared CST coordinate policy."""


def project_parameter_gradient(state, output_chart, input_chart, p, gradient):
    return gradient


def apply_parameter_update(
    state, output_chart, input_chart, p, displacement, *, step_size
):
    return p + displacement


def transport_parameter_state(state, output_chart, input_chart, old, new, vector):
    return vector
