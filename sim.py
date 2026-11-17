import numpy as np
from ddfem.boundary import BndFlux_v, BndValue
from ddfem.geometry import Ball
from ddfem.geometry.domain_dune import DomainDune
from ddfem.model2ufl import model2ufl
from ddfem.transformers import Mix0DDM
from dune.fem.scheme import galerkin
from dune.fem.space import lagrange
from dune.fem.utility import pointSample
from dune.ufl import Constant, DirichletBC
from ufl import as_vector


class ThermalModel:
    cooling_rate = Constant(2, name="cooling")
    alpha = Constant(1, name="alpha")

    def S_i(t, x, U, DU):
        # Uniform heat source f = 10
        return -ThermalModel.cooling_rate * U + as_vector([10])

    def F_v(t, x, U, DU):
        return DU

    robin_flux = BndFlux_v(lambda t, x, U, DU, n: -ThermalModel.alpha * U)
    boundary = {
        "ball": BndValue(as_vector([0])),
        **dict.fromkeys(range(1, 5), robin_flux),
    }


class ThermalSolver:
    def __init__(self):
        self.radius = Constant(0.3, name="radius")
        self.radius_bounds = (0.1, 0.45)
        self.center = Constant(as_vector([0.0, 0.0]), name="center")

        self.parameter_names = ("r", "x_c", "y_c")

        obstacle = Ball(radius=self.radius, center=self.center, name="ball")
        obstacle = obstacle.invert()

        lower, upper = [-1, -1], [1, 1]
        self.upper = upper
        cells = 100
        h = (upper[0] - lower[0]) / cells
        obstacle.epsilon = 3.5 * h
        print(f"h={h}, epsilon={obstacle.epsilon}")

        domain = DomainDune(obstacle, [lower, upper, [cells] * 2])
        space = lagrange(domain.gridView, order=1, dimRange=1)
        self.model = Mix0DDM(ThermalModel, domain, EXTRA_BOUNDARY=False)
        self.solution = space.function(name="u_h")

        form = model2ufl(self.model, self.solution.space, DirichletBC=DirichletBC)
        self._scheme = galerkin(form, solver=("suitesparse", "umfpack"))

        self._sensors = np.array(
            [
                [-0.5, 0.8],
                [0, 0.8],
                [0.5, 0.8],
                [0.8, 0.5],
                [0.8, 0],
                [0.8, -0.5],
                [-0.5, -0.8],
                [0, -0.8],
                [0.5, -0.8],
                [-0.8, 0.5],
                [-0.8, 0],
                [-0.8, -0.5],
            ]
        )
        self.sensor_margin = 0.2

    def solve(self, parameters):
        self.radius.value = float(parameters[0])
        self.center.value = [float(parameters[1]), float(parameters[2])]
        self._scheme.solve(target=self.solution)

    def predict(self, parameters):
        self.solve(parameters)
        return pointSample(self.solution, self._sensors).ravel()

    def feasible(self, parameters):
        radius, x, y = parameters
        return (
            self.radius_bounds[0] <= radius <= self.radius_bounds[1]
            and abs(x) + radius < self.upper[0] - self.sensor_margin
            and abs(y) + radius < self.upper[1] - self.sensor_margin
        )
